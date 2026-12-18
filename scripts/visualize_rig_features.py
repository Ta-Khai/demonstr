"""Read-only real-data feature comparison; no capture, model inference or training."""
from pathlib import Path
import csv, json, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT/'outputs/rig_dataset/FEATURE_COMPARISON_v1'

def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))

def compute():
    from app.features import Features
    from scripts.compare_vertical_z_offline import load_case, masks_from_raw, dilate, spans_and_windows, digest
    assert not OUT.exists(), 'Preserve previous output'
    OUT.mkdir(parents=True)
    pools = {k: [] for k in ('Normal','IR','OR')}
    signals = {}
    def add(label, key, signal, start, source_start, rms, warning, source, sha):
        signals[key] = signal
        pools[label].append(dict(label=label, key=key, offset=int(start), source_start_row0=int(source_start),
            ac_rms_g=float(rms), xy_warning=bool(warning), source=source, source_sha256=sha))
    normal = ROOT/'outputs/rig_dataset/QC_SIGNAL_POLICY_ASSESSMENT/PAIRED_COMPARISON_v1/Normal/N01'
    for csvpath in sorted(normal.glob('*/*/window_comparison.csv')):
        folder=csvpath.parent; report=json.loads((folder/'report.json').read_text())
        with np.load(folder/'signal_comparison.npz') as z:
            signal=z['z_signed_residual_g']; excluded=z['z_exclusion_mask']
        key=str(folder.relative_to(ROOT))
        for r in rows(csvpath):
            lo=int(r['source_start_row0']); assert not excluded[lo:lo+1024].any()
            add('Normal',key,signal,lo,lo,r['z_signed_ac_rms_g'],int(r['xy_range_warning']),report['source'],report['source_sha256'])
    irroot=ROOT/'outputs/rig_dataset/training_dataset/tile_z_v1/IR01_QC_v1'
    irsummary=json.loads((irroot/'SUMMARY.json').read_text())
    for run in irsummary['runs']:
        folder=irroot/run['installation']/run['run']; cache={}
        for r in rows(folder/'windows.csv'):
            num=int(r['segment'])
            if num not in cache:
                with np.load(folder/f'segment_{num:03d}.npz') as z: cache[num]=z['signed_z_g']
            key=str(folder.relative_to(ROOT))+f'/segment_{num:03d}'
            add('IR',key,cache[num],int(r['offset_in_segment']),int(r['source_start_row0']),r['signed_z_ac_rms_g'],int(r['xy_warning_with_guard']),run['source_zip'],run['source_zip_sha256'])
    orreports=[]
    for path in sorted((ROOT/'recordings/rig_dataset/training_dataset/tile_z_v1/OR/OR01/S01').glob('R*/*.zip')):
        sha=digest(path.read_bytes()); meta,raw,a=load_case(path)
        assert digest(raw)==meta['raw_sha256']
        mask,bounds,decoded,faults=masks_from_raw(raw,meta['device'],len(a),meta['summary']['input_end_reason']=='stop')
        assert np.allclose(decoded,a[:,1:6],rtol=0,atol=1e-12)
        counts=np.rint(a[:,3:6]/meta['device']['raw_to_g'])
        impossible=((counts < -4096)|(counts > 4095)).any(axis=1)|(~np.isfinite(a).all(axis=1))
        near=abs(a[:,3:6])>=meta['device']['range_g']*.99
        mask |= dilate(impossible,len(a))|dilate(near[:,2],len(a))
        warning=dilate(near[:,:2].any(axis=1),len(a))
        spans,starts=spans_and_windows(mask,bounds)
        base=meta['signal_profile']['baseline']
        signal=np.sign(base['unit_vector'][2])*(a[:,8]-base['mean_g'][2])
        assert np.allclose(signal,a[:,9],rtol=0,atol=1e-12)
        key=str(path.relative_to(ROOT))
        for lo in starts:
            x=signal[lo:lo+1024]; rms=np.sqrt(np.mean((x-x.mean())**2))
            add('OR',key,signal,lo,lo,rms,warning[lo:lo+1024].any(),key,sha)
        assert sha==digest(path.read_bytes())
        orreports.append(dict(source=key,sha256=sha,candidate_windows=len(starts),faults=faults))
    configpath=ROOT/'configs/model/selected/EXP0054.features.json'
    config=json.loads(configpath.read_text()); transform=Features(config)
    selected=[]; tensors=[]; rawwindows=[]
    for label,pool in pools.items():
        assert pool
        used=[]
        for q in (.25,.5,.75):
            target=float(np.quantile([r['ac_rms_g'] for r in pool],q))
            ranked=sorted(pool,key=lambda r:(abs(r['ac_rms_g']-target),r['key'],r['offset']))
            r=next(r for r in ranked if all(r['key']!=p['key'] or abs(r['offset']-p['offset'])>=1024 for p in used))
            used.append(r); x=signals[r['key']][r['offset']:r['offset']+1024]
            assert len(x)==1024 and np.isfinite(x).all()
            tensors.append(transform(x)); rawwindows.append(x)
            selected.append(dict(r,quantile=q,target_ac_rms_g=target))
        print(label, 'candidate windows:',len(pool),flush=True)
    tensor=np.stack(tensors)
    assert tensor.shape==(9,3,224,224) and np.isfinite(tensor).all()
    assert tensor.min()>=-1.00001 and tensor.max()<=1.00001
    np.savez_compressed(OUT/'selected_windows_features.npz',signed_z_g=np.stack(rawwindows),features=tensor)
    manifest=dict(selection='Nearest AC RMS to pooled within-class P25/P50/P75, disjoint selected windows; deterministic, no visual selection.',
        pool_counts={k:len(v) for k,v in pools.items()},selected=selected,feature_config=config,
        feature_config_path=str(configpath.relative_to(ROOT)),feature_config_sha256=digest(configpath.read_bytes()),
        signal='sign(baseline uZ) * (calibrated Z - baseline mean Z)',
        qc='Z range and impossible XYZ codes excluded; transport faults guarded by 1023 samples. X/Y warnings retained including guard.',
        limitations=['Normal: wooden table; IR/OR: tiled floor. Support condition is confounded with class.',
            'OR only S01, two runs; Normal and IR five installations, ten runs each.',
            'Per-window normalization removes absolute amplitude; colors are not energy in g.',
            'Historical 12 kHz feature configuration, no resampling; CWT axes are image coordinates, not calibrated frequency.',
            'Exploratory visualization only. No accuracy claims, training or app edits.'],or_qc=orreports)
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Saved',OUT,flush=True)

def plot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m=json.loads((OUT/'manifest.json').read_text())
    with np.load(OUT/'selected_windows_features.npz') as z: features=z['features']
    for channel,name in enumerate(('GASF','GADF','CWT')):
        fig,axes=plt.subplots(3,3,figsize=(12,12),facecolor='white')
        fig.suptitle(f'{name} | Normal / IR / OR',fontsize=21,y=.985)
        fig.text(.5,.953,'Same signed Z signal, 1024 samples, 224 x 224 | Fixed color range [-1, 1]',ha='center',fontsize=11)
        for i,r in enumerate(m['selected']):
            ax=axes.flat[i]
            im=ax.imshow(features[i,channel],cmap='viridis' if name=='CWT' else 'RdBu_r',vmin=-1,vmax=1,interpolation='nearest')
            ax.set_xticks([]);ax.set_yticks([])
            if i<3: ax.set_title(f"AC RMS P{int(r['quantile']*100)}",fontsize=13,pad=10)
            if i%3==0:
                condition='wooden table' if r['label']=='Normal' else 'tiled floor'
                ax.set_ylabel(f"{r['label']}\n{condition}",fontsize=13,labelpad=13)
            src=Path(r['source']); parts=str(src).replace('\\','/').split('/')
            ident='/'.join(p for p in parts if p in ('S01','S02','S03','S04','S05','R01','R02'))
            warn='X/Y warning' if r['xy_warning'] else 'No X/Y warning'
            ax.set_xlabel(f"{ident} | row {r['source_start_row0']} | RMS {r['ac_rms_g']:.3f} g\n{warn}",fontsize=9)
        fig.subplots_adjust(left=.12,right=.88,top=.91,bottom=.11,wspace=.13,hspace=.23)
        cax=fig.add_axes([.91,.21,.017,.57]);fig.colorbar(im,cax=cax,label='Normalized value')
        fig.text(.5,.042,'Normal was recorded on a different support. These images do not isolate bearing fault effects.\nPer-window scaling: brightness does not compare absolute vibration energy. CWT uses image coordinates.',ha='center',fontsize=10)
        fig.savefig(OUT/f'{name}_comparison.png',dpi=150);plt.close(fig)
    print('Rendered three comparison sheets')

if __name__=='__main__':
    plot() if '--plot' in sys.argv else compute()
