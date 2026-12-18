"""Fixed Extra Trees trial. S05 evaluation preparation only. No app integration."""
from pathlib import Path
import argparse,csv,hashlib,json,time
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,o):p.write_text(json.dumps(o,indent=2),encoding='utf-8')

def prepare(root,out):
    out.mkdir(parents=True,exist_ok=False)
    names=[f'{a}_{f}' for a in 'xyz' for f in ('ac_rms','peak_to_peak','kurtosis','crest_factor','p99_abs_ac','near_range_fraction')]
    data=[];labels=[];metadata=[];provenance=[]
    for label,folder in [('Normal','Normal_N01_QC_v1'),('IR','IR01_QC_v1'),('OR','OR01_QC_v1')]:
        base=root/'outputs/rig_dataset/training_dataset/tile_z_v1'/folder
        for s in range(5,6):
            for run in ('R01','R02'):
                d=base/f'S{s:02d}'/run
                report=json.loads((d/'qc_report.json').read_text())
                provenance.append(dict(label=label,installation=f'S{s:02d}',run=run,source_zip=report['source_zip'],source_zip_sha256=report['source_zip_sha256']))
                cache={}
                with (d/'windows.csv').open(newline='') as f:
                    for row in csv.DictReader(f):
                        seg=int(row['segment'])
                        if seg not in cache:
                            p=d/f'segment_{seg:03d}.npz'
                            expected=report['segments'][seg-1]['sha256'];assert sha(p)==expected
                            with np.load(p) as z:cache[seg]=(z['corrected_xyz_g'],z['nominal_xyz_g'])
                        lo=int(row['offset_in_segment']);hi=lo+1024
                        x,nominal=(v[lo:hi] for v in cache[seg]);assert len(x)==1024
                        ac=x-x.mean(axis=0);rms=np.sqrt(np.mean(ac**2,axis=0))
                        kurt=np.divide(np.mean(ac**4,axis=0),rms**4,out=np.zeros(3),where=rms>1e-12)
                        crest=np.divide(abs(ac).max(axis=0),rms,out=np.zeros(3),where=rms>1e-12)
                        features=np.column_stack([rms,np.ptp(x,axis=0),kurt,crest,np.quantile(abs(ac),.99,axis=0),(abs(nominal)>=15.84).mean(axis=0)]).ravel()
                        assert np.isfinite(features).all()
                        data.append(features);labels.append(label)
                        metadata.append(dict(label=label,installation=f'S{s:02d}',run=run,segment=seg,source_start_row0=int(row['source_start_row0']),xy_warning=int(row['xy_warning_with_guard']),split='test'))
        print('Prepared',label,flush=True)
    np.savez_compressed(out/'features.npz',X=np.asarray(data),y=np.asarray(labels),split=np.asarray([r['split'] for r in metadata]))
    save(out/'rows.json',metadata)
    save(out/'protocol.json',dict(feature_names=names,feature_definition='Calibrated XYZ; center each axis per window; Pearson kurtosis (not excess), zero for constant axis; near-range uses nominal XYZ >=15.84g; no scaling required for trees.',window=1024,stride=512,classes=['Normal','IR','OR'],train=['S01','S02','S03'],validation=['S04'],test='S05 opened once for frozen-model evaluation',sources=provenance,configuration=dict(n_estimators=500,min_samples_leaf=2,max_features=1.0,class_weight='balanced',random_state=44,n_jobs=8)))
    save(out/'TRANSFER_SHA256.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()})

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();prepare(Path(__file__).resolve().parents[1],a.out)
