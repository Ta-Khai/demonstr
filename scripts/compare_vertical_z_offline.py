"""Read-only paired signal comparison; no app configuration changes or training."""
from pathlib import Path
import collections, csv, hashlib, io, json, zipfile
import numpy as np
from app.config import load_json
from app.protocol import Decoder, Clock
from app.sensor import SignalProcessor

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/rig_dataset/QC_SIGNAL_POLICY_ASSESSMENT/PAIRED_COMPARISON_v1'
N=1024
STRIDE=512
GUARD=1023

def digest(data):return hashlib.sha256(data).hexdigest()
def dump(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def masks_from_raw(raw,device,count,explicit_stop):
    decoder=Decoder(device);clock=Clock(device);mask=np.zeros(count,dtype=bool)
    faults=[];boundaries=set();decoded=[];cursor=0;verified=False;previous_status=None;previous_status_row=0
    def mark(position,reason):
        lo=max(0,position-GUARD);hi=min(count,position+GUARD+1)
        mask[lo:hi]=True;boundaries.add(position)
        faults.append({'start0':lo,'stop0':hi,'reason':reason})
    def consume(events):
        nonlocal cursor,verified,previous_status,previous_status_row
        for kind,v in events:
            if kind=='invalid':
                if cursor and not(str(v)=='Truncated final binary frame' and decoder.final_tail and explicit_stop):mark(cursor,str(v))
            elif kind=='startup':
                assert v.get('ok') is True and v.get('devid')==229
                assert v.get('scale_g')==device['raw_to_g'] and v.get('odr_hz')==device['declared_odr_hz']
                if cursor:mark(cursor,'startup/reset')
                verified=True
            elif kind=='status':
                if previous_status is not None:
                    changes=[k for k in ('overrun_observations','queue_drops','fifo_risk_observations') if v.get(k,0)!=previous_status.get(k,0)]
                    if changes:
                        lo=max(0,previous_status_row-GUARD);hi=min(count,cursor+GUARD+1)
                        mask[lo:hi]=True;boundaries.update((previous_status_row,cursor))
                        faults.append({'start0':lo,'stop0':hi,'reason':'status interval: '+','.join(changes)})
                previous_status=v;previous_status_row=cursor
            elif kind=='sample':
                _,event=clock.accept(v)
                if cursor and event and event!='wrap':mark(cursor,event)
                if v.flags:continue
                assert verified
                decoded.append((v.t_us,v.seq,*v.xyz));cursor+=1
    for k in range(0,len(raw),4096):consume(decoder.feed(raw[k:k+4096]))
    consume(decoder.feed(b'',final=True))
    assert len(decoded)==count
    return mask,boundaries,np.asarray(decoded),faults


def dilate(points,count):
    # Interval difference array; same inclusive +/-1023 guard as Normal_QC_v1.
    d=np.zeros(count+1,dtype=np.int64)
    idx=np.flatnonzero(points)
    np.add.at(d,np.maximum(0,idx-GUARD),1);np.add.at(d,np.minimum(count,idx+GUARD+1),-1)
    return np.cumsum(d[:-1])>0


def spans_and_windows(mask,boundaries):
    edges=np.flatnonzero(np.diff(np.r_[False,~mask,False]));spans=[];starts=[]
    for lo,hi in edges.reshape(-1,2):
        cuts=[int(lo)]+sorted(b for b in boundaries if lo<b<hi)+[int(hi)]
        for begin,end in zip(cuts[:-1],cuts[1:]):
            if end-begin<N:continue
            spans.append((begin,end));starts.extend(range(begin,end-N+1,STRIDE))
    return spans,np.asarray(starts,dtype=np.int64)


def percentile(values):
    a=np.asarray(values,dtype=float);a=a[np.isfinite(a)]
    return {'n':len(a),'min':float(a.min()),'p05':float(np.percentile(a,5)),
            'median':float(np.median(a)),'p95':float(np.percentile(a,95)),'max':float(a.max())} if len(a) else {'n':0}


def load_case(path,setup=None):
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            def read(name):return z.read(next(n for n in z.namelist() if n.endswith('/'+name)))
            meta=json.loads(read('session.json'));raw=read('raw.stream')
            a=np.loadtxt(io.BytesIO(read('signals.csv')),delimiter=',',skiprows=1)
        return meta,raw,a
    diag=load_json(path/'summary.json');raw=(path/'raw.stream').read_bytes();config=load_json(setup)
    baseline=load_json(config['baseline_path']);calibration=load_json(config['calibration_path'])
    profile={'mode':'vertical','axis':'x','calibration':calibration,'baseline':baseline,
             'mounting_id':baseline['mounting_id'],'mounting_confirmed':True}
    decoder=Decoder(diag['device']);values=[]
    for k in range(0,len(raw),4096):
        for kind,value in decoder.feed(raw[k:k+4096]):
            if kind=='sample' and not value.flags:values.append((value.t_us,value.seq,*value.xyz))
    for kind,value in decoder.feed(b'',final=True):
        if kind=='sample' and not value.flags:values.append((value.t_us,value.seq,*value.xyz))
    b=np.asarray(values);corrected=(b[:,2:5]-np.asarray(calibration['offset_g']))*np.asarray(calibration['gain'])
    vertical=(corrected-np.asarray(baseline['mean_g']))@np.asarray(baseline['unit_vector'])
    a=np.column_stack([np.arange(1,len(b)+1),b,corrected,vertical,np.any(abs(b[:,2:5])>=15.84,axis=1)])
    meta={'id':path.name,'device':diag['device'],'signal_profile':profile,'raw_sha256':diag['raw_sha256'],
          'summary':{'input_end_reason':'stop'},'dataset':{'class_label':'IR','physical_bearing_id':'IR01',
          'installation_id':baseline['mounting_id'],'run_id':'D10_diagnostic_only'}}
    return meta,raw,a


def compare(path,setup=None):
    source_hash=digest(path.read_bytes()) if path.is_file() else digest((path/'raw.stream').read_bytes())
    meta,raw,a=load_case(path,setup);assert digest(raw)==meta['raw_sha256']
    profile=meta['signal_profile'];SignalProcessor(profile,meta['device'])
    transport,boundaries,decoded,faults=masks_from_raw(raw,meta['device'],len(a),meta['summary']['input_end_reason']=='stop')
    assert np.allclose(decoded,a[:,1:6],rtol=0,atol=1e-12)
    cal=profile['calibration'];base=profile['baseline'];u=np.asarray(base['unit_vector']);mean=np.asarray(base['mean_g'])
    corrected=(a[:,3:6]-np.asarray(cal['offset_g']))*np.asarray(cal['gain'])
    vertical=(corrected-mean)@u
    assert np.allclose(corrected,a[:,6:9],rtol=0,atol=1e-12)
    assert np.allclose(vertical,a[:,9],rtol=0,atol=1e-12)
    assert abs(u[2])>.9,'Near-Z comparison requires baseline near Z'
    # Z retains its stored calibrated output; signed residual is the comparison input.
    z_signed=np.sign(u[2])*(corrected[:,2]-mean[2])
    finite=np.isfinite(a).all(axis=1)
    counts=np.rint(a[:,3:6]/meta['device']['raw_to_g'])
    impossible=(np.any((counts < -4096)|(counts > 4095),axis=1))|(~finite)
    common=transport|dilate(impossible,len(a))
    clipped=abs(a[:,3:6])>=meta['device']['range_g']*.99
    xyz_mask=common|dilate(clipped.any(axis=1),len(a))
    selected_mask=common|dilate(clipped[:,2],len(a))
    warning_mask=dilate(clipped[:,:2].any(axis=1),len(a))
    strict_spans,strict_starts=spans_and_windows(xyz_mask,boundaries)
    spans,starts=spans_and_windows(selected_mask,boundaries)
    identity=meta['dataset'];label=identity['class_label'];bearing=identity['physical_bearing_id']
    installation=identity['installation_id'];run=identity['run_id'];folder=OUT/('diagnostics' if setup else label)/bearing/installation/run
    folder.mkdir(parents=True,exist_ok=False)
    samples_kept=sum(hi-lo for lo,hi in spans)
    samples_strict=sum(hi-lo for lo,hi in strict_spans)
    metrics=[];warnings=0;cover=np.zeros(len(a),dtype=bool)
    for lo in starts:
        hi=int(lo)+N;lo=int(lo)
        assert not selected_mask[lo:hi].any()
        assert np.all(np.diff(a[lo:hi,2])==1) and np.all((np.diff(a[lo:hi,1])>0)&(np.diff(a[lo:hi,1])<=meta['device']['gap_us']))
        v=vertical[lo:hi];z=z_signed[lo:hi];vc=v-v.mean();zc=z-z.mean()
        assert np.ptp(v)>0 and np.ptp(z)>0
        warning=bool(warning_mask[lo:hi].any());warnings+=warning;cover[lo:hi]=True
        rv=float(np.sqrt(np.mean(vc**2)));rz=float(np.sqrt(np.mean(zc**2)))
        correlation=float(np.dot(vc,zc)/np.sqrt(np.dot(vc,vc)*np.dot(zc,zc)))
        vnorm=2*(v-v.min())/np.ptp(v)-1;znorm=2*(z-z.min())/np.ptp(z)-1
        taper=np.hanning(N);pv=abs(np.fft.rfft(vc*taper))**2;pz=abs(np.fft.rfft(zc*taper))**2
        pv[0]=0;pz[0]=0
        cosine=float(np.dot(pv,pz)/np.sqrt(np.dot(pv,pv)*np.dot(pz,pz)))
        metrics.append({'source_start_row0':lo,'source_stop_row0_exclusive':hi,'label':label,'bearing':bearing,
            'installation':installation,'run':run,'split':'UNASSIGNED','xy_range_warning':int(warning),
            'near_range_samples_x':int(clipped[lo:hi,0].sum()),'near_range_samples_y':int(clipped[lo:hi,1].sum()),
            'near_range_samples_z':int(clipped[lo:hi,2].sum()),'vertical_ac_rms_g':rv,'z_signed_ac_rms_g':rz,
            'z_over_vertical_rms_ratio':rz/rv,'correlation':correlation,
            'relative_ac_difference_rms':float(np.sqrt(np.mean((vc-zc)**2))/rv),
            'per_window_minmax_normalized_rmse':float(np.sqrt(np.mean((vnorm-znorm)**2))),
            'power_spectrum_cosine':cosine,'vertical_max_abs_g':float(abs(v).max()),'z_signed_max_abs_g':float(abs(z).max())})
    with (folder/'window_comparison.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(metrics[0]) if metrics else ['source_start_row0']);writer.writeheader();writer.writerows(metrics)
    np.savez_compressed(folder/'signal_comparison.npz',source_row0=np.arange(len(a),dtype=np.int64),
        fifo_read_us=a[:,1].astype(np.uint64),sequence=a[:,2].astype(np.uint32),
        vertical_g=vertical,z_calibrated_g=corrected[:,2],z_signed_residual_g=z_signed,
        common_exclusion_mask=common,z_exclusion_mask=selected_mask,strict_xyz_exclusion_mask=xyz_mask,
        xy_warning_mask=warning_mask,candidate_window_starts0=starts,strict_window_starts0=strict_starts)
    def describe(subset):
        keys=['vertical_ac_rms_g','z_signed_ac_rms_g','z_over_vertical_rms_ratio','correlation',
              'relative_ac_difference_rms','per_window_minmax_normalized_rmse','power_spectrum_cosine']
        return {k:percentile([r[k] for r in subset]) for k in keys}
    result={'source':str(path.relative_to(ROOT)),'source_sha256':source_hash,'source_is_diagnostic_only':bool(setup),
        'label':label,'bearing':bearing,'installation':installation,'run':run,'projection_unit_vector':u.tolist(),
        'input_samples':len(a),'impossible_raw_code_or_nonfinite_rows':int(impossible.sum()),'common_exclusion_rows':int(common.sum()),
        'near_range_rows_by_axis':dict(zip('xyz',map(int,clipped.sum(axis=0)))),
        'strict_xyz':{'samples':samples_strict,'segments':len(strict_spans),'windows':len(strict_starts)},
        'vertical_warning_and_z_signed':{'samples':samples_kept,'nominal_seconds_at_3200':samples_kept/3200,
            'window_covered_unique_samples':int(cover.sum()),'segments':len(spans),'windows':len(starts),
            'windows_with_xy_warning':warnings,'windows_without_xy_warning':len(starts)-warnings},
        'common_spans_start_stop0':spans,'faults':faults,'paired_metrics':describe(metrics),
        'paired_metrics_without_xy_warning':describe([r for r in metrics if not r['xy_range_warning']]),
        'paired_metrics_with_xy_warning':describe([r for r in metrics if r['xy_range_warning']]),
        'output_folder':str(folder.relative_to(OUT)),'scope':'Numeric candidates only; XY warning remains compromised. No training admission, no label accuracy estimate.'}
    dump(folder/'report.json',result)
    assert source_hash==(digest(path.read_bytes()) if path.is_file() else digest((path/'raw.stream').read_bytes()))
    print(label,installation,run,'strict',len(strict_starts),'paired',len(starts),'warn',warnings,flush=True)
    return result


def main():
    assert not OUT.exists(),'Do not overwrite prior comparison'
    OUT.mkdir(parents=True)
    normals=sorted((ROOT/'recordings/rig_dataset/training_dataset/Normal/N01').glob('S*/R*/*.zip'));assert len(normals)==10
    ir=ROOT/'recordings/rig_dataset/training_dataset/IR/IR01/S01/R01_retry01/20261218T091157Z_1ea1c579.zip'
    excluded=load_json(ROOT/'outputs/rig_dataset/training_dataset/IR/IR01/S01/R01_MECHANICAL_EXCLUSION.json')
    assert excluded['training_disposition']=='EXCLUDE_ENTIRE_RUN_MECHANICAL_SETUP_ERROR'
    results=[compare(p) for p in normals+[ir]]
    results.append(compare(ROOT/'recordings/diagnostics/ir_y_range/20261218T130001Z_D10_newsite_remounted_ON_a884915f',
        ROOT/'recordings/diagnostics/ir_y_range/newsite_remounted/sensor_setup_diagnostic.json'))
    totals={}
    for label in ['Normal','IR']:
        rs=[r for r in results if r['label']==label and not r['source_is_diagnostic_only']]
        totals[label]={'runs':len(rs),'installations':len(set(r['installation'] for r in rs)),
            'physical_bearings':len(set(r['bearing'] for r in rs)),
            'input_samples':sum(r['input_samples'] for r in rs),'strict_samples':sum(r['strict_xyz']['samples'] for r in rs),
            'strict_windows':sum(r['strict_xyz']['windows'] for r in rs),
            'paired_candidate_samples':sum(r['vertical_warning_and_z_signed']['samples'] for r in rs),
            'paired_candidate_windows':sum(r['vertical_warning_and_z_signed']['windows'] for r in rs),
            'paired_windows_with_xy_warning':sum(r['vertical_warning_and_z_signed']['windows_with_xy_warning'] for r in rs)}
    policy={'window':N,'stride':STRIDE,'fault_guard_samples_each_side':GUARD,
        'common_qc':'CRC/sequence/clock/flags/startup/reset boundaries; 1023 samples around faults; full status interval plus guard on counter changes; reject nonfinite and impossible full-resolution raw codes outside [-4096,4095].',
        'strict':'Also exclude +/-1023 around any axis near-range sample, same guard as Normal_QC_v1.',
        'paired_candidates':'Common QC plus Z-near-range exclusion/guard; preserve XY warning including its guard. Only spans >=1024; no interpolation or joining gaps. Same positions for both signals.',
        'signals':'Vertical=dot(u,correctedXYZ-baselineMean); Z comparison=sign(uZ)*(correctedZ-baselineMeanZ). z_calibrated_g also exported without baseline/sign change.',
        'quality_scope':'Signed Z remains physically unvalidated under XY saturation/cross-axis coupling. Warning candidates are NOT fully valid training data.',
        'duration':'Sample-count equivalents at nominal unverified 3200Hz, not measured physical sample duration.',
        'split':'UNASSIGNED; split by physical bearing/installation before windowing. Overlapping windows are not independent observations.',
        'training_started':False,'app_modified':False,'script_sha256':digest(Path(__file__).read_bytes())}
    dump(OUT/'SUMMARY.json',{'policy':policy,'totals':totals,'runs':results,'excluded_mechanical_run':excluded})
    rows=[]
    for r in results:
        q=r['vertical_warning_and_z_signed'];m=r['paired_metrics']
        rows.append({'label':r['label'],'installation':r['installation'],'run':r['run'],'diagnostic_only':r['source_is_diagnostic_only'],
            'input_samples':r['input_samples'],'strict_samples':r['strict_xyz']['samples'],'strict_windows':r['strict_xyz']['windows'],
            'candidate_samples':q['samples'],'candidate_windows':q['windows'],'xy_warning_windows':q['windows_with_xy_warning'],
            'median_correlation':m['correlation'].get('median'),'median_relative_difference':m['relative_ac_difference_rms'].get('median'),
            'median_normalized_rmse':m['per_window_minmax_normalized_rmse'].get('median'),'median_spectral_cosine':m['power_spectrum_cosine'].get('median')})
    with (OUT/'SUMMARY.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    dump(OUT/'SHA256.json',{str(p.relative_to(OUT)):digest(p.read_bytes()) for p in OUT.rglob('*') if p.is_file()})
    print('TOTALS',json.dumps(totals),flush=True)


if __name__=='__main__':main()
