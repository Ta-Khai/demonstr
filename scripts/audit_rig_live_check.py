"""Read-only audit of the newest 0.5.0 live export for an explicit class."""
from pathlib import Path
import argparse,collections,hashlib,io,json,zipfile
import numpy as np
from app.rig_features import xyz_features
from app.rig_model import RigExtraTrees
from scripts.compare_vertical_z_offline import masks_from_raw

def main(label):
    root=Path(__file__).resolve().parents[1]
    path=max((root/'recordings/rig_live_checks/0.5.0'/label).glob('*.zip'),key=lambda p:p.stat().st_mtime)
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    sourcehash=digest(path)
    with zipfile.ZipFile(path) as archive:
        assert archive.testzip() is None
        def read(name):return archive.read(next(n for n in archive.namelist() if n.endswith('/'+name)))
        meta=json.loads(read('session.json'));raw=read('raw.stream')
        data=np.loadtxt(io.BytesIO(read('signals.csv')),delimiter=',',skiprows=1)
        windows=[json.loads(l) for l in read('windows.jsonl').splitlines()]
        events=[json.loads(l) for l in read('events.jsonl').splitlines()]
    assert hashlib.sha256(raw).hexdigest()==meta['raw_sha256']
    mask,boundaries,decoded,faults=masks_from_raw(raw,meta['device'],len(data),meta['summary']['input_end_reason']=='stop')
    assert np.allclose(decoded,data[:,1:6],rtol=0,atol=1e-12)
    profile=meta['signal_profile'];cal=profile['calibration'];base=profile['baseline']
    assert np.allclose((data[:,3:6]-cal['offset_g'])*cal['gain'],data[:,6:9],rtol=0,atol=1e-12)
    assert np.allclose(np.sign(base['unit_vector'][2])*(data[:,8]-base['mean_g'][2]),data[:,9],rtol=0,atol=1e-12)
    near=abs(data[:,3:6])>=15.84
    codes=np.rint(data[:,3:6]/meta['device']['raw_to_g'])
    impossible=((codes < -4096)|(codes > 4095)).any(axis=1)|~np.isfinite(data).all(axis=1)
    assert np.array_equal(near,data[:,11:14].astype(bool)) and np.array_equal(impossible,data[:,14].astype(bool))
    model=RigExtraTrees(root/'configs/model/rig_extra_trees_v1/manifest.json')
    assert meta['model']['original_joblib_sha256']==model.snapshot['original_joblib_sha256']
    predicted=[r for r in windows if r['status']=='predicted'];skips=[r for r in windows if r['status']!='predicted']
    ferr=perr=0.;warning=0
    for row in predicted:
        lo=row['source_start_row0'];hi=row['source_stop_row0_exclusive']
        assert hi-lo==1024 and not mask[lo:hi].any() and not impossible[lo:hi].any() and not near[lo:hi,2].any()
        assert np.all(np.diff(data[lo:hi,2])==1)
        features=xyz_features(data[lo:hi,6:9],data[lo:hi,3:6])
        ferr=max(ferr,float(abs(features-row['features']).max()))
        p=model.predict(features);assert p['class']==row['prediction']['class']
        perr=max(perr,max(abs(p['probabilities'][k]-row['prediction']['probabilities'][k]) for k in p['probabilities']))
        warning+=bool(row['quality'].get('xy_range_warning'))
    metrics={}
    for k in ('preview_ms','rig_feature_ms','inference_ms','qc_wait_ms','queue_ms','processing_ms','end_to_end_ms'):
        v=np.asarray([r[k] for r in predicted])
        metrics[k]={name:float(value) for name,value in zip(('p50','p95','max'),(np.median(v),np.quantile(v,.95),v.max()))} if len(v) else {}
    counts=collections.Counter(r['prediction']['class'] for r in predicted)
    unexpected=[dict(window_id=r['window_id'],source_start_row0=r['source_start_row0'],prediction=r['prediction']) for r in predicted if r['prediction']['class']!=label]
    values=np.asarray([r['prediction']['probabilities'][label] for r in predicted])
    result=dict(source_zip=str(path),zip_sha256=sourcehash,zip_crc=True,raw_hash_match=True,raw_csv_match=True,
        expected_label_operator=label,specimen=meta['specimen'],app_version=meta['application']['app_version'],model_hash=meta['model']['original_joblib_sha256'],
        started_utc=meta['started_utc'],finished_utc=meta['finished_utc'],elapsed_seconds=meta['summary']['elapsed_s'],samples=len(data),
        predicted=len(predicted),predictions=dict(counts),correct_fraction=counts[label]/len(predicted) if predicted else None,
        predicted_xy_warning=warning,skipped=len(skips),skip_reasons=dict(collections.Counter(r.get('reason','unspecified') for r in skips)),
        range_rows=dict(zip('xyz',map(int,near.sum(axis=0)))),impossible_rows=int(impossible.sum()),max_feature_error=ferr,max_probability_error=perr,
        expected_class_score=dict(min=float(values.min()),median=float(np.median(values)),mean=float(values.mean())) if len(values) else {},
        unexpected_predictions=unexpected,transport_faults_with_guards=faults,
        midstream_invalid_events=[e for e in events if e['kind']=='invalid' and e.get('after_sample',0)>0],
        metrics=metrics,summary=meta['summary'],baseline=base)
    assert digest(path)==sourcehash
    out=root/'outputs/rig_live_checks/0.5.0'/label/meta['id'];out.mkdir(parents=True,exist_ok=True)
    (out/'AUDIT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('summary','baseline','unexpected_predictions')},indent=2))
    print('UNEXPECTED',json.dumps(unexpected[:8]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('label',choices=['Normal','IR','OR']);a=p.parse_args();main(a.label)
