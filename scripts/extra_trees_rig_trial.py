"""Fixed Extra Trees trial. S05 is never read. No app integration."""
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
        for s in range(1,5):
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
                        metadata.append(dict(label=label,installation=f'S{s:02d}',run=run,segment=seg,source_start_row0=int(row['source_start_row0']),xy_warning=int(row['xy_warning_with_guard']),split='train' if s<=3 else 'validation'))
        print('Prepared',label,flush=True)
    np.savez_compressed(out/'features.npz',X=np.asarray(data),y=np.asarray(labels),split=np.asarray([r['split'] for r in metadata]))
    save(out/'rows.json',metadata)
    save(out/'protocol.json',dict(feature_names=names,feature_definition='Calibrated XYZ; center each axis per window; Pearson kurtosis (not excess), zero for constant axis; near-range uses nominal XYZ >=15.84g; no scaling required for trees.',window=1024,stride=512,classes=['Normal','IR','OR'],train=['S01','S02','S03'],validation=['S04'],test='S05 NOT READ OR TRANSFERRED',sources=provenance,configuration=dict(n_estimators=500,min_samples_leaf=2,max_features=1.0,class_weight='balanced',random_state=44,n_jobs=8)))
    save(out/'TRANSFER_SHA256.json',{p.name:sha(p) for p in out.iterdir() if p.is_file()})

def train(out):
    import platform,joblib,sklearn
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report
    t=time.perf_counter()
    hashes=json.loads((out/'TRANSFER_SHA256.json').read_text())
    for name,h in hashes.items():assert sha(out/name)==h, name
    protocol=json.loads((out/'protocol.json').read_text());rows=json.loads((out/'rows.json').read_text())
    with np.load(out/'features.npz') as z:X=z['X'];y=z['y'];split=z['split']
    tr=split=='train';va=split=='validation';classes=protocol['classes']
    assert set(r['installation'] for r in rows if r['split']=='train')=={'S01','S02','S03'}
    assert set(r['installation'] for r in rows if r['split']=='validation')=={'S04'}
    assert not any(r['installation']=='S05' for r in rows)
    model=ExtraTreesClassifier(**protocol['configuration'])
    start=time.perf_counter();model.fit(X[tr],y[tr]);fit=time.perf_counter()-start
    start=time.perf_counter();pred=model.predict(X[va]);infer=time.perf_counter()-start
    prob=model.predict_proba(X[va]);trainpred=model.predict(X[tr])
    validations=[r for r in rows if r['split']=='validation'];runmetrics=[]
    for label in classes:
        for run in ('R01','R02'):
            mask=np.asarray([r['label']==label and r['run']==run for r in validations])
            votes={c:int((pred[mask]==c).sum()) for c in classes}
            runmetrics.append(dict(label=label,run=run,windows=int(mask.sum()),accuracy=float(np.mean(pred[mask]==label)),votes=votes,majority=max(votes,key=votes.get)))
    perwarning=[]
    for warning in (0,1):
        mask=np.asarray([r['xy_warning']==warning for r in validations])
        perwarning.append(dict(xy_warning=warning,windows=int(mask.sum()),accuracy=float(accuracy_score(y[va][mask],pred[mask])) if mask.any() else None))
    joblib.dump(dict(model=model,protocol=protocol),out/'ExtraTrees_rig_xyz_v1.joblib')
    result=dict(transfer_hashes_verified=hashes,python=platform.python_version(),sklearn=sklearn.__version__,cpu=platform.processor(),train_windows=int(tr.sum()),validation_windows=int(va.sum()),train_accuracy=accuracy_score(y[tr],trainpred),validation_accuracy=accuracy_score(y[va],pred),validation_macro_f1=f1_score(y[va],pred,average='macro'),class_order=classes,confusion_matrix=confusion_matrix(y[va],pred,labels=classes).tolist(),classification_report=classification_report(y[va],pred,labels=classes,output_dict=True,zero_division=0),per_run=runmetrics,per_xy_warning=perwarning,feature_importances=dict(zip(protocol['feature_names'],model.feature_importances_.tolist())),fit_seconds=fit,validation_batch_predict_seconds=infer,validation_amortized_ms_per_window=1000*infer/int(va.sum()),test_opened=False,app_modified=False,total_seconds=time.perf_counter()-t)
    save(out/'RESULTS.json',result)
    with (out/'validation_predictions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(validations[0])+['prediction']+list(model.classes_));writer.writeheader()
        for r,p,pr in zip(validations,pred,prob):writer.writerow(dict(r,prediction=p,**dict(zip(model.classes_,map(float,pr)))))
    save(out/'OUTPUT_SHA256.json',{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='OUTPUT_SHA256.json'})
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','train']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    prepare(Path(__file__).resolve().parents[1],a.out) if a.action=='prepare' else train(a.out)
