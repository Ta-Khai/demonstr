"""One frozen-model S05 evaluation, no fit or parameter selection."""
from pathlib import Path
import argparse,csv,hashlib,json,time
import numpy as np
import joblib
from sklearn.metrics import accuracy_score,f1_score,confusion_matrix,classification_report

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf-8')

def main(out,modelpath):
    assert not (out/'TEST_RESULTS.json').exists(), 'Preserve one-shot evaluation'
    expected=json.loads((out/'TRANSFER_SHA256.json').read_text())
    for name,h in expected.items():assert sha(out/name)==h,name
    frozen=json.loads((out/'FROZEN_MODEL.json').read_text())
    modelhash=sha(modelpath);assert modelhash==frozen['sha256']
    bundle=joblib.load(modelpath);model=bundle['model']
    protocol=json.loads((out/'protocol.json').read_text())
    assert protocol['feature_names']==bundle['protocol']['feature_names']
    rows=json.loads((out/'rows.json').read_text())
    assert all(r['installation']=='S05' and r['split']=='test' for r in rows)
    with np.load(out/'features.npz') as z:X=z['X'];y=z['y'];assert np.all(z['split']=='test')
    classes=['Normal','IR','OR'];assert set(model.classes_)==set(classes)
    start=time.perf_counter();prob=model.predict_proba(X);elapsed=time.perf_counter()-start
    pred=model.classes_[prob.argmax(axis=1)]
    groups=[]
    for label in classes:
        for run in ('R01','R02'):
            mask=np.asarray([r['label']==label and r['run']==run for r in rows])
            votes={c:int((pred[mask]==c).sum()) for c in classes}
            trueidx=list(model.classes_).index(label)
            groups.append(dict(label=label,run=run,windows=int(mask.sum()),accuracy=float(accuracy_score(y[mask],pred[mask])),votes=votes,majority=max(votes,key=votes.get),mean_true_class_score=float(prob[mask,trueidx].mean()),minimum_true_class_score=float(prob[mask,trueidx].min())))
    warning=[]
    for flag in (0,1):
        mask=np.asarray([r['xy_warning']==flag for r in rows])
        warning.append(dict(xy_warning=flag,windows=int(mask.sum()),accuracy=float(accuracy_score(y[mask],pred[mask])) if mask.any() else None,confusion_matrix=confusion_matrix(y[mask],pred[mask],labels=classes).tolist()))
    assert sha(modelpath)==modelhash
    result=dict(model_sha256=modelhash,model_unchanged=True,fit_called=False,test_installation='S05',test_windows=len(y),accuracy=accuracy_score(y,pred),macro_f1=f1_score(y,pred,average='macro'),class_order=classes,confusion_matrix=confusion_matrix(y,pred,labels=classes).tolist(),classification_report=classification_report(y,pred,labels=classes,output_dict=True,zero_division=0),per_run=groups,per_xy_warning=warning,batch_predict_proba_seconds=elapsed,amortized_ms_per_window=1000*elapsed/len(y),transfer_hashes_verified=expected,app_modified=False)
    save(out/'TEST_RESULTS.json',result)
    with (out/'test_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])+['prediction']+list(model.classes_));w.writeheader()
        for r,p,scores in zip(rows,pred,prob):w.writerow(dict(r,prediction=p,**dict(zip(model.classes_,map(float,scores)))))
    save(out/'OUTPUT_SHA256.json',{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!='OUTPUT_SHA256.json'})
    print(json.dumps(result),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--model',type=Path,required=True);a=p.parse_args();main(a.out,a.model)
