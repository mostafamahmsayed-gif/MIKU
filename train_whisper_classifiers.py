import json, csv, hashlib, time
from pathlib import Path
import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix
from sklearn.exceptions import ConvergenceWarning
import warnings
warnings.filterwarnings('ignore', category=ConvergenceWarning)
ROOT=Path(__file__).resolve().parent
F=ROOT/'features_whisper_2999'; O=ROOT/'results/whisper_classifiers_2999'; O.mkdir(parents=True,exist_ok=True)
NAMES=['american','english','scottish']
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    X=np.load(F/'development_embeddings.npy',allow_pickle=False)
    y=np.load(F/'labels.npy',allow_pickle=False)[:2444]
    s=np.load(F/'splits.npy',allow_pickle=False)[:2444]
    ids=np.load(F/'speaker_ids.npy',allow_pickle=False)[:2444]
    assert X.shape==(2444,256) and np.isfinite(X).all()
    assert json.loads((F/'label_mapping.json').read_text())==dict(zip(NAMES,range(3)))
    tr=s=='train'; va=s=='validation'; assert tr.sum()==1889 and va.sum()==555 and not set(ids[tr])&set(ids[va])
    assert np.bincount(y[tr],minlength=3).tolist()==[595,594,700]
    assert np.bincount(y[va],minlength=3).tolist()==[202,203,150]
    assert np.all(np.isin(y,[0,1,2]))
    print('Development data: PASS; test embeddings not loaded',flush=True)
    models={}
    for c in [.01,.1,1,10]:
        models[f'logistic_C{c}']=LogisticRegression(C=c,max_iter=2000,class_weight='balanced',random_state=42)
        for kernel in ['linear','rbf']:
            models[f'svm_{kernel}_C{c}']=SVC(C=c,kernel=kernel,probability=True,class_weight='balanced',random_state=42)
    for name,hidden,alpha in [('A',(128,64),.001),('B',(64,32),.01),('C',(256,128),.001)]:
        for seed in [42,123,2026]:
            models[f'mlp_{name}_{seed}']=MLPClassifier(hidden_layer_sizes=hidden,alpha=alpha,random_state=seed,learning_rate_init=.001,batch_size=32,max_iter=200,early_stopping=False,n_iter_no_change=15)
    results=[]; probs={}; configs={}
    def record(name,p):
        pred=p.argmax(1); rec=recall_score(y[va],pred,labels=[0,1,2],average=None,zero_division=0)
        d=dict(candidate=name,accuracy=float(accuracy_score(y[va],pred)),macro_f1=float(f1_score(y[va],pred,average='macro')),minimum_recall=float(rec.min()),**{n+'_recall':float(r) for n,r in zip(NAMES,rec)})
        results.append(d); probs[name]=p
        print(name,'| accuracy',round(d['accuracy']*100,2),'| recalls',np.round(rec*100,2),flush=True)
    start=time.perf_counter()
    for name,model in models.items():
        pipe=make_pipeline(StandardScaler(),model); pipe.fit(X[tr],y[tr]); assert list(pipe.classes_)==[0,1,2]
        p=pipe.predict_proba(X[va]); record(name,p); joblib.dump(pipe,O/(name+'.joblib'))
        configs[name]={'members':[name],'weights':[1.]}
    rank=lambda d:(d['accuracy'],d['macro_f1'],d['minimum_recall'])
    singles=sorted(results,key=rank,reverse=True)
    for k in [2,3,5]:
        members=[d['candidate'] for d in singles[:k]]; name=f'ensemble_top{k}'
        record(name,np.mean([probs[m] for m in members],axis=0)); configs[name]={'members':members,'weights':[1/k]*k}
    best=sorted(results,key=rank,reverse=True); winner=best[0]; name=winner['candidate']
    with (O/'comparison.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(winner)); w.writeheader(); w.writerows(best)
    np.save(O/'selected_validation_probabilities.npy',probs[name]); cm=confusion_matrix(y[va],probs[name].argmax(1),labels=[0,1,2]); np.savetxt(O/'selected_confusion_matrix.csv',cm,fmt='%d',delimiter=',')
    report={'selected':winner,'configuration':configs[name],'class_order':NAMES,'development_sha256':sha(F/'development_embeddings.npy'),'checkpoint_hash':json.loads((F/'settings.json').read_text())['checkpoint_sha256'],'candidate_count':len(results),'test_evaluated':False,'pretraining_overlap_verified':False,'elapsed_seconds':time.perf_counter()-start}
    (O/'selected_config.json').write_text(json.dumps(report,indent=2)); print('TOP 5:',json.dumps(best[:5],indent=2)); print('SELECTED:',json.dumps(report,indent=2)); print('Confusion matrix:',cm); print('Results:',O); print('Status: PASS')
if __name__=='__main__': main()
