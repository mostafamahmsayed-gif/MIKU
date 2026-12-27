import csv, hashlib, json
from pathlib import Path
import numpy as np
import joblib
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix, classification_report
ROOT=Path(__file__).resolve().parent
F=ROOT/'features_whisper_2999'; R=ROOT/'results/whisper_classifiers_2999'; O=ROOT/'results/whisper_selected_test_2999'
NAMES=['american','english','scottish']; LABELS=[0,1,2]
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def require(condition,message):
    if not condition: raise RuntimeError(message)
def main():
    cfg=json.loads((R/'selected_config.json').read_text()); settings=json.loads((F/'settings.json').read_text())
    require(cfg['selected']['candidate']=='logistic_C1' and cfg['configuration']=={'members':['logistic_C1'],'weights':[1.0]},'Unexpected selected configuration')
    require(cfg['class_order']==NAMES and json.loads((F/'label_mapping.json').read_text())==dict(zip(NAMES,LABELS)),'Label mapping mismatch')
    require(sha(F/'development_embeddings.npy')==cfg['development_sha256'],'Development hash mismatch')
    require(settings['checkpoint_sha256']==cfg['checkpoint_hash']==sha(ROOT/'models/whisper_accent_selective/encoder_accent.safetensors'),'Encoder checkpoint mismatch')
    require(settings['metadata_sha256']==sha(ROOT/'dataset_whisper_2999/metadata.csv'),'Metadata mismatch')
    X=np.load(F/'development_embeddings.npy',allow_pickle=False); y=np.load(F/'labels.npy',allow_pickle=False); s=np.load(F/'splits.npy',allow_pickle=False); ids=np.load(F/'speaker_ids.npy',allow_pickle=False)
    require(X.shape==(2444,256) and np.isfinite(X).all() and y.shape==s.shape==ids.shape==(2999,),'Array shape mismatch')
    tr=s=='train'; va=s=='validation'; te=s=='test'
    require((tr.sum(),va.sum(),te.sum())==(1889,555,555) and not te[:2444].any() and te[2444:].all(),'Split mismatch')
    require(not (set(ids[tr])&set(ids[va]) or set(ids[tr])&set(ids[te]) or set(ids[va])&set(ids[te])),'Speaker leakage')
    require(np.bincount(y[te],minlength=3).tolist()==[202,203,150],'Test class count mismatch')
    with (F/'embedding_manifest.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    require(len(rows)==2999 and all(int(r['embedding_index'])==i and r['split']==s[i] and r['source_client_id']==ids[i] and r['accent']==NAMES[y[i]] for i,r in enumerate(rows)),'Manifest alignment mismatch')
    model_path=R/'logistic_C1.joblib'; model=joblib.load(model_path)
    require(list(model.classes_)==LABELS,'Classifier label order mismatch')
    pv=model.predict_proba(X[va[:2444]]); ref=np.load(R/'selected_validation_probabilities.npy',allow_pickle=False)
    require(pv.shape==ref.shape==(555,3) and np.allclose(pv,ref,atol=1e-6,rtol=1e-6) and np.array_equal(pv.argmax(1),ref.argmax(1)),'Validation reproduction failed')
    require(np.isclose(accuracy_score(y[va],pv.argmax(1)),cfg['selected']['accuracy']),'Validation accuracy mismatch')
    print('Validation reproduction: PASS | max probability error:',float(np.max(np.abs(pv-ref))),flush=True)
    O.mkdir(parents=True,exist_ok=True)
    frozen={'candidate':'logistic_C1','classifier_sha256':sha(model_path),'selected_config_sha256':sha(R/'selected_config.json'),'encoder_sha256':cfg['checkpoint_hash'],'test_embeddings_sha256':sha(F/'test_embeddings.npy'),'labels_sha256':sha(F/'labels.npy'),'splits_sha256':sha(F/'splits.npy'),'selection_metric':'validation accuracy','acceptance_target':0.8}
    fp=O/'frozen_config.json'
    if fp.exists(): require(json.loads(fp.read_text())==frozen,'Frozen configuration changed')
    else: fp.write_text(json.dumps(frozen,indent=2))
    T=np.load(F/'test_embeddings.npy',allow_pickle=False); require(T.shape==(555,256) and np.isfinite(T).all(),'Test embeddings invalid')
    p=model.predict_proba(T); require(p.shape==(555,3) and np.isfinite(p).all() and np.allclose(p.sum(1),1),'Invalid predictions')
    yt=y[te]; pred=p.argmax(1); correct=pred==yt; rec=recall_score(yt,pred,labels=LABELS,average=None,zero_division=0); cm=confusion_matrix(yt,pred,labels=LABELS)
    # Stratified speaker-cluster bootstrap preserves correlation between clips from the same speaker.
    rng=np.random.default_rng(42); it=ids[te]; groups=[]
    for c in LABELS:
        groups.append([np.flatnonzero((yt==c)&(it==sp)) for sp in np.unique(it[yt==c])])
    boot=[]
    for _ in range(2000):
        idx=[np.concatenate([g[j] for j in rng.integers(0,len(g),len(g))]) for g in groups]
        boot.append([correct[np.concatenate(idx)].mean(),*[correct[i].mean() for i in idx]])
    ci=np.percentile(boot,[2.5,97.5],axis=0).T.tolist()
    report={'status':'PASS','candidate':'logistic_C1','recordings':555,'correct':int(correct.sum()),'accuracy':float(correct.mean()),'macro_f1':float(f1_score(yt,pred,labels=LABELS,average='macro')),'recall':dict(zip(NAMES,rec.tolist())),'minimum_recall':float(rec.min()),'balanced_accuracy':float(rec.mean()),'overall_target_met':bool(correct.mean()>=.8),'confusion_matrix':cm.tolist(),'speaker_ids':{n:len(g) for n,g in zip(NAMES,groups)},'approximate_95_percent_speaker_bootstrap_intervals':dict(zip(['overall']+NAMES,ci)),'test_evaluated':True,'pretraining_overlap_verified':False,'internal_test_not_fresh_for_historical_models':True,'near_duplicate_screening_completed':False}
    np.savetxt(O/'confusion_matrix.csv',cm,fmt='%d',delimiter=','); np.save(O/'probabilities.npy',p)
    with (O/'predictions.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['embedding_index','source_client_id','actual','predicted','correct']+['probability_'+n for n in NAMES]); w.writerows([2444+i,it[i],NAMES[yt[i]],NAMES[pred[i]],int(correct[i]),*p[i].tolist()] for i in range(555))
    (O/'classification_report.json').write_text(json.dumps(classification_report(yt,pred,labels=LABELS,target_names=NAMES,output_dict=True,zero_division=0),indent=2)); (O/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2)); print('Results:',O); print('Status: PASS (execution)')
if __name__=='__main__': main()
