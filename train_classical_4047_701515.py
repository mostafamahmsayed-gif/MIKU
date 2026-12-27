from pathlib import Path
import hashlib, json, time, warnings
from collections import Counter
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path.cwd()
FEATURES = ROOT / 'features_4047_701515'
RESULTS = ROOT / 'results/classical_4047_701515'
MODELS = ROOT / 'models/classifiers/classical_4047_701515'
ACCENTS = ['american','australian','british']
MAPPING = dict(zip(ACCENTS, range(3)))
CLASSES = [0,1,2]
SEED = 42
GRIDS = {
    'logistic':[{'C':c} for c in [.01,.1,1.,10.,100.]],
    'linear_svm':[{'C':c} for c in [.01,.1,1.,10.,100.]],
    'rbf_svm':[{'C':c,'gamma':g} for c in [.1,1.,10.,100.] for g in ['scale',.001,.005,.01]],
    'lda':[{'solver':'lsqr','shrinkage':s} for s in [None,'auto',.1,.5]]}

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def read_json(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def save_json(p,d): Path(p).write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')

def weights(y,g):
    sizes=Counter(g)
    class_groups={c:set(g[y==c]) for c in CLASSES}
    assert all(class_groups.values())
    assert sum(map(len,class_groups.values()))==len(sizes)
    w=np.array([1/(len(class_groups[int(c)])*sizes[s]) for c,s in zip(y,g)],dtype=np.float64)
    w/=w.mean()
    assert np.allclose([w[y==c].sum() for c in CLASSES],len(y)/3)
    assert np.isfinite(w).all() and (w>0).all()
    return w

def make_model(f,p):
    if f=='logistic': return LogisticRegression(C=p['C'],solver='lbfgs',max_iter=5000,random_state=SEED)
    if f=='linear_svm': return LinearSVC(C=p['C'],dual=False,max_iter=20000,random_state=SEED)
    if f=='rbf_svm': return SVC(C=p['C'],gamma=p['gamma'],kernel='rbf',probability=False,cache_size=512,random_state=SEED)
    if f=='lda': return LinearDiscriminantAnalysis(**p,priors=[1/3]*3)
    raise ValueError(f)

def fit(f,p,x,y,w):
    model=make_model(f,p)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if f=='lda': model.fit(x,y)
        else: model.fit(x,y,sample_weight=w)
    return model,[str(v.message) for v in caught]

def metrics(y,p):
    r=recall_score(y,p,labels=CLASSES,average=None,zero_division=0)
    return {'accuracy':float(accuracy_score(y,p)), 'macro_f1':float(f1_score(y,p,labels=CLASSES,average='macro',zero_division=0)),
            **{f'{a}_recall':float(r[i]) for i,a in enumerate(ACCENTS)},'minimum_recall':float(r.min())}

def graph_cm(cm,p,title):
    fig,ax=plt.subplots(figsize=(6.5,5.5))
    ConfusionMatrixDisplay(cm,display_labels=[a.title() for a in ACCENTS]).plot(ax=ax,cmap='Blues',colorbar=False,values_format='d')
    ax.set_title(title); fig.tight_layout(); fig.savefig(p,dpi=300,bbox_inches='tight'); plt.close(fig)

def main():
    start=time.perf_counter()
    print('='*65+'\nMIKU - CLASSICAL 4047 70/15/15 RETRAINING\n'+'='*65)
    report=read_json(ROOT/'results/split_4047_701515_report.json')
    assert report['status']=='PASS' and report['embedding_shape']==[4047,192]
    assert report['encoder_fine_tuned'] is False and report['embedding_normalization'] is False
    assert report['test_evaluated'] is False and report['test_is_retrospective'] is True
    protected={FEATURES/k:v for k,v in report['output_file_hashes'].items()}
    for p,h in protected.items(): assert sha(p)==h,p
    m=pd.read_csv(FEATURES/'embedding_manifest.csv',dtype=str,keep_default_na=False)
    x=np.load(FEATURES/'embeddings.npy',allow_pickle=False)
    y=np.load(FEATURES/'labels.npy',allow_pickle=False)
    g=np.load(FEATURES/'speaker_ids.npy',allow_pickle=False).astype(str)
    s=np.load(FEATURES/'splits.npy',allow_pickle=False).astype(str)
    assert read_json(FEATURES/'label_mapping.json')==MAPPING
    assert x.shape==(4047,192) and x.dtype==np.float32 and np.isfinite(x).all()
    assert y.shape==g.shape==s.shape==(4047,) and len(m)==4047
    assert m.embedding_index.astype(int).tolist()==list(range(4047))
    assert np.array_equal(y,m.accent.map(MAPPING).to_numpy())
    assert np.array_equal(g,m.source_client_id.to_numpy(dtype=str)) and np.array_equal(s,m.split.to_numpy(dtype=str))
    assert m.source_clip.is_unique and m.wav_sha256.is_unique
    assert m.groupby('source_client_id').split.nunique().max()==1
    assert m.groupby('source_client_id').accent.nunique().max()==1
    expected={'train':[595,1644,594],'validation':[202,202,203],'test':[202,202,203]}
    for split,counts in expected.items(): assert np.bincount(y[s==split],minlength=3).tolist()==counts
    assert {k:len(set(g[s==k])) for k in expected}=={'train':1370,'validation':330,'test':369}
    tr=s=='train'; va=s=='validation'
    xt,yt,gt=x[tr],y[tr],g[tr]; xv,yv=x[va],y[va]
    vm=m.loc[va].reset_index(drop=True)
    old=vm.previous_split.to_numpy()=='validation'; new=vm.previous_split.to_numpy()=='train'
    assert old.sum()==133 and new.sum()==474 and (old|new).all()
    del x,y,g,s
    print('Input SHA256 and alignment: PASS\nSpeaker ID leakage: 0')
    print('Training: 2833 | Validation: 607 | Reserved test: 607')
    print('Test prediction and evaluation: DISABLED')
    RESULTS.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    w=weights(yt,gt)
    print('Training weight totals:',{a:round(float(w[yt==i].sum()),6) for i,a in enumerate(ACCENTS)})
    splitter=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    folds=[]; fold_info=[]; assignment=np.full(len(yt),-1)
    for i,(a,b) in enumerate(splitter.split(xt,yt,gt),1):
        assert set(gt[a]).isdisjoint(gt[b]) and set(yt[a])==set(yt[b])==set(CLASSES)
        assert (assignment[b]==-1).all(); assignment[b]=i
        sc=StandardScaler(); xa=sc.fit_transform(xt[a]); xb=sc.transform(xt[b])
        folds.append((i,xa,yt[a],xb,yt[b],weights(yt[a],gt[a])))
        fold_info.append(dict(fold=i,training_recordings=len(a),held_out_recordings=len(b),training_speakers=len(set(gt[a])),held_out_speakers=len(set(gt[b])),speaker_overlap=0,**{f'train_{name}':int((yt[a]==j).sum()) for j,name in enumerate(ACCENTS)},**{f'held_out_{name}':int((yt[b]==j).sum()) for j,name in enumerate(ACCENTS)}))
        print(f'Fold {i}: train {len(a)} | held out {len(b)} | overlap 0')
    assert (assignment>0).all()
    pd.DataFrame(fold_info).to_csv(RESULTS/'cross_validation_folds.csv',index=False)
    fm=m.loc[tr,['source_clip','source_client_id','accent']].copy(); fm['cv_held_out_fold']=assignment; fm.to_csv(RESULTS/'cross_validation_assignment.csv',index=False)
    search=[]; fold_rows=[]; bests={}; n=0
    print('\nHYPERPARAMETER SEARCH: 30 configurations, 150 fits')
    for f,grid in GRIDS.items():
        family=[]
        for p in grid:
            n+=1; rows=[]; t=time.perf_counter()
            for i,xa,ya,xb,yb,wa in folds:
                mdl,ws=fit(f,p,xa,ya,wa)
                met=metrics(yb,mdl.predict(xb)); rows.append(met)
                fold_rows.append(dict(configuration=n,family=f,parameters=json.dumps(p),fold=i,**met,warning_count=len(ws),warnings=' | '.join(ws)))
            r=dict(configuration=n,family=f,parameters=json.dumps(p),**{f'cv_mean_{k}':float(np.mean([v[k] for v in rows])) for k in rows[0]},cv_std_macro_f1=float(np.std([v['macro_f1'] for v in rows])),configuration_seconds=time.perf_counter()-t)
            family.append(r); search.append(r)
            print(f'[{n:02d}/30] {f} {p} | CV accuracy {r["cv_mean_accuracy"]:.2%} | F1 {r["cv_mean_macro_f1"]:.4f}',flush=True)
        bests[f]=max(family,key=lambda r:(r['cv_mean_macro_f1'],r['cv_mean_minimum_recall'],r['cv_mean_accuracy']))
        pd.DataFrame(search).to_csv(RESULTS/'hyperparameter_search.csv',index=False)
        pd.DataFrame(fold_rows).to_csv(RESULTS/'cross_validation_scores.csv',index=False)
    assert n==30 and len(fold_rows)==150
    sc=StandardScaler(); a=sc.fit_transform(xt); b=sc.transform(xv)
    summaries=[]
    print('\nFINAL MODEL TRAINING AND VALIDATION')
    for f,best in bests.items():
        md=MODELS/f; rd=RESULTS/f; md.mkdir(exist_ok=True); rd.mkdir(exist_ok=True)
        p=json.loads(best['parameters']); t=time.perf_counter(); mdl,ws=fit(f,p,a,yt,w); elapsed=time.perf_counter()-t
        assert mdl.classes_.tolist()==CLASSES
        pt=mdl.predict(a); pv=mdl.predict(b)
        mt=metrics(yt,pt); mv=metrics(yv,pv); mo=metrics(yv[old],pv[old]); mn=metrics(yv[new],pv[new])
        gap=mt['accuracy']-mv['accuracy']
        mp=md/'model.joblib'; sp=md/'scaler.joblib'
        joblib.dump(mdl,mp,compress=3); joblib.dump(sc,sp,compress=3)
        assert np.array_equal(joblib.load(mp).predict(joblib.load(sp).transform(xv)),pv)
        save_json(md/'config.json',dict(dataset='MIKU_4047_701515',model_family=f,parameters=p,encoder=report['encoder'],encoder_fine_tuned=False,embedding_dimensions=192,embedding_normalization=False,scaler='StandardScaler',scaler_fit_on='training_only',class_speaker_weighting=f!='lda',equal_lda_class_priors=f=='lda',label_mapping=MAPPING,seed=SEED,cv_folds=5,selection_metric='cv_mean_macro_f1',selected_cv_result=best,feature_sha256=protected[FEATURES/'embeddings.npy'],split_sha256=protected[FEATURES/'splits.npy'],model_sha256=sha(mp),scaler_sha256=sha(sp),test_evaluated=False))
        pred=vm[['source_clip','source_client_id','audio_path','accent','wav_sha256','previous_split']].copy(); pred['predicted_accent']=[ACCENTS[i] for i in pv]; pred['correct']=pv==yv; pred.to_csv(rd/'validation_predictions.csv',index=False)
        cm=confusion_matrix(yv,pv,labels=CLASSES); assert cm.sum()==607
        pd.DataFrame(cm,index=ACCENTS,columns=ACCENTS).to_csv(rd/'confusion_matrix.csv'); graph_cm(cm,rd/'confusion_matrix.png',f'{f.upper()} - 607 validation recordings')
        (rd/'classification_report.txt').write_text(classification_report(yv,pv,labels=CLASSES,target_names=ACCENTS,digits=4,zero_division=0),encoding='utf-8')
        row=dict(family=f,parameters=p,cv_macro_f1=best['cv_mean_macro_f1'],cv_accuracy=best['cv_mean_accuracy'],training_accuracy=mt['accuracy'],training_macro_f1=mt['macro_f1'],validation_accuracy=mv['accuracy'],validation_macro_f1=mv['macro_f1'],**{k:v for k,v in mv.items() if k.endswith('recall')},generalization_gap=gap,original_133_validation_metrics=mo,added_474_validation_metrics=mn,training_seconds=elapsed,classifier_size_bytes=mp.stat().st_size,scaler_size_bytes=sp.stat().st_size,model_reload_verification=True,training_warnings=ws,test_evaluated=False)
        save_json(rd/'training_summary.json',row); summaries.append(row)
        print(f'\n{f.upper()} | {p}\nTraining accuracy: {mt["accuracy"]:.2%}\nValidation accuracy: {mv["accuracy"]:.2%}\nMacro F1: {mv["macro_f1"]:.4f}')
        for name in ACCENTS: print(f'{name.title()} recall: {mv[name+"_recall"]:.2%}')
        print(f'Minimum recall: {mv["minimum_recall"]:.2%}\nGeneralization gap: {gap*100:.2f} pp\nOriginal 133 validation accuracy: {mo["accuracy"]:.2%}\nAdded 474 validation accuracy: {mn["accuracy"]:.2%}\nConfusion matrix:\n{cm}\nSaved model verification: PASS')
    comparison=pd.DataFrame(summaries).sort_values(['validation_macro_f1','minimum_recall','validation_accuracy'],ascending=False).reset_index(drop=True)
    comparison.to_csv(RESULTS/'model_comparison.csv',index=False)
    columns=['family','validation_accuracy','validation_macro_f1','american_recall','australian_recall','british_recall','minimum_recall','generalization_gap']
    shown=comparison[columns].copy()
    for col in columns:
        if col not in ('family','validation_macro_f1'): shown[col]=(shown[col]*100).round(2)
    print('\nMODEL COMPARISON (percent except macro F1)\n'+shown.to_string(index=False))
    subset_rows=[]
    for row in summaries:
        for name,key,count in [('original_133','original_133_validation_metrics',133),('added_474','added_474_validation_metrics',474)]:
            subset_rows.append(dict(family=row['family'],validation_subset=name,recordings=count,**row[key]))
    pd.DataFrame(subset_rows).to_csv(RESULTS/'validation_subset_comparison.csv',index=False)
    pos=np.arange(4)
    fig,ax=plt.subplots(figsize=(8,5)); ax.bar(pos,comparison.validation_accuracy*100); ax.axhline(90,ls='--',label='90% target'); ax.set(xticks=pos,xticklabels=comparison.family,ylim=(0,100),ylabel='Validation accuracy (%)',title='Classical classifiers - MIKU 70/15/15'); ax.legend(); fig.tight_layout(); fig.savefig(RESULTS/'accuracy_comparison.png',dpi=300); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5)); width=.24
    for i,name in enumerate(ACCENTS): ax.bar(pos+(i-1)*width,comparison[name+'_recall']*100,width,label=name.title())
    ax.axhline(90,ls='--',label='90% target'); ax.set(xticks=pos,xticklabels=comparison.family,ylim=(0,100),ylabel='Validation recall (%)',title='Per-accent recall - 607 validation recordings'); ax.legend(); fig.tight_layout(); fig.savefig(RESULTS/'accent_recall_comparison.png',dpi=300); plt.close(fig)
    for p,h in protected.items(): assert sha(p)==h,p
    best=comparison.iloc[0]
    out=dict(status='PASS',stage='classical_classifier_training',dataset='MIKU_4047_701515',sklearn_version=sklearn.__version__,training_recordings=2833,validation_recordings=607,reserved_test_recordings=607,training_speaker_ids=1370,encoder_frozen=True,cv_folds=5,hyperparameter_configurations=30,cross_validation_fits=150,final_classifiers_trained=4,speaker_id_leakage=0,scaler_training_only=True,hyperparameter_selection='CV macro F1',best_validation_macro_f1_model=best.family,best_validation_macro_f1=float(best.validation_macro_f1),best_validation_accuracy=float(comparison.validation_accuracy.max()),best_australian_recall=float(comparison.australian_recall.max()),best_minimum_recall=float(comparison.minimum_recall.max()),all_model_results=summaries,original_features_modified=False,test_is_retrospective=True,additional_test_audio_hash_check='PENDING',test_predictions_generated=False,test_evaluated=False,processing_seconds=time.perf_counter()-start)
    save_json(RESULTS/'classical_training_report.json',out)
    print('\n'+'='*65+'\nMIKU - CLASSICAL 70/15/15 FINAL REPORT\n'+'='*65)
    print('Training recordings: 2833\nValidation recordings: 607\nReserved test recordings: 607\nCross-validation fits: 150\nFinal classifiers trained: 4')
    print('Best model by validation macro F1:',best.family)
    for k in ['best_validation_accuracy','best_validation_macro_f1','best_australian_recall','best_minimum_recall']: print(k+':',f'{out[k]:.4f}' if 'f1' in k else f'{out[k]:.2%}')
    print('Speaker ID leakage: 0\nOriginal features modified: NO\nTest is retrospective: YES\nAdditional test audio hash check: PENDING\nTest evaluated: NO')
    print('Processing seconds:',round(out['processing_seconds'],2),'\nModels:',MODELS,'\nResults:',RESULTS,'\nStatus: PASS')

if __name__=='__main__': main()
