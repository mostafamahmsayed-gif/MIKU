from pathlib import Path
import time
import numpy as np
import pandas as pd
import torch
import joblib
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix, classification_report
from train_mlp_4047_701515 import AccentMLP, ACCENTS, MAPPING, CONFIGS, SEEDS, sha, read_json, save_json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path.cwd()
FEATURES = ROOT/'features_4047_701515'
MLP = ROOT/'results/mlp_4047_701515'
MODELS = ROOT/'models/classifiers/mlp_4047_701515'
OUT = ROOT/'results/ensembles_4047_701515'
CLASSES = [0,1,2]

def metrics(y, p):
    pred = p.argmax(axis=1)
    r = recall_score(y,pred,labels=CLASSES,average=None,zero_division=0)
    return dict(accuracy=float(accuracy_score(y,pred)), macro_f1=float(f1_score(y,pred,labels=CLASSES,average='macro',zero_division=0)), **{a+'_recall':float(v) for a,v in zip(ACCENTS,r)},minimum_recall=float(r.min()))

def average(probs, members):
    assert members and len(set(members))==len(members)
    p=np.mean(np.stack([probs[m] for m in members]),axis=0,dtype=np.float64)
    assert np.isfinite(p).all() and np.all(p>=0) and np.allclose(p.sum(axis=1),1,atol=1e-6)
    return p

def main():
    start=time.perf_counter(); torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    print('='*65+'\nMIKU - ENSEMBLES 4047 70/15/15\n'+'='*65)
    split=read_json(ROOT/'results/split_4047_701515_report.json')
    mlp=read_json(MLP/'mlp_training_report.json')
    classical=read_json(ROOT/'results/classical_4047_701515/classical_training_report.json')
    assert all(r['status']=='PASS' and not r['test_evaluated'] for r in [split,mlp,classical])
    hashes={FEATURES/k:v for k,v in split['output_file_hashes'].items()}
    for p,h in hashes.items(): assert sha(p)==h,p
    assert read_json(FEATURES/'label_mapping.json')==MAPPING
    x=np.load(FEATURES/'embeddings.npy',allow_pickle=False); y=np.load(FEATURES/'labels.npy',allow_pickle=False)
    s=np.load(FEATURES/'splits.npy',allow_pickle=False).astype(str)
    g=np.load(FEATURES/'speaker_ids.npy',allow_pickle=False).astype(str)
    m=pd.read_csv(FEATURES/'embedding_manifest.csv',dtype=str,keep_default_na=False)
    assert x.shape==(4047,192) and x.dtype==np.float32 and np.isfinite(x).all()
    assert m.embedding_index.astype(int).tolist()==list(range(4047))
    assert np.array_equal(y,m.accent.map(MAPPING).to_numpy()) and np.array_equal(s,m.split.to_numpy(dtype=str)) and np.array_equal(g,m.source_client_id.to_numpy(dtype=str))
    tr,va,te=[s==k for k in ['train','validation','test']]
    assert [int(z.sum()) for z in [tr,va,te]]==[2833,607,607]
    assert np.bincount(y[va],minlength=3).tolist()==[202,202,203]
    groups=[set(g[z]) for z in [tr,va,te]]
    assert all(groups[i].isdisjoint(groups[j]) for i,j in [(0,1),(0,2),(1,2)])
    keys=['source_clip','audio_path','accent','source_client_id','wav_sha256','previous_split']
    vm=m.loc[va,keys].reset_index(drop=True)
    old=vm.previous_split.to_numpy()=='validation'; added=vm.previous_split.to_numpy()=='train'
    assert old.sum()==133 and added.sum()==474 and np.all(old|added)
    yt=y[tr]; yv=y[va]; xv=x[va]; xt=x[tr]
    print('Feature and speaker alignment: PASS\nTraining: 2833 | Validation: 607 | Test: 607 reserved\nTest prediction: DISABLED')
    runs={k:[f'mlp_{k.lower()}_seed_{seed}' for seed in SEEDS] for k in CONFIGS}
    all_names=sum(runs.values(),[])
    summaries={r['run']:r for r in mlp['all_runs']}
    assert set(summaries)==set(all_names)
    vp={}; tp={}; model_records={}; protected={}
    for name in all_names:
        md=MODELS/name; rd=MLP/name; cfg=read_json(md/'config.json')
        assert cfg['run']==name and cfg['label_mapping']==MAPPING and not cfg['test_evaluated']
        assert cfg['feature_sha256']==hashes[FEATURES/'embeddings.npy'] and cfg['split_sha256']==hashes[FEATURES/'splits.npy']
        assert cfg['scaler_fit_on']=='train_only' and not cfg['encoder_fine_tuned'] and not cfg['embedding_normalize']
        for f,k in [('model.pt','model_sha256'),('scaler.joblib','scaler_sha256')]:
            assert sha(md/f)==cfg[k],md/f; protected[md/f]=cfg[k]
        for f in [md/'config.json',rd/'validation_predictions.csv']:
            protected[f]=sha(f)
        net=AccentMLP(cfg['hidden'],cfg['dropout']); net.load_state_dict(torch.load(md/'model.pt',map_location='cpu',weights_only=True),strict=True); net.eval()
        sc=joblib.load(md/'scaler.joblib')
        with torch.inference_mode():
            for arr,dest in [(xv,vp),(xt,tp)]:
                dest[name]=torch.softmax(net(torch.from_numpy(sc.transform(arr).astype(np.float32))),dim=1).numpy()
        saved=pd.read_csv(rd/'validation_predictions.csv',dtype=str,keep_default_na=False)
        assert saved[keys].equals(vm[keys]),name
        assert np.allclose(vp[name],saved[['probability_'+a for a in ACCENTS]].to_numpy(dtype=float),rtol=1e-5,atol=1e-7),name
        assert np.array_equal(vp[name].argmax(1),saved.predicted_accent.map(MAPPING).to_numpy()),name
        assert abs(metrics(yv,vp[name])['macro_f1']-summaries[name]['validation_macro_f1'])<1e-9,name
        model_records[name]={'model_dir':str(md.relative_to(ROOT)), 'model_sha256':cfg['model_sha256'],'scaler_sha256':cfg['scaler_sha256'],'config_sha256':protected[md/'config.json']}
        print(name,'| reproduced: PASS',flush=True)
    # Fixed groups plus a development-selected best-per-architecture group.
    best_per=[max(runs[k],key=lambda n:(summaries[n]['validation_macro_f1'],summaries[n]['minimum_recall'],summaries[n]['validation_accuracy'])) for k in CONFIGS]
    candidates={**{f'ENS_{k}':v for k,v in runs.items()},'ENS_AB':runs['A']+runs['B'],'ENS_BC':runs['B']+runs['C'],'ENS_ABC':runs['A']+runs['B']+runs['C'],'ENS_ALL12':all_names,'ENS_BEST4':best_per}
    rows=[]
    for name,members in candidates.items():
        p=average(vp,members); pt=average(tp,members); pred=p.argmax(1)
        val=metrics(yv,p); train=metrics(yt,pt)
        row=dict(run=name,members=len(members),training_accuracy=train['accuracy'],validation_accuracy=val['accuracy'],validation_macro_f1=val['macro_f1'],**{k:v for k,v in val.items() if k.endswith('_recall')},generalization_gap=train['accuracy']-val['accuracy'],original_133_validation_accuracy=metrics(yv[old],p[old])['accuracy'],added_474_validation_accuracy=metrics(yv[added],p[added])['accuracy'])
        rows.append(row); rd=OUT/name; rd.mkdir(exist_ok=True)
        save_json(rd/'config.json',dict(ensemble=name,aggregation='equal_softmax_mean',label_mapping=MAPPING,selection_on_validation=True,member_models=[dict(run=k,**model_records[k]) for k in members],test_evaluated=False))
        save_json(rd/'summary.json',row)
        df=vm.copy(); df['predicted_accent']=[ACCENTS[k] for k in pred]; df['correct']=pred==yv
        for i,a in enumerate(ACCENTS): df['probability_'+a]=p[:,i]
        df.to_csv(rd/'validation_predictions.csv',index=False)
        cm=confusion_matrix(yv,pred,labels=CLASSES); pd.DataFrame(cm,index=ACCENTS,columns=ACCENTS).to_csv(rd/'confusion_matrix.csv')
        (rd/'classification_report.txt').write_text(classification_report(yv,pred,labels=CLASSES,target_names=ACCENTS,digits=4,zero_division=0),encoding='utf-8')
        print(f"{name} | {len(members)} models | Val {val['accuracy']:.2%} | F1 {val['macro_f1']:.4f} | US/AU/UK "+' / '.join(f"{val[a+'_recall']:.2%}" for a in ACCENTS),flush=True)
    correct=np.stack([vp[n].argmax(1)==yv for n in all_names],axis=1)
    any_correct=correct.any(axis=1); all_correct=correct.all(axis=1)
    comp=vm.copy(); comp['correct_model_count']=correct.sum(1)
    for i,n in enumerate(all_names): comp[n]=correct[:,i]
    comp.to_csv(OUT/'model_complementarity.csv',index=False)
    oracle={'correct_at_least_one':int(any_correct.sum()),'all_correct':int(all_correct.sum()),'all_wrong':int((~any_correct).sum()),'oracle_accuracy':float(any_correct.mean()),'oracle_recall':{a:float(any_correct[yv==i].mean()) for i,a in enumerate(ACCENTS)}}
    df=pd.DataFrame(rows).sort_values(['validation_macro_f1','minimum_recall','validation_accuracy'],ascending=False)
    df.to_csv(OUT/'ensemble_comparison.csv',index=False)
    combined=pd.concat([df,pd.DataFrame(mlp['all_runs']),pd.DataFrame(classical['all_model_results']).rename(columns={'family':'run'})],ignore_index=True,sort=False).sort_values(['validation_macro_f1','minimum_recall','validation_accuracy'],ascending=False)
    combined.to_csv(OUT/'all_model_comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(10,5)); ax.bar(df.run,df.validation_accuracy*100); ax.axhline(100*mlp['best_validation_accuracy'],ls='--',label='Best single MLP'); ax.set(ylabel='Validation accuracy (%)',ylim=(0,100)); ax.tick_params(axis='x',rotation=35); ax.legend(); fig.tight_layout(); fig.savefig(OUT/'ensemble_accuracy.png',dpi=300); plt.close(fig)
    for p,h in {**hashes,**protected}.items(): assert sha(p)==h,p
    save_json(OUT/'ensemble_report.json',dict(status='PASS',training_recordings=2833,validation_recordings=607,reserved_test_recordings=607,ensemble_count=len(rows),individual_models_verified=len(all_names),best_ensemble=df.iloc[0].to_dict(),oracle=oracle,all_ensembles=rows,source_files_preserved=True,test_is_retrospective=True,additional_test_audio_hash_check='PENDING',test_predictions_generated=False,test_evaluated=False,processing_seconds=time.perf_counter()-start))
    print('\nENSEMBLE COMPARISON (percent except macro F1)')
    cols=['run','members','validation_accuracy','validation_macro_f1','american_recall','australian_recall','british_recall','minimum_recall','generalization_gap']
    show=df[cols].copy()
    for c in cols[2:]:
        if c!='validation_macro_f1': show[c]*=100
    print(show.round(4).to_string(index=False)); print('\nORACLE (not deployable):',oracle)
    print('Best ensemble:',df.iloc[0].run,'\nBest candidate including single models:',combined.iloc[0].run)
    print('Original files preserved: PASS\nTest evaluated: NO\nAdditional test audio hash check: PENDING\nResults:',OUT,'\nStatus: PASS')

if __name__=='__main__': main()
