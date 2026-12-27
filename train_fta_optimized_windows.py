"""Limited FT-A optimization sweep on the fixed 70/15/15 split, CPU only."""
from pathlib import Path
import hashlib, json, time, copy, random
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, recall_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path.cwd()
CACHE=ROOT/'activation_cache/ft_a_cpu_4047_701515'
REPORT=ROOT/'results/ft_a_cpu_windows_activation_extraction.json'
OUT=ROOT/'results/ft_a_optimized_4047_701515'
MODELS=ROOT/'models/classifiers/ft_a_optimized_4047_701515'
NAMES=['american','australian','british']
SEED=42

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()
def save(p,d):
    p.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')
def metrics(y,p):
    r=recall_score(y,p,labels=[0,1,2],average=None,zero_division=0)
    return dict(accuracy=float(accuracy_score(y,p)),macro_f1=float(f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0)),**{n+'_recall':float(v) for n,v in zip(NAMES,r)},minimum_recall=float(min(r)))
class Model(nn.Module):
    def __init__(self,weight,bias,mean,scale,trainable,dropout=(.4,.3)):
        super().__init__()
        self.projection=nn.Conv1d(6144,192,1)
        with torch.no_grad():
            self.projection.weight.copy_(weight); self.projection.bias.copy_(bias)
        self.projection.requires_grad_(trainable)
        self.register_buffer('embedding_mean',torch.tensor(mean,dtype=torch.float32))
        self.register_buffer('embedding_scale',torch.tensor(scale,dtype=torch.float32))
        self.classifier=nn.Sequential(nn.Linear(192,64),nn.ReLU(),nn.Dropout(dropout[0]),nn.Linear(64,32),nn.ReLU(),nn.Dropout(dropout[1]),nn.Linear(32,3))
    def forward(self,x):
        e=self.projection(x).squeeze(-1)
        return self.classifier((e-self.embedding_mean)/self.embedding_scale)

def main():
    start=time.perf_counter(); torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    report=json.loads(REPORT.read_text()); assert report['status']=='PASS' and report['test_activations']==0
    hashes=report['output_file_hashes']
    for name,digest in hashes.items(): assert sha(CACHE/name)==digest,name
    def load(n): return np.load(CACHE/n,allow_pickle=False)
    a=load('activations.npy'); e=load('original_embeddings.npy'); y=load('labels.npy'); s=load('speaker_ids.npy').astype(str); splits=load('splits.npy').astype(str)
    m=pd.read_csv(CACHE/'activation_manifest.csv',dtype=str,keep_default_na=False)
    assert a.shape==(3440,6144,1) and a.dtype==np.float32 and np.isfinite(a).all()
    assert e.shape==(3440,192) and np.isfinite(e).all()
    assert np.array_equal(m.activation_index.astype(int),np.arange(3440))
    assert np.array_equal(y,m.accent.map(dict(zip(NAMES,range(3))))) and np.array_equal(s,m.source_client_id) and np.array_equal(splits,m.split)
    tr=np.flatnonzero(splits=='train'); va=np.flatnonzero(splits=='validation')
    assert len(tr)==2833 and len(va)==607 and len(tr)+len(va)==3440
    assert len(set(s[tr]))==1370 and len(set(s[va]))==330 and set(s[tr]).isdisjoint(s[va])
    assert np.bincount(y[tr]).tolist()==[595,1644,594] and np.bincount(y[va]).tolist()==[202,202,203]
    state=torch.load(CACHE/'embedding_model.ckpt',map_location='cpu',weights_only=True)
    w=state['fc.conv.weight']; b=state['fc.conv.bias']; assert w.shape==(192,6144,1) and b.shape==(192,)
    del state
    X=torch.from_numpy(a); Y=torch.tensor(y,dtype=torch.long)
    with torch.no_grad(): rebuilt=torch.cat([F.conv1d(X[i:i+32],w,b).squeeze(-1) for i in range(0,len(X),32)]).numpy()
    errors=np.linalg.norm(rebuilt-e,axis=1)/np.linalg.norm(e,axis=1)
    assert np.isfinite(errors).all() and errors.max()<=.001
    scaler=StandardScaler().fit(e[tr]); mean=scaler.mean_; scale=scaler.scale_
    weights=np.array([1/(len(set(s[tr][y[tr]==y[i]]))*np.sum(s[tr]==s[i])) for i in tr],dtype=np.float32); weights/=weights.mean()
    assert np.allclose([weights[y[tr]==c].sum() for c in range(3)],len(tr)/3)
    print('Cache hashes, alignment, speaker independence: PASS')
    print('Projection reproduction max relative error:',float(errors.max()))
    print('Training: 2833 | Validation: 607 | Test: EXCLUDED')
    OUT.mkdir(parents=True,exist_ok=True); MODELS.mkdir(parents=True,exist_ok=True)
    summaries=[]
    experiments=[
        ('fta_lr_low',5e-5,.001,.005,(.4,.3),1.,False),
        ('fta_lr_very_low',2e-5,.001,.005,(.4,.3),1.,False),
        ('fta_regularized',1e-4,.001,.02,(.5,.4),1.,False),
        ('fta_au125',1e-4,.001,.005,(.4,.3),1.25,False),
        ('fta_au150',1e-4,.001,.005,(.4,.3),1.5,False),
        ('fta_scheduler',1e-4,.001,.005,(.4,.3),1.,True),
    ]
    for name,projection_lr,head_lr,head_wd,dropout,au_weight,use_scheduler in experiments:
        trainable=True
        run_weights=weights.copy()
        run_weights[y[tr]==1]*=au_weight
        run_weights/=run_weights.mean()
        print('Class weight totals:',[float(run_weights[y[tr]==c].sum()) for c in range(3)])
        random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
        model=Model(w,b,mean,scale,trainable,dropout)
        opt=torch.optim.AdamW([{'params':model.classifier.parameters(),'lr':head_lr,'weight_decay':head_wd}]+([{'params':model.projection.parameters(),'lr':projection_lr,'weight_decay':.0001}] if trainable else []))
        scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='max',factor=.5,patience=1,threshold=.0001) if use_scheduler else None
        generator=torch.Generator().manual_seed(SEED)
        def predict(idx):
            model.eval()
            with torch.no_grad(): logits=torch.cat([model(X[j]) for j in np.array_split(idx,max(1,(len(idx)+127)//128))]); prob=logits.softmax(1).numpy(); loss=float(F.cross_entropy(logits,Y[idx]))
            return metrics(y[idx],prob.argmax(1)),prob,loss
        best=None; history=[]; stale=0
        print('\n'+name,flush=True)
        for epoch in range(1,31):
            model.train()
            for pos in torch.randperm(len(tr),generator=generator).split(32):
                idx=tr[pos.numpy()]; wt=torch.from_numpy(run_weights[pos.numpy()]); opt.zero_grad(set_to_none=True)
                loss=(F.cross_entropy(model(X[idx]),Y[idx],reduction='none')*wt).mean(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
            tm,_,tl=predict(tr); vm,_,vl=predict(va)
            history.append(dict(epoch=epoch,train_loss=tl,validation_loss=vl,**{'train_'+k:v for k,v in tm.items()},**{'validation_'+k:v for k,v in vm.items()}))
            if scheduler is not None: scheduler.step(vm['macro_f1'])
            key=(vm['macro_f1'],-vl)
            improved=best is None or key>best[0]
            if improved: best=(key,epoch,copy.deepcopy(model.state_dict())); stale=0
            else: stale+=1
            print(f'Epoch {epoch:02d} | Train {tm["accuracy"]:.2%} | Val {vm["accuracy"]:.2%} | F1 {vm["macro_f1"]:.4f} | AU {vm["australian_recall"]:.2%}'+(' | BEST' if improved else ''),flush=True)
            if stale>=7: break
        model.load_state_dict(best[2]); tm,_,_=predict(tr); vm,prob,_=predict(va); pred=prob.argmax(1)
        assert torch.equal(model.projection.weight,w)==(not trainable)
        rd=OUT/name; md=MODELS/name; rd.mkdir(exist_ok=True); md.mkdir(exist_ok=True)
        torch.save(model.state_dict(),md/'model.pt'); torch.save(model.projection.state_dict(),md/'projection.pt'); torch.save(model.classifier.state_dict(),md/'classifier.pt')
        model.load_state_dict(torch.load(md/'model.pt',weights_only=True)); assert np.array_equal(predict(va)[1].argmax(1),pred)
        save(md/'config.json',dict(seed=SEED,hidden_layers=[64,32],dropout=list(dropout),projection_trainable=trainable,projection_lr=projection_lr,classifier_lr=head_lr,projection_weight_decay=.0001,classifier_weight_decay=head_wd,australian_multiplier=au_weight,scheduler=use_scheduler,optimizer='AdamW',batch_size=32,max_epochs=30,patience=7,gradient_clip=5,normalization='fixed training-only original embedding scaler',checkpoint_sha256=report['checkpoint_sha256'],activation_sha256=hashes['activations.npy'],model_sha256=sha(md/'model.pt'),label_mapping=dict(zip(NAMES,range(3))),test_evaluated=False))
        hist=pd.DataFrame(history); hist.to_csv(rd/'history.csv',index=False)
        p=m.iloc[va][['source_clip','source_client_id','accent']].copy(); p['predicted_accent']=[NAMES[i] for i in pred]; p['correct']=pred==y[va]
        for i,n in enumerate(NAMES): p['probability_'+n]=prob[:,i]
        p.to_csv(rd/'validation_predictions.csv',index=False)
        cm=confusion_matrix(y[va],pred,labels=[0,1,2]); pd.DataFrame(cm,index=NAMES,columns=NAMES).to_csv(rd/'confusion_matrix.csv')
        (rd/'classification_report.txt').write_text(classification_report(y[va],pred,labels=[0,1,2],target_names=NAMES,zero_division=0),encoding='utf-8')
        for filename,cols in [('accuracy_curve.png',['train_accuracy','validation_accuracy']),('loss_curve.png',['train_loss','validation_loss']),('accent_recall_curve.png',['validation_'+n+'_recall' for n in NAMES])]:
            ax=hist.plot(x='epoch',y=cols); ax.grid(alpha=.2); ax.figure.tight_layout(); ax.figure.savefig(rd/filename,dpi=300); plt.close(ax.figure)
        summary=dict(run=name,projection_lr=projection_lr,head_lr=head_lr,head_weight_decay=head_wd,dropout=list(dropout),australian_multiplier=au_weight,scheduler=use_scheduler,best_epoch=best[1],training_accuracy=tm['accuracy'],validation_accuracy=vm['accuracy'],validation_macro_f1=vm['macro_f1'],**{n+'_recall':vm[n+'_recall'] for n in NAMES},minimum_recall=vm['minimum_recall'],generalization_gap=tm['accuracy']-vm['accuracy'],test_evaluated=False)
        save(rd/'training_summary.json',summary); summaries.append(summary)
        print('Selected epoch:',best[1],'| Val:',f'{vm["accuracy"]:.2%}','| F1:',f'{vm["macro_f1"]:.4f}')
        print('US/AU/UK:',*[f'{vm[n+"_recall"]:.2%}' for n in NAMES]); print(cm)
    for name,digest in hashes.items(): assert sha(CACHE/name)==digest,name
    comparison=pd.DataFrame(summaries).sort_values(['validation_macro_f1','minimum_recall'],ascending=False)
    comparison.to_csv(OUT/'model_comparison.csv',index=False)
    print('Baseline FT-A: 78.09% accuracy, 0.780595 macro F1, 74.75% minimum recall')
    print('Best sweep candidate:',comparison.iloc[0]['run'])
    save(OUT/'training_report.json',dict(status='PASS',runs=summaries,training_recordings=2833,validation_recordings=607,test_evaluated=False,additional_test_audio_hash_check='PENDING',processing_seconds=time.perf_counter()-start))
    print('\nFINAL COMPARISON (fractions)\n',pd.DataFrame(summaries).to_string(index=False)); print('Original cache preserved: PASS\nTest evaluated: NO\nStatus: PASS')
if __name__=='__main__': main()
