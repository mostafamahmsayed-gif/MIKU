from pathlib import Path
import hashlib,json,time,os
import numpy as np,pandas as pd,soundfile as sf,joblib,torch
from torch import nn
import torch.nn.functional as F
import torchaudio
if not hasattr(torchaudio,'list_audio_backends'): torchaudio.list_audio_backends=lambda:['soundfile']
from speechbrain.lobes.features import Fbank
from speechbrain.processing.features import InputNormalization
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
from sklearn.metrics import confusion_matrix, f1_score, classification_report
R=Path.cwd(); D=R/'dataset_independent_test_600'; O=R/'results/independent_evaluation_600'; O.mkdir(parents=True,exist_ok=True)
C=['american','australian','british']; IDS=['source_clip','source_client_id','accent']; PC=['probability_'+c for c in C]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def js(p): return json.loads(p.read_text(encoding='utf-8'))
def read(p): return pd.read_csv(p,dtype=str,keep_default_na=False)
def load(p): return torch.load(p,map_location='cpu',weights_only=True)
def key(m): return pd.MultiIndex.from_frame(m[IDS])
def align(m,ref):
 assert key(m).is_unique and key(ref).is_unique and set(key(m))==set(key(ref)), 'Validation identities differ'
 return ref.set_index(IDS).loc[key(m)].reset_index()
def check(name,m,p,path):
 ref=align(m,read(path)); q=ref[PC].to_numpy(float); err=float(np.max(np.abs(p-q)))
 assert np.array_equal(p.argmax(1),q.argmax(1)) and err<=0.002,(name,err,'Validation reproduction failed')
 print(name,'validation reproduction: PASS | max probability error:',err,flush=True)
 return err
class MLP(nn.Module):
 def __init__(self):
  super().__init__(); self.network=nn.Sequential(nn.Linear(192,128),nn.ReLU(),nn.Dropout(.3),nn.Linear(128,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,3))
 def forward(self,x): return self.network(x)
def fta(s,a):
 w=s.get('projection.conv.weight',s.get('projection.weight')); b=s.get('projection.conv.bias',s.get('projection.bias'))
 assert w.shape==(192,6144,1) and torch.all(s['embedding_scale']>0)
 with torch.inference_mode():
  x=(F.conv1d(torch.from_numpy(a),w,b).squeeze(-1)-s['embedding_mean'])/s['embedding_scale']
  for i in [0,3,6]:
   x=F.linear(x,s[f'classifier.{i}.weight'],s[f'classifier.{i}.bias']); x=F.relu(x) if i!=6 else x
  return x.softmax(1).numpy()
def main():
 torch.set_num_threads(2); start=time.time()
 mf=R/'results/independent_candidate_freeze/frozen_candidate_manifest.json'; freeze=js(mf)
 assert sha(mf)==mf.with_suffix('.sha256').read_text().split()[0]
 for p,v in freeze['artifacts'].items(): assert sha(R/p)==v['sha256'],p
 assert freeze['candidate_count']==4 and not freeze['test_evaluated']
 verification=js(R/'results/independent_local_verification.json'); assert verification['status']=='PASS' and verification['historical_exact_pcm_overlap']==0
 assert sha(D/'verified_metadata.csv')==verification['verified_metadata_sha256']
 cfg=freeze['candidate_configurations']; dcfg=cfg['historical_optimized_ens_d3']; hcfg=cfg['historical_hybrid']
 models=[]
 for n in dcfg['members']:
  p=R/'models/classifiers/mlp_2999'/n; net=MLP(); net.load_state_dict(load(p/'model.pt'),strict=True); net.eval(); models.append((n,net,joblib.load(p/'scaler.joblib')))
 hs=load(R/freeze['historical_fta_checkpoint_directory']/'model.pt'); ns=load(R/cfg['new_fta_baseline']['checkpoint_directory']/'model.pt'); aus=load(R/cfg['new_fta_au125']['checkpoint_directory']/'model.pt')
 def dprob(e):
  with torch.inference_mode():
   probs=[net(torch.from_numpy(sc.transform(e).astype(np.float32))).softmax(1).numpy() for _,net,sc in models]
  p=np.einsum('m,mnc->nc',dcfg['member_weights'],np.stack(probs))*np.array(dcfg['class_multipliers']); return p/p.sum(1,keepdims=True)
 def hybrid(d,h):
  p=hcfg['ens_d3_weight']*d+hcfg['historical_fta_weight']*h; p*=np.array(hcfg['final_class_multipliers']); return p/p.sum(1,keepdims=True)
 enc=ECAPA_TDNN(input_size=80,channels=[1024,1024,1024,1024,3072],kernel_sizes=[5,3,3,3,1],dilations=[1,2,3,4,1],attention_channels=128,lin_neurons=192); enc.load_state_dict(load(R/'models/ecapa/embedding_model.ckpt'),strict=True); enc.eval(); fb=Fbank(n_mels=80).eval(); norm=InputNormalization(norm_type='sentence',std_norm=False).eval()
 def extract(p):
  x,sr=sf.read(p,dtype='float32'); assert sr==16000 and x.ndim==1 and np.isfinite(x).all()
  captured=[]; hook=enc.fc.register_forward_pre_hook(lambda mod,args:captured.append(args[0].detach().clone()))
  try:
   with torch.inference_mode(): e=enc(norm(fb(torch.from_numpy(x)[None,:]),torch.ones(1)),torch.ones(1)).reshape(192).numpy()
  finally: hook.remove()
  a=captured[0].numpy(); assert a.shape==(1,6144,1) and np.isfinite(a).all() and np.isfinite(e).all(); return a[0],e
 # Reproduce newer validation using verified existing activation cache.
 cache=R/'activation_cache/ft_a_cpu_4047_701515'; cr=js(R/'results/ft_a_cpu_windows_activation_extraction.json')
 for n,h in cr['output_file_hashes'].items(): assert sha(cache/n)==h,n
 cm=read(cache/'activation_manifest.csv'); va=cm.split.eq('validation').to_numpy(); assert va.sum()==607
 a=np.load(cache/'activations.npy',allow_pickle=False)[va]; m=cm.loc[va].reset_index(drop=True)
 errors={}; errors['new_fta_baseline']=check('New FT-A',m,fta(ns,a),R/'results/ft_a_baseline_4047_701515/ft_a_seed_42/validation_predictions.csv'); errors['new_fta_au125']=check('New FT-A AU125',m,fta(aus,a),R/'results/ft_a_optimized_4047_701515/fta_au125/validation_predictions.csv')
 # All original validation clips remain in the newer validation cache. Align by recording identity.
 old=read(R/'dataset_2999/metadata_2999.csv'); old=old[old.split=='validation'].reset_index(drop=True); assert len(old)==133
 idx=pd.Series(np.arange(len(m)),index=key(m)).loc[key(old)].to_numpy(); oa=a[idx]; oe=np.load(cache/'original_embeddings.npy',allow_pickle=False)[va][idx]
 d=dprob(oe); h=fta(hs,oa)
 errors['historical_fta']=check('Historical FT-A',old,h,R/'historical_fta_validation_predictions.csv'); errors['ens_d3']=check('Optimized ENS-D3',old,d,R/'results/ens_d3_optimization_2999_verified/best_validation_predictions.csv'); errors['hybrid']=check('Historical hybrid',old,hybrid(d,h),R/'results/final_historical_hybrid_adjustment_2999/best_validation_predictions.csv')
 print('ALL VALIDATION REFERENCES REPRODUCED. Starting independent inference.',flush=True)
 t=read(D/'verified_metadata.csv'); assert len(t)==600 and t.accent.value_counts().to_dict()==dict(american=200,australian=200,british=200)
 A=[]; E=[]
 for i,row in enumerate(t.to_dict('records'),1):
  p=D/row['path']; assert sha(p)==row['wav_sha256']; aa,ee=extract(p); A.append(aa); E.append(ee)
  if i%25==0: print(f'Extracted {i}/600 | {time.time()-start:.1f}s',flush=True)
 A=np.stack(A); E=np.stack(E); np.save(O/'activations.npy',A); np.save(O/'embeddings.npy',E)
 d=dprob(E); preds={'historical_hybrid':hybrid(d,fta(hs,A)),'historical_optimized_ens_d3':d,'new_fta_baseline':fta(ns,A),'new_fta_au125':fta(aus,A)}
 y=t.accent.map(dict(zip(C,range(3)))).to_numpy(); results=[]; sub=[]
 def score(y,p):
  mat=confusion_matrix(y,p,labels=[0,1,2]); r=np.divide(mat.diagonal(),mat.sum(1),out=np.full(3,np.nan),where=mat.sum(1)>0); return dict(accuracy=float(np.mean(y==p)),macro_f1=float(f1_score(y,p,labels=[0,1,2],average='macro',zero_division=0)),**{c+'_recall':float(v) for c,v in zip(C,r)},minimum_recall=float(np.min(r)))
 rng=np.random.default_rng(42); groups=[np.stack([np.flatnonzero(t.source_client_id.to_numpy()==s) for s in t.loc[t.accent==c,'source_client_id'].unique()]) for c in C]; boot=np.concatenate([g[rng.integers(0,len(g),size=(2000,len(g)))].reshape(2000,-1) for g in groups],axis=1)
 for name,p in preds.items():
  assert np.isfinite(p).all() and np.allclose(p.sum(1),1,atol=1e-5); pred=p.argmax(1); met=score(y,pred); correct=y==pred
  ci=np.quantile(correct[boot].mean(1),[.025,.975]); met.update(accuracy_ci_low=float(ci[0]),accuracy_ci_high=float(ci[1]))
  for j,c in enumerate(C):
   ci=np.quantile(correct[boot[:,j*200:(j+1)*200]].mean(1),[.025,.975]); met[c+'_recall_ci_low']=float(ci[0]); met[c+'_recall_ci_high']=float(ci[1])
  results.append(dict(candidate=name,**met,all_accents_ge80=met['minimum_recall']>=.8)); out=t.copy(); out['predicted_accent']=np.array(C)[pred]; out['correct']=correct
  for j,c in enumerate(PC): out[c]=p[:,j]
  out.to_csv(O/(name+'_predictions.csv'),index=False); pd.DataFrame(confusion_matrix(y,pred,labels=[0,1,2]),index=C,columns=C).to_csv(O/(name+'_confusion.csv')); (O/(name+'_classification_report.txt')).write_text(classification_report(y,pred,target_names=C,labels=[0,1,2],zero_division=0))
  for col in ['quality_status','seen_sentence_in_previous_datasets']:
   for value in t[col].unique():
    mask=t[col].eq(value).to_numpy(); sub.append(dict(candidate=name,group=col,value=value,n=int(mask.sum()),**score(y[mask],pred[mask])))
  print(name,met,flush=True)
 res=pd.DataFrame(results).sort_values(['minimum_recall','macro_f1','accuracy'],ascending=False); res.to_csv(O/'comparison.csv',index=False); pd.DataFrame(sub).to_csv(O/'subgroup_results.csv',index=False)
 for p,v in freeze['artifacts'].items(): assert sha(R/p)==v['sha256'],p
 (O/'evaluation_report.json').write_text(json.dumps(dict(status='PASS',recordings=600,validation_reproduction_errors=errors,near_duplicate_screening_completed=False,exact_pcm_overlap=0,model_selection_dataset=True,untouched_final_test_required=True,training_performed=False,results=res.to_dict('records'),seconds=time.time()-start),indent=2))
 print('\nFINAL COMPARISON\n',res[['candidate','american_recall','australian_recall','british_recall','accuracy','minimum_recall','macro_f1','all_accents_ge80']].to_string(index=False)); print('Results:',O,'\nStatus: PASS')
if __name__=='__main__': main()
