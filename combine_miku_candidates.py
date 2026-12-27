from pathlib import Path
import hashlib, json, itertools
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
R=Path.cwd(); S=R/'results/independent_evaluation_600'; D=R/'dataset_independent_test_600'; O=R/'results/combined_ecapa_exploratory_600'
C=['american','australian','british']; PC=['probability_'+c for c in C]; IDS=['recording_id','source_clip','source_client_id','accent']
N=['historical_hybrid','historical_optimized_ens_d3','new_fta_baseline','new_fta_au125']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return pd.read_csv(p,dtype=str,keep_default_na=False)
def js(p): return json.loads(p.read_text(encoding='utf-8'))
def main():
 print('MIKU - COMBINED ECAPA EXPLORATORY EVALUATION')
 meta=D/'verified_metadata.csv'; t=read(meta); ver=js(R/'results/independent_local_verification.json'); assert ver['status']=='PASS' and sha(meta)==ver['verified_metadata_sha256']
 assert len(t)==600 and t.accent.value_counts().to_dict()==dict(american=200,australian=200,british=200)
 assert t.recording_id.is_unique and t.source_client_id.nunique()==300 and t.groupby('source_client_id').size().eq(2).all() and t.groupby('source_client_id').accent.nunique().eq(1).all()
 report=js(S/'evaluation_report.json'); assert report['status']=='PASS' and report['recordings']==600
 key=pd.MultiIndex.from_frame(t[IDS]); y=t.accent.map(dict(zip(C,range(3)))).to_numpy(); probs=[]; hashes={}
 for n in N:
  path=S/(n+'_predictions.csv'); f=read(path); k=pd.MultiIndex.from_frame(f[IDS]); assert k.is_unique and set(k)==set(key),n
  f=f.set_index(IDS).loc[key].reset_index(); p=f[PC].to_numpy(float); assert np.isfinite(p).all() and (p>=0).all() and np.allclose(p.sum(1),1,atol=1e-5)
  assert np.array_equal(np.array(C)[p.argmax(1)],f.predicted_accent.to_numpy())
  expected=next(x for x in report['results'] if x['candidate']==n); assert abs(np.mean(y==p.argmax(1))-expected['accuracy'])<1e-9
  for j,c in enumerate(C): assert abs(np.mean(p.argmax(1)[y==j]==j)-expected[c+'_recall'])<1e-9
  probs.append(p); hashes[n]=sha(path); print(n,'reference: PASS')
 P=np.stack(probs); correct=P.argmax(2)==y[None,:]; oracle=correct.any(0)
 print('Oracle overall:',oracle.mean()); print('Oracle US/AU/UK:',[float(oracle[y==j].mean()) for j in range(3)]); print('All models wrong:',int((~oracle).sum()))
 # Fixed, small grid: weights in quarters; modest class adjustments.
 weights=[np.array(w)/4 for w in itertools.product(range(5),repeat=4) if sum(w)==4]
 multipliers=[np.array([1.,a,b]) for a in [1.,1.05,1.10,1.15] for b in [.95,1.,1.05]]
 rows=[]; best=None; bestp=None; bestkey=None
 for w in weights:
  for m in multipliers:
   p=np.einsum('m,mnc->nc',w,P)*m; p/=p.sum(1,keepdims=True); pred=p.argmax(1); cm=confusion_matrix(y,pred,labels=[0,1,2]); r=cm.diagonal()/cm.sum(1); acc=float(np.mean(pred==y)); f1=float(f1_score(y,pred,labels=[0,1,2],average='macro',zero_division=0)); adjustment=float(np.abs(m-1).sum()); row=dict(**{n+'_weight':float(v) for n,v in zip(N,w)},**{c+'_multiplier':float(v) for c,v in zip(C,m)},**{c+'_recall':float(v) for c,v in zip(C,r)},minimum_recall=float(r.min()),accuracy=acc,macro_f1=f1,adjustment=adjustment,all_accents_ge80=bool(r.min()>=.8)); rows.append(row)
   rank=(r.min(),f1,acc,-adjustment,-int(np.count_nonzero(w)))
   if bestkey is None or rank>bestkey: bestkey=rank; best=row; bestp=p.copy()
 O.mkdir(parents=True,exist_ok=True); table=pd.DataFrame(rows).sort_values(['minimum_recall','macro_f1','accuracy','adjustment'],ascending=[False,False,False,True]); table.to_csv(O/'all_candidates.csv',index=False)
 pred=bestp.argmax(1); out=t.copy(); out['predicted_accent']=np.array(C)[pred]; out['correct']=pred==y
 for j,c in enumerate(PC): out[c]=bestp[:,j]
 out.to_csv(O/'best_predictions.csv',index=False); cm=confusion_matrix(y,pred,labels=[0,1,2]); pd.DataFrame(cm,index=C,columns=C).to_csv(O/'confusion_matrix.csv')
 for n in N: assert sha(S/(n+'_predictions.csv'))==hashes[n]
 result=dict(status='PASS',exploratory_only=True,selection_data_reused=True,untouched_final_test_required=True,training_performed=False,candidates=len(rows),input_prediction_sha256=hashes,oracle_accuracy=float(oracle.mean()),oracle_recall={c:float(oracle[y==j].mean()) for j,c in enumerate(C)},selected=best,confusion_matrix=cm.tolist())
 (O/'optimization_report.json').write_text(json.dumps(result,indent=2)); print('TOP 10\n',table.head(10).to_string(index=False)); print('SELECTED:',json.dumps(best,indent=2)); print('Confusion matrix:\n',cm); print('Candidates:',len(rows)); print('Fresh final test required: YES'); print('Results:',O); print('Status: PASS')
if __name__=='__main__': main()
