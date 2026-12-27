from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

parser=argparse.ArgumentParser()
parser.add_argument('--fta', type=Path, help='Historical ft_a_seed_42 validation_predictions.csv (133 rows)')
args=parser.parse_args()
root=Path.cwd(); classes=['american','australian','british']; ids=['source_clip','source_client_id','accent']; cols=['probability_'+c for c in classes]
old=root/'results/ens_d3_optimization_2999_verified'; mlp=root/'results/mlp_2999'; out=root/'results/historical_hybrid_2999'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return pd.read_csv(p,dtype={k:str for k in ids},keep_default_na=False)
def key(d): return pd.MultiIndex.from_frame(d[ids])
manifest=read(root/'dataset_2999/metadata_2999.csv'); base=manifest.loc[manifest.split=='validation',ids].reset_index(drop=True)
assert len(base)==133 and key(base).is_unique
assert base.accent.value_counts().to_dict()=={'british':45,'american':44,'australian':44}
assert set(base.source_client_id).isdisjoint(manifest.loc[manifest.split=='train','source_client_id'])
y=base.accent.map(dict(zip(classes,range(3)))).to_numpy()
inputs={}
def load(p):
    d=read(p); assert key(d).is_unique and set(key(d))==set(key(base)), f'Validation identity mismatch: {p}'
    d=d.set_index(ids).loc[key(base)].reset_index(); a=d[cols].to_numpy(float)
    assert np.isfinite(a).all() and (a>=0).all() and np.allclose(a.sum(1),1,atol=1e-5),p
    assert np.array_equal(np.array(classes)[a.argmax(1)],d.predicted_accent.to_numpy()),p
    inputs[str(p)]=sha(p); return a

def cm(a): return confusion_matrix(y,a.argmax(1),labels=[0,1,2])
print('MIKU - FINAL HISTORICAL HYBRID CLASS ADJUSTMENT')
report_path=old/'optimization_report.json'; report=json.loads(report_path.read_text()); inputs[str(report_path)]=sha(report_path)
assert report['status']=='PASS' and report['test_evaluated'] is False
members=['mlp_d_seed_42','mlp_d_seed_123','mlp_d_seed_2026']; assert report['members']==members
w=np.array(json.loads(report['best']['weights'])); s=np.array(json.loads(report['best']['class_multipliers']))
assert np.allclose(w,[5/13,4/13,4/13]) and np.allclose(s,[1,1.05,.95])
A=np.stack([load(mlp/m/'validation_predictions.csv') for m in members]); raw=np.einsum('m,mnc->nc',w,A); D=raw*s; D/=D.sum(1,keepdims=True)
ref=load(old/'best_validation_predictions.csv'); assert np.allclose(D,ref,atol=2e-6) and np.array_equal(D.argmax(1),ref.argmax(1))
assert np.array_equal(cm(D),[[38,2,4],[3,36,5],[3,4,38]])
B=load(mlp/'mlp_b_seed_2026/validation_predictions.csv'); assert np.array_equal(cm(B),[[37,3,4],[6,34,4],[3,2,40]])
print('Optimized ENS-D3 and historical MLP-B reproduced: PASS')
if args.fta:
    fp=args.fta
else:
    options=[root/'results/ft_a/ft_a_seed_42/validation_predictions.csv',root/'historical_fta_validation_predictions.csv']
    existing=[p for p in options if p.is_file()]; fp=existing[0] if len(existing)==1 else None
    if len(existing)>1: raise SystemExit('Multiple FT-A files found. Specify --fta explicitly.')
F=None
if fp is not None:
    F=load(fp); assert np.array_equal(cm(F),[[38,2,4],[3,34,7],[3,3,39]]),'Not the historical FT-A seed 42 reference'
    print('Historical FT-A reproduced: PASS')
else:
    print('Historical FT-A CSV not available locally; running MLP-B hybrid only.')
    print('For FT-A, download the original CSV from Drive and rerun with --fta.')

if F is None:
    raise SystemExit('Historical FT-A CSV required. Use --fta historical_fta_validation_predictions.csv')
previous=out/'with_fta'
report_path=previous/'hybrid_report.json'
prior=json.loads(report_path.read_text()); inputs[str(report_path)]=sha(report_path)
assert prior['status']=='PASS' and prior['test_evaluated'] is False
assert np.allclose([prior['best'][k] for k in ['ens_d3_weight','mlp_b_weight','ft_a_weight']],[.8,0,.2])
baseline=.8*D+.2*F
ref=load(previous/'best_validation_predictions.csv')
assert np.allclose(baseline,ref,atol=2e-6) and np.array_equal(baseline.argmax(1),ref.argmax(1))
assert np.array_equal(cm(baseline),[[38,2,4],[3,36,5],[4,2,39]])
print('84.96% hybrid reference reproduced: PASS')
records=[]; predictions={}
from itertools import product
for d,us,au,uk in product([.75,.8,.85],[.95,1.,1.05],[1.,1.05,1.1,1.15],[.95,1.,1.05]):
    a=(d*D+(1-d)*F)*np.array([us,au,uk]); a/=a.sum(1,keepdims=True)
    matrix=cm(a); r=matrix.diagonal()/matrix.sum(1); pred=a.argmax(1)
    name=f'D{d:.2f}_US{us:.2f}_AU{au:.2f}_UK{uk:.2f}'
    row=dict(candidate=name,ens_d3_weight=d,ft_a_weight=1-d,american_multiplier=us,australian_multiplier=au,british_multiplier=uk,american_recall=r[0],australian_recall=r[1],british_recall=r[2],minimum_recall=r.min(),accuracy=(pred==y).mean(),macro_f1=f1_score(y,pred,average='macro'),adjustment_distance=round(abs(d-.8)+abs(us-1)+abs(au-1)+abs(uk-1),10))
    records.append(row); predictions[name]=a
result=pd.DataFrame(records).sort_values(['minimum_recall','macro_f1','accuracy','adjustment_distance'],ascending=[False,False,False,True],kind='stable')
assert len(result)==108
best=result.iloc[0].to_dict(); p=predictions[best['candidate']]
assert best['minimum_recall']>=36/44
assert all(sha(Path(k))==v for k,v in inputs.items())
out=root/'results/final_historical_hybrid_adjustment_2999'; out.mkdir(parents=True,exist_ok=True)
result.to_csv(out/'all_candidates.csv',index=False)
pred=base.copy(); pred['predicted_accent']=np.array(classes)[p.argmax(1)]; pred['correct']=p.argmax(1)==y
for j,c in enumerate(cols): pred[c]=p[:,j]
pred.to_csv(out/'best_validation_predictions.csv',index=False)
pd.DataFrame(cm(p),index=classes,columns=classes).to_csv(out/'confusion_matrix.csv')
summary=dict(status='PASS',validation_recordings=133,exploratory_only=True,test_evaluated=False,candidate_count=len(records),best=best,ens_d3_members=members,ens_d3_weights=w.tolist(),ens_d3_class_multipliers=s.tolist(),input_sha256=inputs,selection='minimum recall, macro F1, accuracy, smallest adjustment distance',fusion='normalize weighted hybrid multiplied by final class multipliers')
(out/'optimization_report.json').write_text(json.dumps(summary,indent=2))
assert all(sha(Path(k))==v for k,v in inputs.items())
print('TOP 10 CONFIGURATIONS (fractions)')
print(result[['candidate','american_recall','australian_recall','british_recall','minimum_recall','accuracy','macro_f1']].head(10).to_string(index=False))
print('SELECTED:',json.dumps(best,indent=2)); print('Confusion matrix:',cm(p),sep='\n')
print('All accents >=80%:',best['minimum_recall']>=.8); print('All accents >=85%:',best['minimum_recall']>=.85)
print('Candidates:',len(records)); print('Original inputs preserved: PASS'); print('Test evaluated: NO'); print('Results:',out); print('Status: PASS')
