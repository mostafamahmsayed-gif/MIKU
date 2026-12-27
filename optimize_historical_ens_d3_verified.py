from pathlib import Path
from itertools import combinations, product
import json, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path.cwd()
OLD = ROOT / 'results/mlp_2999'
ENS = ROOT / 'results/ensembles_2999'
OUT = ROOT / 'results/ens_d3_optimization_2999_verified'
OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ['american','australian','british']
PROBS = ['probability_'+c for c in CLASSES]
IDS = ['source_clip','source_client_id','accent']
TARGET_CM = np.array([[36,2,6],[4,35,5],[3,3,39]])

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return pd.read_csv(p,dtype={k:str for k in IDS},keep_default_na=False)
def key(d): return pd.MultiIndex.from_frame(d[IDS])
def aligned(p, base):
    d=read(p); assert key(d).is_unique, p
    assert set(key(d))==set(key(base)), p
    return d.set_index(IDS).loc[key(base)].reset_index()

def probs(d):
    a=d[PROBS].to_numpy(float)
    assert np.isfinite(a).all() and (a>=0).all() and np.allclose(a.sum(1),1,atol=1e-5)
    return a

print('MIKU - HISTORICAL ENS-D3 OPTIMIZATION',flush=True)
manifest=read(ROOT/'dataset_2999/metadata_2999.csv')
base=manifest[manifest.split=='validation'][IDS].reset_index(drop=True)
assert len(base)==133 and key(base).is_unique
assert base.accent.value_counts().to_dict()=={'british':45,'american':44,'australian':44}
assert set(base.source_client_id).isdisjoint(manifest[manifest.split=='train'].source_client_id)
y=base.accent.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
files=sorted(OLD.glob('mlp_*_seed_*/validation_predictions.csv'))
assert len(files)==12, f'Expected 12 historical validation files, found {len(files)}'
names=[p.parent.name for p in files]
P=[]
for p in files:
    d=aligned(p,base); a=probs(d)
    assert np.array_equal(np.array(CLASSES)[a.argmax(1)],d.predicted_accent.to_numpy()), p
    P.append(a)
P=np.stack(P)
# Read the exact membership from the original scientific report.
report_path=ENS/'ensemble_report.json'
historical=json.loads(report_path.read_text(encoding='utf-8'))
assert historical['status']=='PASS' and historical['test_evaluated'] is False
config=next(r for r in historical['ensemble_results'] if r['ensemble_name']=='ens_d')
members=config['members']
assert members==['mlp_d_seed_42','mlp_d_seed_123','mlp_d_seed_2026']
assert config['aggregation']=='equal_weight_mean_softmax'
assert config['class_order']==CLASSES
assert np.allclose(config['member_weights'],[1/3]*3)
assert digest(ROOT/'features_2999/embeddings.npy')==historical['feature_sha256']
for name in members:
    for filename, expected in historical['member_artifact_sha256'][name].items():
        assert digest(ROOT/'models/classifiers/mlp_2999'/name/filename)==expected, (name,filename)
refs=[ENS/'ens_d/validation_predictions.csv',report_path]
ref=aligned(refs[0],base)
ref_pred=ref.predicted_accent.map({c:i for i,c in enumerate(CLASSES)}).to_numpy()
A=P[[names.index(name) for name in members]]
mean=A.mean(0)
assert np.array_equal(mean.argmax(1),ref_pred), 'Original prediction mismatch'
assert np.array_equal(confusion_matrix(y,ref_pred,labels=[0,1,2]),TARGET_CM)
if all(c in ref for c in PROBS):
    assert np.allclose(mean,probs(ref),atol=2e-6,rtol=1e-5), 'Original probability mismatch'
print('Original ENS-D3 members:',members)
print('Historical prediction reference reproduced: PASS')
# Conservative, predetermined search: one member at a time, plus small class multipliers.
weights=[np.ones(3)]
for j in range(3):
    for factor in [0.75,1.25,1.5]:
        w=np.ones(3); w[j]=factor; weights.append(w)
weights=[w/w.sum() for w in weights]
# Fix US multiplier at 1 to remove redundant global scale.
scales=[np.array([1.,au,uk]) for au,uk in product([.9,.95,1.,1.05,1.1,1.15,1.2],[.9,.95,1.,1.05,1.1])]
records=[]; predictions={}
for wi,w in enumerate(weights):
    mean=np.einsum('m,mnc->nc',w,A)
    for si,s in enumerate(scales):
        adjusted=mean*s; adjusted/=adjusted.sum(1,keepdims=True)
        pred=adjusted.argmax(1); cm=confusion_matrix(y,pred,labels=[0,1,2]); recall=cm.diagonal()/cm.sum(1)
        run=f'w{wi:02d}_s{si:02d}'; predictions[run]=(pred,adjusted,cm)
        records.append(dict(run=run,weight_index=wi,scale_index=si,american_recall=recall[0],australian_recall=recall[1],british_recall=recall[2],minimum_recall=recall.min(),validation_accuracy=(pred==y).mean(),macro_f1=f1_score(y,pred,average='macro'),adjustment=float(np.abs(w-1/3).sum()+np.abs(np.log(s)).sum()),weights=json.dumps(w.tolist()),class_multipliers=json.dumps(s.tolist())))
results=pd.DataFrame(records)
rank=['minimum_recall','macro_f1','validation_accuracy','adjustment']
ascending=[False,False,False,True]
results=results.sort_values(rank,ascending=ascending,kind='stable')
results.to_csv(OUT/'all_candidates.csv',index=False)
unit=next(i for i,s in enumerate(scales) if np.all(s==1))
subsets={'OPT-1 baseline':(results.weight_index==0)&(results.scale_index==unit),'OPT-2 weights':results.scale_index==unit,'OPT-3 class adjustment':results.weight_index==0,'OPT-4 combined':np.ones(len(results),dtype=bool)}
summary=[]
for label,mask in subsets.items():
    row=results.loc[mask].iloc[0].to_dict(); row['experiment']=label; summary.append(row)
    print(label, '| US/AU/UK:',*[f'{row[c+"_recall"]*100:.2f}%' for c in CLASSES], '| Min:',f'{row["minimum_recall"]*100:.2f}%', '| Acc:',f'{row["validation_accuracy"]*100:.2f}%')
best=summary[-1]; pred,p,cm=predictions[best['run']]
d=base.copy(); d['predicted_accent']=np.array(CLASSES)[pred]; d['correct']=pred==y
for j,c in enumerate(PROBS): d[c]=p[:,j]
d.to_csv(OUT/'best_validation_predictions.csv',index=False)
pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(OUT/'confusion_matrix.csv')
pd.DataFrame(summary).to_csv(OUT/'optimization_comparison.csv',index=False)
report={'status':'PASS','members':members,'candidate_count':len(results),'selection':'minimum recall, macro F1, accuracy, smallest adjustment','validation_recordings':133,'exploratory_only':True,'test_evaluated':False,'best':best,'input_sha256':{str(p.relative_to(ROOT)):digest(p) for p in files+refs}}
(OUT/'optimization_report.json').write_text(json.dumps(report,indent=2))
print('Selected weights:',best['weights']); print('Class multipliers:',best['class_multipliers']); print('Confusion matrix:\n',cm)
print('All accents >=80%:',best['minimum_recall']>=.8)
print('Candidates evaluated:',len(results)); print('Test evaluated: NO'); print('Results:',OUT); print('Status: PASS')
