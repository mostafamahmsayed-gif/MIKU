"""Development-only weighted English/Scottish specialist. Reuses Stage 34.1 features."""
import time
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import train_miku_english_scottish_specialist as prev
import evaluate_miku_fresh_4020 as ev

ROOT=Path(__file__).resolve().parent
SRC=ROOT/'results/miku_english_scottish_specialist_v1'
OUT=ROOT/'results/miku_speaker_balanced_specialist_v1'


def weights(y,sp,power):
    # Equal total class weight; per-speaker contribution proportional to n**(1-power).
    w=np.empty(len(y),dtype=float)
    for k in (1,2):
        ix=np.flatnonzero(y==k)
        _,inv,n=np.unique(sp[ix],return_inverse=True,return_counts=True)
        w[ix]=n[inv].astype(float)**(-power)
        w[ix]*=(len(y)/2)/w[ix].sum()
    return w


def main():
    t=time.perf_counter(); req=prev.require
    old=ev.js(SRC/'report.json'); p=ev.js(SRC/'protocol.json')
    req(old['selected']=='specialist','Previous selected specialist required')
    req(ev.sha(SRC/'protocol.json')==old['protocol_sha256'],'Prior protocol hash mismatch')
    req(p['metadata_sha256']==prev.META_HASH and p['epoch7_sha256']==ev.HEAD_HASH and p['encoder_sha256']==ev.ENCODER_HASH,'Wrong prior provenance')
    req(ev.sha(ROOT/'dataset_whisper_2999/metadata.csv')==prev.META_HASH,'Metadata changed')
    req(ev.sha(SRC/'development_features.npz')==old['feature_cache_sha256'],'Feature hash mismatch')
    req(ev.sha(SRC/old['selected_artifact']['file'])==old['selected_artifact']['sha256'],'Prior specialist changed')
    with np.load(SRC/'development_features.npz',allow_pickle=False) as f:
        x=f['features'].astype(float); logits=f['logits']; y=f['labels']; sp=f['speakers']; n=int(f['train_count'])
    req(n==1889 and x.shape==(2444,256) and logits.shape==(2444,3) and y.shape==sp.shape==(2444,), 'Invalid cache shapes')
    req(np.isfinite(x).all() and np.isfinite(logits).all() and np.isin(y,[0,1,2]).all(),'Bad cache values')
    req(not set(sp[:n])&set(sp[n:]),'Speaker leakage')
    req(np.bincount(y[:n],minlength=3).tolist()==[595,594,700] and np.bincount(y[n:],minlength=3).tolist()==[202,203,150],'Class counts changed')
    tr=np.flatnonzero((np.arange(len(y))<n)&(y!=0)); va=slice(n,None)
    base=prev.metrics(y[va],logits[va].argmax(1),sp[va]); req(base['confusion_matrix']==prev.BASELINE_CM,'Baseline parity failed')
    oldbin=prev.portable_predict(SRC/old['selected_artifact']['file'],x[va]); incumbent,oldpred=prev.compare(y[va],logits[va],oldbin,old['selected_artifact']['gate'],sp[va]); req(incumbent['confusion_matrix']==old['selected_metrics']['confusion_matrix'],'Prior specialist parity failed')
    specs=[(kind,c,power) for kind in ('logistic','rbf_svm') for c in (.03,.1,.3,1.) for power in (.5,1.)]
    protocol=dict(stage='speaker_balanced_specialist_v1',prior_report_sha256=ev.sha(SRC/'report.json'),feature_sha256=old['feature_cache_sha256'],script_sha256=ev.sha(Path(__file__)),specs=[list(s) for s in specs],gates=list(prev.GATES),weight='equal class mass; per-clip weight n_speaker**(-power), weighted scaling and classifier',selection='Must improve English recall vs incumbent, not reduce any other recall, balanced accuracy, English speaker mean or overall speaker balanced accuracy; rank using previous rank. Else keep incumbent.',limitations=['Reused development validation; no independent acceptance.','Individual clips only.','No hard-negative mining, no encoder inference, no test data accessed.'])
    OUT.mkdir(parents=True,exist_ok=True); fp=OUT/'protocol.json'
    if fp.exists(): req(ev.js(fp)==protocol,'Protocol mismatch; preserve prior results')
    else: ev.save(fp,protocol)
    if (OUT/'report.json').exists(): print('Already complete:',OUT/'report.json'); return
    print('Feature hash, baseline and prior specialist parity: PASS',flush=True)
    print('Incumbent:',incumbent,flush=True)
    best=None; bestmodel=None; bestpred=None; candidates=[]
    for kind,c,power in specs:
        w=weights(y[tr],sp[tr],power)
        clf=LogisticRegression(C=c,max_iter=3000,random_state=42) if kind=='logistic' else SVC(C=c,kernel='rbf',gamma='scale')
        model=make_pipeline(StandardScaler(),clf)
        model.fit(x[tr],y[tr],standardscaler__sample_weight=w,**{model.steps[-1][0]+'__sample_weight':w})
        binary=model.predict(x[va])
        for gate in prev.GATES:
            r,pred=prev.compare(y[va],logits[va],binary,gate,sp[va]); eps=1e-12
            ok=(r['recall']['english']>incumbent['recall']['english']+eps and all(r['recall'][k]+eps>=incumbent['recall'][k] for k in ('american','scottish')) and r['balanced_accuracy']+eps>=incumbent['balanced_accuracy'] and r['mean_per_speaker_recall']['english']+eps>=incumbent['mean_per_speaker_recall']['english'] and r['speaker_balanced_accuracy']+eps>=incumbent['speaker_balanced_accuracy'])
            r.update(kind=kind,C=c,power=power,gate=gate,eligible=bool(ok)); candidates.append(r)
            print(f'{kind:8} C={c:g} power={power:g} gate={gate} | EN {r["recall"]["english"]:.2%} | SC {r["recall"]["scottish"]:.2%} | speaker balanced {r["speaker_balanced_accuracy"]:.2%} | eligible {ok}',flush=True)
            if ok and (best is None or prev.rank(r)>prev.rank(best)): best=r; bestmodel=model; bestpred=pred.copy()
    artifact=None
    if best is not None:
        path=OUT/'selected_specialist.npz'; prev.export_model(path,bestmodel)
        b=prev.portable_predict(path,x[va]); pred,_=prev.route(logits[va],b,best['gate'])
        req(np.array_equal(b,bestmodel.predict(x[va])) and np.array_equal(pred,bestpred),'Portable parity failed')
        artifact=dict(file=path.name,sha256=ev.sha(path),gate=best['gate'],parity='PASS')
    result=dict(status='SPEAKER_BALANCED_SPECIALIST_COMPLETE',protocol_sha256=ev.sha(fp),incumbent=incumbent,candidates=candidates,selected='weighted_specialist' if best is not None else 'retain_stage34_1',selected_metrics=best if best is not None else incumbent,selected_artifact=artifact,encoder_forwards=0,test_predictions=0,elapsed_seconds=round(time.perf_counter()-t,1),limitations=protocol['limitations'])
    ev.save(OUT/'report.json',result); print('Selected:',result['selected'],flush=True); print(result['selected_metrics'],flush=True); print('Results:',OUT/'report.json',flush=True)

if __name__=='__main__': main()
