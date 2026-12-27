"""Development-only English/Scottish specialist reusing frozen epoch-7 pooling.
No encoder forwards, no test audio or test predictions, no existing weight updates.
Run in venv_whisper_accent from accent_evaluation.
"""
import argparse
import time
from pathlib import Path
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
import sklearn
import evaluate_miku_fresh_4020 as ev

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/miku_english_scottish_specialist_v1'
META_HASH = '1c7dd1f009cb23168bd61ccb7e30c38f8757a66e31d91bbedff6aae06ee23933'
BASELINE_CM = [[169,21,12],[11,171,21],[7,6,137]]
LABELS = tuple(ev.LABELS)
NTRAIN = 1889
GATES = (0.5, 1.0, 2.0, None)  # abs(English logit - Scottish logit), None = always
SPECS = [(kind,c) for kind in ('logistic','rbf_svm') for c in (.1,1.,10.)]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def make_model(kind,c):
    clf = (LogisticRegression(C=c, class_weight='balanced', max_iter=3000, random_state=42)
           if kind=='logistic' else SVC(C=c, kernel='rbf', gamma='scale', class_weight='balanced'))
    return make_pipeline(StandardScaler(),clf)


def route(logits, binary, gate):
    """Class 0 remains unchanged; only English/Scottish may be switched."""
    require(logits.ndim==2 and logits.shape[1]==3 and len(logits)==len(binary),'Bad routing shape')
    require(np.isfinite(logits).all() and np.isin(binary,[1,2]).all(),'Invalid routing input')
    base = logits.argmax(axis=1)
    use = base!=0
    if gate is not None:
        use &= np.abs(logits[:,1]-logits[:,2])<=gate
    pred = base.copy(); pred[use] = binary[use]
    return pred, use


def metrics(y,pred,speakers):
    cm=np.zeros((3,3),dtype=np.int64); np.add.at(cm,(y,pred),1)
    support=cm.sum(1); require((support>0).all(),'Missing validation class')
    r=cm.diagonal()/support
    sr=[]
    for k in range(3):
        ids=np.unique(speakers[y==k]); sr.append(float(np.mean([np.mean(pred[(y==k)&(speakers==s)]==k) for s in ids])))
    return dict(accuracy=float(np.trace(cm)/len(y)),balanced_accuracy=float(r.mean()),minimum_recall=float(r.min()),
        recall=dict(zip(LABELS,r.tolist())),mean_per_speaker_recall=dict(zip(LABELS,sr)),speaker_balanced_accuracy=float(np.mean(sr)),
        macro_f1=float(np.mean(2*cm.diagonal()/np.maximum(cm.sum(0)+support,1))),confusion_matrix=cm.tolist(),
        english_to_scottish=int(cm[1,2]),scottish_to_english=int(cm[2,1]),all_recall_targets_met=bool((r>=.8).all()))


def compare(y,logits,binary,gate,speakers):
    pred,use=route(logits,binary,gate); base=logits.argmax(1)
    report=metrics(y,pred,speakers)
    report.update(routed=int(use.sum()),changed=int((pred!=base).sum()),
        rescued_by_class={c:int(((y==k)&(base!=y)&(pred==y)).sum()) for k,c in enumerate(LABELS)},
        harmed_by_class={c:int(((y==k)&(base==y)&(pred!=y)).sum()) for k,c in enumerate(LABELS)})
    return report,pred


def eligible(r,base):
    # Conservative development guardrails: no deterioration in overall balanced recall,
    # English speaker-average recall, or speaker-balanced accuracy. Scottish may trade
    # some recall for English, but all clip-level recalls must remain >=80%.
    eps=1e-12
    return (r['all_recall_targets_met'] and r['recall']['english']>base['recall']['english']+eps
        and r['balanced_accuracy']+eps>=base['balanced_accuracy']
        and r['mean_per_speaker_recall']['english']+eps>=base['mean_per_speaker_recall']['english']
        and r['speaker_balanced_accuracy']+eps>=base['speaker_balanced_accuracy'])


def rank(r):
    return (min(r['recall']['english'],r['recall']['scottish']),
            min(r['mean_per_speaker_recall']['english'],r['mean_per_speaker_recall']['scottish']),
            r['balanced_accuracy'],r['speaker_balanced_accuracy'],-r['changed'])


def export_model(path,model):
    """Portable numeric parameters, avoiding pickle dependency for inference."""
    scaler,clf=model.steps[0][1],model.steps[1][1]
    require(clf.classes_.tolist()==[1,2],'Binary class order mismatch')
    d=dict(mean=scaler.mean_,scale=scaler.scale_,classes=clf.classes_,intercept=clf.intercept_)
    if isinstance(clf,LogisticRegression):
        d.update(kind=np.array('logistic'),coef=clf.coef_)
    else:
        d.update(kind=np.array('rbf_svm'),support_vectors=clf.support_vectors_,dual_coef=clf.dual_coef_,gamma=np.array(clf._gamma))
    np.savez_compressed(path,**d)


def portable_predict(path,x):
    with np.load(path,allow_pickle=False) as m:
        z=(np.asarray(x,dtype=np.float64)-m['mean'])/m['scale']
        if str(m['kind'])=='logistic':
            score=(z@m['coef'].T).ravel()+m['intercept'][0]
            return m['classes'][(score>0).astype(int)]
        else:
            sv=m['support_vectors']; dist=np.maximum((z*z).sum(1)[:,None]+(sv*sv).sum(1)[None,:]-2*z@sv.T,0.)
            score=(np.exp(-float(m['gamma'])*dist)@m['dual_coef'].T).ravel()+m['intercept'][0]
            return m['classes'][(score>=0).astype(int)]


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--threads',type=int,default=4,choices=(2,4,8,12))
    ap.add_argument('--batch-size',type=int,default=8,choices=(1,2,4,8,16))
    a=ap.parse_args()
    import finetune_whisper_cached as m
    from torch import nn
    t=time.perf_counter(); m.torch.set_num_threads(a.threads)
    require(ev.sha(ROOT/'dataset_whisper_2999/metadata.csv')==META_HASH,'Metadata changed')
    require(ev.sha(ev.HEAD)==ev.HEAD_HASH and m.EXPECTED==ev.ENCODER_HASH,'Frozen model changed')
    require(tuple(m.LABELS)==LABELS,'Wrong labels')
    dev,model,cfg,sig=m.setup()
    require(len(dev)==2444 and all(r['split']=='train' for r in dev[:NTRAIN]) and all(r['split']=='validation' for r in dev[NTRAIN:]),'Invalid cache row order')
    require(ev.js(m.BASE/'settings.json')==sig,'Cache settings mismatch')
    x=np.load(m.BASE/'activations.npy',mmap_mode='r'); done=np.load(m.BASE/'done.npy')
    require(x.shape==m.SHAPE and x.dtype==np.float32 and done.shape==(2444,) and done.dtype==np.bool_ and done.all(),'Cache incomplete or shape mismatch')
    cp=m.torch.load(ev.HEAD,map_location='cpu',weights_only=True)
    require(cp['signature']['cache']==sig and cp['validation']['epoch']==7 and cp['validation']['confusion_matrix']==BASELINE_CM,'Checkpoint mismatch')
    head=model.accent_classifier; orig=head.layer_weights.detach().clone()
    head.classifier=nn.Linear(cfg['accent_proj_size'],3); head.load_state_dict(cp['head'],strict=True)
    m.torch.testing.assert_close(head.layer_weights,orig,rtol=0,atol=0)
    head.eval().requires_grad_(False); del model,cp
    require(cfg['accent_proj_size']==256,'Expected 256 pooled features')
    y=np.array([LABELS.index(r['accent']) for r in dev],dtype=np.int64)
    sp=np.array([r['source_client_id'] for r in dev]); require(not set(sp[:NTRAIN])&set(sp[NTRAIN:]),'Speaker leakage')
    tr=np.flatnonzero((np.arange(len(y))<NTRAIN)&(y!=0)); va=slice(NTRAIN,None)
    require(len(tr)==1294 and (y[tr]==1).sum()==594 and (y[tr]==2).sum()==700,'Binary training counts changed')
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(stage='english_scottish_specialist_v1',metadata_sha256=META_HASH,encoder_sha256=ev.ENCODER_HASH,epoch7_sha256=ev.HEAD_HASH,
        cache_settings_sha256=ev.sha(m.BASE/'settings.json'),setup_sha256=ev.sha(ROOT/'finetune_whisper_cached.py'),encoder_definition_sha256=ev.sha(ROOT/'test_whisper_accent_local.py'),script_sha256=ev.sha(Path(__file__)),
        class_order=list(LABELS),train_counts=[594,700],validation_counts=[202,203,150],feature='epoch7 frozen projector + attention pooling, 256 dimensions',
        candidates=[list(s) for s in SPECS],gates=list(GATES),threads=a.threads,batch_size=a.batch_size,sklearn=sklearn.__version__,numpy=np.__version__,
        selection='English clip recall must improve; all clip recalls >=80%; clip balanced accuracy, English speaker-mean recall and speaker-balanced accuracy must not decrease. Rank eligible by min English/Scottish clip recall, min English/Scottish speaker recall, clip balanced accuracy, speaker balanced accuracy, fewer changed predictions. Otherwise retain epoch7.',
        limitations=['Development-only repeated validation; not independent acceptance evidence.','No concatenation tested, only cached individual recordings.','American predictions never changed when baseline predicts American; true American recall fixed by gate.','Class-balanced weights, not speaker-balanced training; no hard-negative mining in this stage.','Cache is checked for provenance, completion, finite entries and validation parity; raw cache file hash was not previously supplied.'])
    fp=OUT/'protocol.json'
    if fp.exists(): require(ev.js(fp)==protocol,'Protocol mismatch; preserve existing results or move result directory')
    else: ev.save(fp,protocol)
    if (OUT/'report.json').exists():
        print('Already complete:',OUT/'report.json'); return
    print('Frozen checkpoint, metadata, cache and class mapping: PASS',flush=True)
    feat=np.empty((len(dev),256),dtype=np.float32); logits=np.empty((len(dev),3),dtype=np.float32)
    with m.torch.inference_mode():
        for i in range(0,len(dev),a.batch_size):
            j=min(i+a.batch_size,len(dev)); b=m.torch.from_numpy(np.array(x[i:j],copy=True))
            require(bool(m.torch.isfinite(b).all()),'Nonfinite cache')
            z=head.mhap(head.projector(b)); l=head.classifier(z)
            require(bool(m.torch.isfinite(z).all() and m.torch.isfinite(l).all()),'Nonfinite pooled features')
            feat[i:j]=z.numpy(); logits[i:j]=l.numpy()
            if j%100<a.batch_size or j==len(dev): print(f'Pooled {j}/{len(dev)} | {time.perf_counter()-t:.1f}s',flush=True)
    basepred=logits[va].argmax(1); base=metrics(y[va],basepred,sp[va]); require(base['confusion_matrix']==BASELINE_CM,'Epoch7 validation parity failed')
    print('Epoch7 validation parity: PASS',flush=True)
    np.savez_compressed(OUT/'development_features.npz',features=feat,logits=logits,labels=y,speakers=sp,train_count=np.array(NTRAIN))
    print(f"Epoch7 baseline | US {base['recall']['american']:.2%} | EN {base['recall']['english']:.2%} | SC {base['recall']['scottish']:.2%} | balanced {base['balanced_accuracy']:.2%}",flush=True)
    candidates=[]; best=None; best_model=None; best_pred=None
    # Fit only 1294 English/Scottish training rows; US examples only used for full validation.
    for kind,c in SPECS:
        model=make_model(kind,c); model.fit(feat[tr].astype(np.float64),y[tr]); binary=model.predict(feat[va].astype(np.float64))
        for gate in GATES:
            r,pred=compare(y[va],logits[va],binary,gate,sp[va]); r.update(kind=kind,C=c,gate=gate,eligible=eligible(r,base))
            require(r['recall']['american']==base['recall']['american'],'American routing invariant failed')
            candidates.append(r)
            print(f"{kind:10} C={c:4g} gate={str(gate):4} | EN {r['recall']['english']:.2%} | SC {r['recall']['scottish']:.2%} | balanced {r['balanced_accuracy']:.2%} | E->S {r['english_to_scottish']:2} S->E {r['scottish_to_english']:2} | eligible {r['eligible']}",flush=True)
            if r['eligible'] and (best is None or rank(r)>rank(best)):
                best=r; best_model=model; best_pred=pred.copy()
    selected='epoch7' if best is None else 'specialist'
    artifact=None
    if best is not None:
        path=OUT/'selected_specialist.npz'; export_model(path,best_model)
        check=portable_predict(path,feat[va]); check_pred,_=route(logits[va],check,best['gate'])
        require(np.array_equal(check,best_model.predict(feat[va].astype(np.float64))) and np.array_equal(check_pred,best_pred),'Portable inference parity failed')
        artifact=dict(file=path.name,sha256=ev.sha(path),gate=best['gate'],kind=best['kind'],C=best['C'],feature='epoch7 pooled 256',parity='PASS')
        print('Portable specialist prediction parity: PASS',flush=True)
    else: best_pred=basepred
    ev.writecsv(OUT/'selected_validation_predictions.csv',[dict(cache_index=i,source_client_id=dev[i]['source_client_id'],source_clip=dev[i]['source_clip'],truth=LABELS[y[i]],baseline=LABELS[basepred[i-NTRAIN]],selected=LABELS[best_pred[i-NTRAIN]]) for i in range(NTRAIN,len(dev))])
    result=dict(status='SPECIALIST_DEVELOPMENT_COMPLETE',protocol_sha256=ev.sha(fp),baseline=base,candidates=candidates,selected=selected,selected_metrics=base if best is None else best,selected_artifact=artifact,feature_cache_sha256=ev.sha(OUT/'development_features.npz'),elapsed_seconds=round(time.perf_counter()-t,1),limitations=protocol['limitations'],test_predictions=0,encoder_forwards=0)
    ev.save(OUT/'report.json',result)
    print('Selected:',selected,flush=True); print(ev.js(OUT/'report.json')['selected_metrics'],flush=True); print('Results:',OUT/'report.json',flush=True)

if __name__=='__main__': main()
