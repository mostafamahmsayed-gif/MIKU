"""Development-only fusion of original and frozen epoch-7 Whisper heads.
No encoder forward passes, no test predictions, no weight updates.
Run from accent_evaluation in venv_whisper_accent.
"""
import argparse
import copy
import time
from pathlib import Path
import numpy as np
import evaluate_miku_fresh_4020 as ev

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'results/miku_dual_head_development_v1'
LABELS = tuple(ev.LABELS)
META_HASH = '1c7dd1f009cb23168bd61ccb7e30c38f8757a66e31d91bbedff6aae06ee23933'
ORIGINAL_CM = [[109,62,31],[13,149,41],[2,28,120]]
EPOCH7_CM = [[169,21,12],[11,171,21],[7,6,137]]
# Fixed small grid; w is the epoch-7 weight, not the original-head weight.
CANDIDATES = [('original','probability',0.0),('epoch7','probability',1.0)] + [
    (f'{method}_epoch7_{int(100*w):02d}',method,w)
    for method in ('probability','logit') for w in (.25,.5,.75)]

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def softmax(x):
    z = np.asarray(x,dtype=np.float64)
    z = np.exp(z-z.max(axis=-1,keepdims=True))
    return z/z.sum(axis=-1,keepdims=True)

def fuse(original,epoch7,method,w):
    require(original.shape==epoch7.shape and original.ndim==2 and original.shape[1]==3,'Wrong logit shapes')
    require(np.isfinite(original).all() and np.isfinite(epoch7).all(),'Nonfinite logits')
    require(0<=w<=1,'Weight out of bounds')
    if method=='probability': return (1-w)*softmax(original)+w*softmax(epoch7)
    if method=='logit': return softmax((1-w)*original+w*epoch7)
    raise ValueError(method)

def metrics(y,prob,speakers):
    pred=prob.argmax(axis=1)
    cm=np.zeros((3,3),dtype=np.int64); np.add.at(cm,(y,pred),1)
    support=cm.sum(axis=1); require((support>0).all(),'Absent development class')
    recall=cm.diagonal()/support
    speaker_recall={}
    for k,c in enumerate(LABELS):
        ids=np.unique(speakers[y==k]); speaker_recall[c]=float(np.mean([np.mean(pred[(y==k)&(speakers==s)]==k) for s in ids]))
    return dict(accuracy=float(np.trace(cm)/len(y)),balanced_accuracy=float(recall.mean()),
        minimum_recall=float(recall.min()),recall=dict(zip(LABELS,recall.tolist())),
        mean_per_speaker_recall=speaker_recall,macro_f1=float(np.mean(2*cm.diagonal()/np.maximum(cm.sum(0)+support,1))),
        confusion_matrix=cm.tolist(),all_recall_targets_met=bool((recall>=.8).all()),
        mean_max_probability=float(prob.max(1).mean()),negative_log_likelihood=float(-np.log(np.maximum(prob[np.arange(len(y)),y],1e-300)).mean()))

def score_candidates(y,original,epoch7,speakers):
    reports=[]
    for name,method,w in CANDIDATES:
        p=fuse(original,epoch7,method,w)
        reports.append(dict(name=name,method=method,epoch7_weight=w,original_weight=1-w,**metrics(y,p,speakers)))
    # Prioritize weakest class; then balanced accuracy; then overall accuracy.
    # Exact ties favor a single head; final ties favor epoch7, the incumbent.
    def key(r): return (r['minimum_recall'],r['balanced_accuracy'],r['accuracy'],r['epoch7_weight'] in (0.,1.),r['epoch7_weight']==1.)
    return reports,max(reports,key=key)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--threads',type=int,default=4,choices=(2,4,8,12)); ap.add_argument('--batch-size',type=int,default=8,choices=(1,2,4,8,16)); a=ap.parse_args()
    import finetune_whisper_cached as m
    from torch import nn
    t=time.perf_counter(); m.torch.set_num_threads(a.threads)
    require(ev.sha(ROOT/'dataset_whisper_2999/metadata.csv')==META_HASH,'Development metadata changed')
    require(m.EXPECTED==ev.ENCODER_HASH and tuple(m.LABELS)==LABELS,'Encoder or class mapping mismatch')
    require(ev.sha(ev.HEAD)==ev.HEAD_HASH,'Wrong epoch-7 checkpoint')
    dev,model,cfg,sig=m.setup()
    require(len(dev)==2444 and all(r['split']=='train' for r in dev[:1889]) and all(r['split']=='validation' for r in dev[1889:]),'Cache row order mismatch')
    require([cfg['accent_to_id'][c] for c in LABELS]==[1,0,2],'Original mapping mismatch')
    require(ev.js(m.BASE/'settings.json')==sig,'Cache settings mismatch')
    x=np.load(m.BASE/'activations.npy',mmap_mode='r'); done=np.load(m.BASE/'done.npy')
    require(x.shape==m.SHAPE and x.dtype==np.float32 and done.shape==(2444,) and done.dtype==np.bool_ and done.all(),'Incomplete or wrong activation cache')
    cp=m.torch.load(ev.HEAD,map_location='cpu',weights_only=True)
    require(cp['signature']['cache']==sig and cp['validation']['epoch']==7 and cp['validation']['confusion_matrix']==EPOCH7_CM,'Epoch-7 provenance mismatch')
    original=model.accent_classifier; ft=copy.deepcopy(original)
    ft.classifier=nn.Linear(cfg['accent_proj_size'],3); ft.load_state_dict(cp['head'],strict=True)
    original.eval().requires_grad_(False); ft.eval().requires_grad_(False)
    m.torch.testing.assert_close(original.layer_weights,ft.layer_weights,rtol=0,atol=0)
    del model,cp
    rows=dev[1889:]; y=np.array([LABELS.index(r['accent']) for r in rows],dtype=np.int64); speakers=np.array([r['source_client_id'] for r in rows])
    require(len(set(speakers))==293,'Unexpected validation speaker IDs') # 161 + 107 + 25
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(stage='development_only_dual_head_v1',metadata_sha256=META_HASH,encoder_sha256=ev.ENCODER_HASH,epoch7_sha256=ev.HEAD_HASH,
        cache_settings_sha256=ev.sha(m.BASE/'settings.json'),setup_sha256=ev.sha(ROOT/'finetune_whisper_cached.py'),encoder_definition_sha256=ev.sha(ROOT/'test_whisper_accent_local.py'),script_sha256=ev.sha(Path(__file__)),
        candidates=[list(c) for c in CANDIDATES],class_order=list(LABELS),validation_count=555,threads=a.threads,batch_size=a.batch_size,
        selection='maximize minimum clip-level class recall, then balanced accuracy, then overall accuracy; exact ties prefer one head, then incumbent epoch7; remaining ties fixed candidate order',
        limitations=['Validation set has previously been used for model development; exploratory selection, not independent performance.','Epoch7 trained on train split; no stacking fitted on in-sample predictions.','No fresh or historical test predictions read.','No multi-utterance or concatenated audio performance evaluated here.','No encoder forward pass or training; head computation only.'])
    fp=OUT/'protocol.json'
    if fp.exists(): require(ev.js(fp)==protocol,'Protocol differs; preserve old output')
    else: ev.save(fp,protocol)
    print('Model hashes, class mapping, cache and shared layer fusion: PASS',flush=True)
    aa=[]; zz=[]
    with m.torch.inference_mode():
        for i in range(1889,2444,a.batch_size):
            b=m.torch.from_numpy(np.array(x[i:min(i+a.batch_size,2444)],copy=True))
            require(bool(m.torch.isfinite(b).all()),'Nonfinite cached activations')
            aa.append(m.classify(original,b)[:,[1,0,2]].numpy()); zz.append(m.classify(ft,b).numpy())
            n=min(i+a.batch_size,2444)-1889
            if n==555 or n%100<a.batch_size: print(f'Cached validation heads {n}/555 | {time.perf_counter()-t:.1f}s',flush=True)
    o=np.concatenate(aa).astype(np.float64); z=np.concatenate(zz).astype(np.float64)
    require(metrics(y,softmax(o),speakers)['confusion_matrix']==ORIGINAL_CM,'Original head parity failed')
    require(metrics(y,softmax(z),speakers)['confusion_matrix']==EPOCH7_CM,'Epoch-7 head parity failed')
    print('Both baseline validation confusion matrices: PASS',flush=True)
    reports,best=score_candidates(y,o,z,speakers)
    for r in reports:
        print(f"{r['name']:25} | accuracy {r['accuracy']:.2%} | US {r['recall']['american']:.2%} | EN {r['recall']['english']:.2%} | SC {r['recall']['scottish']:.2%} | min {r['minimum_recall']:.2%}",flush=True)
    records=[]
    for i,r in enumerate(rows):
        rec=dict(index=i+1889,source_client_id=r['source_client_id'],source_clip=r['source_clip'],wav_sha256=r['wav_sha256'],truth=r['accent'])
        for k,c in enumerate(LABELS): rec['original_logit_'+c]=float(o[i,k]); rec['epoch7_logit_'+c]=float(z[i,k])
        records.append(rec)
    ev.writecsv(OUT/'validation_logits.csv',records)
    result=dict(status='DEVELOPMENT_FUSION_COMPLETE',protocol_sha256=ev.sha(fp),candidates=reports,selected_development_candidate=best,
        selected_is_dual_head=bool(0<best['epoch7_weight']<1),validation_logits_sha256=ev.sha(OUT/'validation_logits.csv'),elapsed_seconds=round(time.perf_counter()-t,1),limitations=protocol['limitations'])
    ev.save(OUT/'report.json',result)
    print('Selected on development validation:',best['name']); print('Results:',OUT/'report.json'); print('Status: DEVELOPMENT_FUSION_COMPLETE | test 0 | encoder forward 0 | no training')

if __name__=='__main__': main()
