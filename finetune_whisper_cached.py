"""Cache fixed layer fusion, then fine-tune projector, pooling and 3-class output.
Uses the verified local EncoderOnly architecture; never loads test audio.
"""
import argparse, csv, hashlib, json, random, time, shutil, os
from collections import Counter
from pathlib import Path
import numpy as np
from test_whisper_accent_local import (ROOT, DIR, CKPT, EXPECTED, EncoderOnly,
    WhisperConfig, WhisperFeatureExtractor, load_file, torch, sf)
from torch import nn
from transformers.models.whisper.modeling_whisper import WhisperEncoder

LABELS={'american':0,'english':1,'scottish':2}
BASE=ROOT/'cache_whisper_fixed_fusion_2999'
OUT=ROOT/'models/whisper_head_cached/seed_42'
SHAPE=(2444,1500,768)

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def write_json(p,obj):
    tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8'); tmp.replace(p)

def save(p,obj):
    tmp=p.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(p)

def setup():
    meta=ROOT/'dataset_whisper_2999/metadata.csv'
    with meta.open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['split'] in ('train','validation')]
    train=[r for r in rows if r['split']=='train']; val=[r for r in rows if r['split']=='validation']
    assert Counter(r['accent'] for r in train)=={'american':595,'english':594,'scottish':700}
    assert Counter(r['accent'] for r in val)=={'american':202,'english':203,'scottish':150}
    assert not {r['source_client_id'] for r in train}&{r['source_client_id'] for r in val}
    assert not {r['pcm_sha256'] for r in train}&{r['pcm_sha256'] for r in val}
    assert sha(CKPT)==EXPECTED
    cfg=json.loads((DIR/'config.json').read_text()); cfg.pop('model_type',None)
    c=WhisperConfig(**cfg)
    for k in ('accent_proj_size','accent_attention_heads','num_accents'): setattr(c,k,cfg[k])
    model=EncoderOnly(c)
    raw=load_file(str(CKPT),device='cpu'); assert len(raw)==197
    model.load_state_dict({k.removeprefix('model.encoder.'):v for k,v in raw.items()},strict=True); del raw
    model.eval().requires_grad_(False)
    sig=dict(checkpoint=EXPECTED,metadata=sha(meta),config=sha(DIR/'config.json'),processor=sha(DIR/'processor_config.json'),shape=list(SHAPE),dtype='float32',fusion='original_softmax_13_layers',torch=str(torch.__version__),class_order=list(LABELS))
    return train+val, model, cfg, sig

def classify(head,x): return head.classifier(head.mhap(head.projector(x)))

def cache(rows,model,sig,limit):
    BASE.mkdir(parents=True,exist_ok=True)
    data=BASE/'activations.npy'; flags=BASE/'done.npy'; settings=BASE/'settings.json'
    if settings.exists():
        assert json.loads(settings.read_text())==sig,'Cache signature mismatch'
        assert data.exists() and flags.exists(),'Incomplete cache initialization; inspect directory'
        x=np.load(data,mmap_mode='r+'); done=np.load(flags,mmap_mode='r+')
    else:
        assert not data.exists() and not flags.exists(),'Untracked cache files; inspect directory'
        required=np.prod(SHAPE,dtype=np.int64)*4
        assert shutil.disk_usage(BASE).free>required+1_000_000_000,'Need at least 12.3 GB free for FP32 cache'
        x=np.lib.format.open_memmap(data,mode='w+',dtype=np.float32,shape=SHAPE)
        done=np.lib.format.open_memmap(flags,mode='w+',dtype=np.bool_,shape=(SHAPE[0],)); done[:]=False; done.flush()
        write_json(settings,sig)
    assert x.shape==SHAPE and x.dtype==np.float32 and done.shape==(SHAPE[0],) and done.dtype==np.bool_
    fe=WhisperFeatureExtractor(**json.loads((DIR/'processor_config.json').read_text())['feature_extractor'])
    head=model.accent_classifier
    weights=head.layer_weights.softmax(-1)
    start=time.perf_counter(); new=0; verified=False
    print(f'Cache already completed: {int(done.sum())}/{len(rows)}',flush=True)
    with torch.inference_mode():
        for i,r in enumerate(rows):
            if done[i]: continue
            if limit and new>=limit: break
            p=Path(r['audio_path']); p=p if p.is_absolute() else ROOT/p
            assert sha(p)==r['wav_sha256'],p
            audio,sr=sf.read(p,dtype='float32'); assert sr==16000 and audio.ndim==1 and 0<len(audio)<=480000
            features=fe(audio,sampling_rate=sr,return_tensors='pt').input_features
            states=WhisperEncoder.forward(model,features,output_hidden_states=True,return_dict=True).hidden_states
            assert len(states)==13
            fused=(torch.stack(states,dim=1)*weights.view(-1,1,1)).sum(dim=1)
            assert fused.shape==(1,1500,768) and torch.isfinite(fused).all()
            if not verified:
                old=head(states); actual=classify(head,fused)
                torch.testing.assert_close(old,actual,rtol=1e-5,atol=1e-5)
                print('Original head vs cached representation: PASS',flush=True); verified=True
            x[i]=fused[0].numpy(); x.flush(); done[i]=True; done.flush(); new+=1
            if new==1 or new%25==0 or i==len(rows)-1:
                print(f'Cached {int(done.sum())}/{len(rows)} | new {new} | {time.perf_counter()-start:.1f}s',flush=True)
    if done.all():
        print('Status: CACHE PASS | train 1889 | validation 555 | test 0',flush=True)
    else: print('Status: CACHE PARTIAL (resume with same command without --limit)',flush=True)

def train(rows,model,cfg,sig,a):
    settings=BASE/'settings.json'; assert json.loads(settings.read_text())==sig
    x=np.load(BASE/'activations.npy',mmap_mode='r'); done=np.load(BASE/'done.npy',mmap_mode='r')
    assert x.shape==SHAPE and x.dtype==np.float32 and done.shape==(2444,) and done.all(),'Finish cache first'
    # Verify the complete FP32 cache is readable and finite before use.
    for start in range(0,len(rows),16): assert np.isfinite(x[start:start+16]).all()
    head=model.accent_classifier
    old=head.classifier; ids=[cfg['accent_to_id'][k] for k in LABELS]
    head.classifier=nn.Linear(cfg['accent_proj_size'],3)
    with torch.no_grad(): head.classifier.weight.copy_(old.weight[ids]); head.classifier.bias.copy_(old.bias[ids])
    head.requires_grad_(True); head.layer_weights.requires_grad_(False)
    del model,old
    n=sum(p.numel() for p in head.parameters() if p.requires_grad)
    assert n==461059,n
    print('Trainable parameters:',n,'| fusion weights frozen: 13 | test embeddings not loaded',flush=True)
    y=np.array([LABELS[r['accent']] for r in rows],dtype=np.int64)
    weights=torch.tensor([1889/(3*int((y[:1889]==k).sum())) for k in range(3)],dtype=torch.float32)
    opt=torch.optim.AdamW([p for p in head.parameters() if p.requires_grad],lr=a.lr,weight_decay=1e-3)
    lossfn=nn.CrossEntropyLoss(weight=weights)
    tsig=dict(cache=sig,seed=42,lr=a.lr,batch_size=a.batch_size)
    OUT.mkdir(parents=True,exist_ok=True); latest=OUT/'latest.pt'; best=(-1.,-1.); stale=0; begin=1; history=[]
    if latest.exists():
        ck=torch.load(latest,map_location='cpu',weights_only=True); assert ck['signature']==tsig,'Training settings mismatch'
        head.load_state_dict(ck['head'],strict=True); opt.load_state_dict(ck['optimizer']); best=tuple(ck['best']); stale=ck['stale']; begin=ck['epoch']+1; history=ck['history']
    def batch(indices):
        z=torch.from_numpy(np.array(x[indices],copy=True)); t=torch.from_numpy(y[indices].copy())
        return z,t
    for epoch in range(begin,a.epochs+1):
        if stale>=5: break
        start=time.perf_counter(); order=list(range(1889)); random.Random(42+epoch).shuffle(order); head.train(); total=0.
        for i in range(0,len(order),a.batch_size):
            indices=order[i:i+a.batch_size]; z,t=batch(indices); opt.zero_grad(set_to_none=True)
            logits=classify(head,z); loss=lossfn(logits,t); assert torch.isfinite(loss)
            loss.backward(); assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters() if p.requires_grad)
            nn.utils.clip_grad_norm_(head.parameters(),1.); opt.step(); total+=float(loss.detach())*len(indices)
            if i==0 or (i+len(indices))%100<a.batch_size or i+len(indices)==len(order): print(f'Epoch {epoch} train {i+len(indices)}/1889 | {time.perf_counter()-start:.1f}s',flush=True)
        cm=np.zeros((3,3),dtype=np.int64); head.eval(); vloss=0.
        with torch.inference_mode():
            for i in range(1889,2444,a.batch_size):
                ids=list(range(i,min(i+a.batch_size,2444))); z,t=batch(ids); logits=classify(head,z); assert torch.isfinite(logits).all()
                vloss+=float(nn.functional.cross_entropy(logits,t,reduction='sum')); np.add.at(cm,(t.numpy(),logits.argmax(-1).numpy()),1)
        recall=np.diag(cm)/cm.sum(1); f1=2*np.diag(cm)/np.maximum(cm.sum(0)+cm.sum(1),1)
        report=dict(epoch=epoch,accuracy=float(np.trace(cm)/555),macro_f1=float(f1.mean()),recall=dict(zip(LABELS,recall.tolist())),confusion_matrix=cm.tolist(),train_loss=total/1889,validation_loss=vloss/555,seconds=time.perf_counter()-start)
        history.append(report); score=(report['accuracy'],report['macro_f1'])
        if score>best:
            best=score; stale=0; save(OUT/'best_head.pt',dict(head=head.state_dict(),signature=tsig,validation=report))
        else: stale+=1
        save(latest,dict(head=head.state_dict(),optimizer=opt.state_dict(),signature=tsig,epoch=epoch,best=list(best),stale=stale,history=history)); write_json(OUT/'history.json',history)
        print(json.dumps(report,indent=2),flush=True)
    print('Best validation accuracy:',best[0],'| test evaluated: NO | Results:',OUT,flush=True)
    print('Status: TRAIN PASS (execution)')

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['cache','train']); ap.add_argument('--threads',type=int,default=4); ap.add_argument('--limit',type=int,default=0); ap.add_argument('--epochs',type=int,default=10); ap.add_argument('--batch-size',type=int,default=8); ap.add_argument('--lr',type=float,default=1e-4)
    a=ap.parse_args(); assert a.threads>0 and a.limit>=0 and a.epochs>0 and a.batch_size>0 and a.lr>0
    torch.set_num_threads(a.threads); torch.manual_seed(42); np.random.seed(42)
    rows,model,cfg,sig=setup()
    if a.stage=='cache': cache(rows,model,sig,a.limit)
    else: train(rows,model,cfg,sig,a)
if __name__=='__main__': main()
