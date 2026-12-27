import argparse, csv, hashlib, json, math, random, time
from collections import Counter
from pathlib import Path
import numpy as np
from test_whisper_accent_local import (ROOT, DIR, CKPT, EXPECTED, EncoderOnly,
    WhisperConfig, WhisperFeatureExtractor, load_file, torch, sf)
from torch import nn
from transformers.models.whisper.modeling_whisper import WhisperEncoder

LABELS = {'american': 0, 'english': 1, 'scottish': 2}

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def save(obj, path):
    tmp = path.with_suffix('.tmp'); torch.save(obj, tmp); tmp.replace(path)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--batch-size', type=int, default=8, help='Gradient accumulation count, not simultaneous audio batch')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--pilot', action='store_true')
    a=ap.parse_args(); assert a.epochs>0 and a.batch_size>0 and a.threads>0 and a.lr>0
    torch.set_num_threads(a.threads)
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if a.device=='cuda': torch.cuda.manual_seed_all(a.seed)
    meta=ROOT/'dataset_whisper_2999/metadata.csv'
    with meta.open(encoding='utf-8-sig',newline='') as f: rows=[r for r in csv.DictReader(f) if r['split'] in ('train','validation')]
    train=[r for r in rows if r['split']=='train']; val=[r for r in rows if r['split']=='validation']
    assert len(train)==1889 and len(val)==555
    assert Counter(r['accent'] for r in train)=={'american':595,'english':594,'scottish':700}
    assert Counter(r['accent'] for r in val)=={'american':202,'english':203,'scottish':150}
    assert not {r['source_client_id'] for r in train}&{r['source_client_id'] for r in val}
    assert not {r['pcm_sha256'] for r in train}&{r['pcm_sha256'] for r in val}
    assert sha(CKPT)==EXPECTED
    cfg=json.loads((DIR/'config.json').read_text()); cfg.pop('model_type',None)
    c=WhisperConfig(**cfg)
    for k in ('accent_proj_size','accent_attention_heads','num_accents'): setattr(c,k,cfg[k])
    m=EncoderOnly(c); raw=load_file(str(CKPT),device='cpu')
    assert len(raw)==197
    m.load_state_dict({k.removeprefix('model.encoder.'):v for k,v in raw.items()},strict=True); del raw
    head=m.accent_classifier
    old=head.classifier; ids=[cfg['accent_to_id'][k] for k in LABELS]
    head.classifier=nn.Linear(c.accent_proj_size,3)
    with torch.no_grad():
        head.classifier.weight.copy_(old.weight[ids]); head.classifier.bias.copy_(old.bias[ids])
    for p in m.parameters(): p.requires_grad_(False)
    for p in head.parameters(): p.requires_grad_(True)
    m.to(a.device).eval()
    fe=WhisperFeatureExtractor(**json.loads((DIR/'processor_config.json').read_text())['feature_extractor'])
    opt=torch.optim.AdamW(head.parameters(),lr=a.lr,weight_decay=1e-3)
    counts=Counter(r['accent'] for r in train)
    weights=torch.tensor([len(train)/(3*counts[k]) for k in LABELS],device=a.device)
    lossfn=nn.CrossEntropyLoss(weight=weights,reduction='sum')
    print('Trainable parameters:',sum(p.numel() for p in head.parameters()),flush=True)
    print('Frozen parameters:',sum(p.numel() for p in m.parameters() if not p.requires_grad),flush=True)
    print('Strict source load: PASS | development split: PASS | test audio not loaded',flush=True)
    def forward(r):
        p=Path(r['audio_path']); p=p if p.is_absolute() else ROOT/p
        assert sha(p)==r['wav_sha256'],p
        x,sr=sf.read(p,dtype='float32'); assert sr==16000 and x.ndim==1 and 0<len(x)<=480000
        features=fe(x,sampling_rate=sr,return_tensors='pt').input_features.to(a.device)
        with torch.no_grad():
            states=WhisperEncoder.forward(m,features,output_hidden_states=True,return_dict=True).hidden_states
        assert len(states)==13
        logits=head(states)
        assert logits.shape==(1,3) and torch.isfinite(logits).all()
        return logits,torch.tensor([LABELS[r['accent']]],device=a.device)
    def run_train(items):
        head.train(); total=0.; start=time.perf_counter()
        for i in range(0,len(items),a.batch_size):
            group=items[i:i+a.batch_size]; opt.zero_grad(set_to_none=True)
            denom=sum(float(weights[LABELS[r['accent']]]) for r in group)
            for r in group:
                logits,y=forward(r); loss=lossfn(logits,y); (loss/denom).backward(); total+=float(loss.detach())
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.0); opt.step()
            n=i+len(group)
            if i==0 or n%100<a.batch_size or n==len(items): print(f'Train {n}/{len(items)} | {time.perf_counter()-start:.1f}s',flush=True)
        return total/sum(float(weights[LABELS[r['accent']]]) for r in items)
    def evaluate(items):
        head.eval(); cm=np.zeros((3,3),dtype=int); total=0.; start=time.perf_counter()
        with torch.no_grad():
            for i,r in enumerate(items,1):
                z,y=forward(r); total+=float(nn.functional.cross_entropy(z,y)); cm[int(y.item()),int(z.argmax(-1).item())]+=1
                if i%100==0 or i==len(items): print(f'Validation {i}/{len(items)} | {time.perf_counter()-start:.1f}s',flush=True)
        recalls=np.diag(cm)/np.maximum(cm.sum(1),1); f1=2*np.diag(cm)/np.maximum(cm.sum(0)+cm.sum(1),1)
        return dict(accuracy=float(np.trace(cm)/cm.sum()),macro_f1=float(f1.mean()),recall=dict(zip(LABELS,recalls.tolist())),loss=total/len(items),confusion_matrix=cm.tolist())
    if a.pilot:
        tr=[r for k in LABELS for r in [x for x in train if x['accent']==k][:4]]
        va=[r for k in LABELS for r in [x for x in val if x['accent']==k][:2]]
        start=time.perf_counter(); run_train(tr); t=time.perf_counter()-start
        start=time.perf_counter(); evaluate(va); v=time.perf_counter()-start
        print(f'Pilot train: {t/len(tr):.2f} s/clip | validation: {v/len(va):.2f} s/clip')
        print(f'Estimated full epoch: {(t/len(tr)*len(train)+v/len(va)*len(val))/3600:.2f} hours')
        print('Status: PILOT PASS (no weights saved; not accuracy evaluation)'); return
    out=ROOT/'models'/'whisper_head_finetuned'/f'seed_{a.seed}'; out.mkdir(parents=True,exist_ok=True)
    signature=dict(checkpoint=EXPECTED,metadata=sha(meta),config=sha(DIR/'config.json'),processor=sha(DIR/'processor_config.json'),seed=a.seed,lr=a.lr,batch_size=a.batch_size,device=a.device,torch=torch.__version__,class_order=list(LABELS))
    latest=out/'latest.pt'; best=-1.; best_f1=-1.; stale=0; start_epoch=1; history=[]
    if latest.exists():
        ck=torch.load(latest,map_location=a.device,weights_only=True); assert ck['signature']==signature,'Resume settings mismatch'
        head.load_state_dict(ck['head'],strict=True); opt.load_state_dict(ck['optimizer']); start_epoch=ck['epoch']+1; best=ck['best']; best_f1=ck['best_f1']; stale=ck['stale']; history=ck['history']; print('Resuming epoch',start_epoch)
    for epoch in range(start_epoch,a.epochs+1):
        if stale>=5: break
        order=train.copy(); random.Random(a.seed+epoch).shuffle(order)
        print(f'Epoch {epoch}/{a.epochs}',flush=True); trloss=run_train(order); report=evaluate(val); report.update(epoch=epoch,train_loss=trloss); history.append(report)
        improved=(report['accuracy'],report['macro_f1'])>(best,best_f1)
        if improved:
            best=report['accuracy']; best_f1=report['macro_f1']; stale=0
            save(dict(head=head.state_dict(),signature=signature,validation=report),out/'best_head.pt')
        else: stale+=1
        save(dict(head=head.state_dict(),optimizer=opt.state_dict(),signature=signature,epoch=epoch,best=best,best_f1=best_f1,stale=stale,history=history),latest)
        (out/'history.json').write_text(json.dumps(history,indent=2)); print(json.dumps(report,indent=2),flush=True)
    print('Best validation accuracy:',best,'| results:',out,'| test evaluated: NO'); print('Status: PASS')

if __name__=='__main__': main()
