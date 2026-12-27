import argparse,csv,json,hashlib,time,os
from pathlib import Path
from collections import Counter
import numpy as np
from test_whisper_accent_local import ROOT,DIR,CKPT,EXPECTED,EncoderOnly,WhisperConfig,WhisperFeatureExtractor,load_file,torch,sf

def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--device',choices=['cpu','cuda'],default='cpu'); ap.add_argument('--threads',type=int,default=2); ap.add_argument('--limit',type=int,default=0); a=ap.parse_args()
    torch.set_num_threads(a.threads)
    if a.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    meta=ROOT/'dataset_whisper_2999/metadata.csv'; out=ROOT/'features_whisper_2999'; out.mkdir(exist_ok=True)
    with meta.open(encoding='utf-8-sig',newline='') as f: all_rows=list(csv.DictReader(f))
    # Preserve the original cache indices exactly; append test rows only.
    rows=[r for r in all_rows if r['split'] in ('train','validation')]+[r for r in all_rows if r['split']=='test']
    assert len(all_rows)==len(rows)==2999 and Counter(r['split'] for r in rows)=={'train':1889,'validation':555,'test':555}
    assert sha(CKPT)==EXPECTED
    signature={'metadata_sha256':sha(meta),'checkpoint_sha256':EXPECTED,'config_sha256':sha(DIR/'config.json'),'processor_sha256':sha(DIR/'processor_config.json'),'torch':torch.__version__,'device':a.device,'features':'official MHAP output, FP32, 30-second padding','count':len(rows)}
    settings=out/'settings.json'; cache=out/'rows'; cache.mkdir(exist_ok=True)
    if settings.exists():
        previous=json.loads(settings.read_text())
        if previous==dict(signature,count=2444):
            assert all(p.stem.isdigit() and 0<=int(p.stem)<2444 for p in cache.glob('*.npy')), 'Unexpected legacy cache indices'
            tmp=settings.with_suffix('.tmp'); tmp.write_text(json.dumps(signature,indent=2)); os.replace(tmp,settings)
            print('Legacy cache migrated; existing train/validation embeddings preserved.',flush=True)
        else:
            assert previous==signature,'Cache configuration mismatch; use separate output folder or preserve and rename current cache.'
    else:
        assert not list(cache.glob('*.npy')),'Unexpected cache without settings'
        settings.write_text(json.dumps(signature,indent=2))
    cfg=json.loads((DIR/'config.json').read_text()); cfg.pop('model_type',None); c=WhisperConfig(**cfg)
    for k in ('accent_proj_size','accent_attention_heads','num_accents'): setattr(c,k,cfg[k])
    m=EncoderOnly(c); raw=load_file(str(CKPT),device='cpu'); assert len(raw)==197
    m.load_state_dict({k.removeprefix('model.encoder.'):v for k,v in raw.items()},strict=True); del raw
    m=m.to(a.device).eval(); fe=WhisperFeatureExtractor(**json.loads((DIR/'processor_config.json').read_text())['feature_extractor'])
    captured=[]
    hook=m.accent_classifier.mhap.register_forward_hook(lambda mod,inp,result: captured.append(result.detach().cpu().numpy().copy()))
    start=time.perf_counter(); fresh=0
    for i,r in enumerate(rows):
        p=cache/f'{i:05d}.npy'
        if p.exists():
            v=np.load(p,allow_pickle=False); assert v.shape==(256,) and np.isfinite(v).all(); continue
        audio_path=Path(r['audio_path']); audio_path=audio_path if audio_path.is_absolute() else ROOT/audio_path
        assert sha(audio_path)==r['wav_sha256'],audio_path
        x,sr=sf.read(audio_path,dtype='float32'); assert sr==16000 and x.ndim==1 and 0<len(x)<=480000
        captured.clear()
        with torch.inference_mode(): logits=m(fe(x,sampling_rate=sr,return_tensors='pt').input_features.to(a.device))
        assert logits.shape==(1,23) and torch.isfinite(logits).all() and len(captured)==1
        v=captured[0].reshape(-1).astype(np.float32); assert v.shape==(256,) and np.isfinite(v).all()
        tmp=p.with_suffix('.tmp');
        with tmp.open('wb') as f: np.save(f,v,allow_pickle=False)
        os.replace(tmp,p); fresh+=1
        if fresh==1 or fresh%25==0: print(f'Extracted row {i+1}/{len(rows)} | new {fresh} | {time.perf_counter()-start:.1f}s',flush=True)
        if a.limit and fresh>=a.limit: print('Pilot complete; rerun without --limit to resume.'); hook.remove(); return
    hook.remove(); X=np.stack([np.load(cache/f'{i:05d}.npy',allow_pickle=False) for i in range(len(rows))]); assert X.shape==(2999,256)
    np.save(out/'embeddings.npy',X); mapping={'american':0,'english':1,'scottish':2}; np.save(out/'labels.npy',np.array([mapping[r['accent']] for r in rows],dtype=np.int64)); np.save(out/'splits.npy',np.array([r['split'] for r in rows])); np.save(out/'speaker_ids.npy',np.array([r['source_client_id'] for r in rows]))
    with (out/'embedding_manifest.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['embedding_index']+list(rows[0])); w.writeheader(); w.writerows(dict(embedding_index=i,**r) for i,r in enumerate(rows))
    # Separate arrays for training/validation and sealed test usage.
    np.save(out/'development_embeddings.npy',X[:2444]); np.save(out/'test_embeddings.npy',X[2444:]);
    (out/'label_mapping.json').write_text(json.dumps(mapping,indent=2)); print('Embeddings:',X.shape,'| train: 1889 | validation: 555 | test: 555'); print('Results:',out); print('Status: PASS')
if __name__=='__main__': main()
