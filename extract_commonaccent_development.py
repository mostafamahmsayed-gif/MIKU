"""Extract CommonAccent embeddings for the existing 1889 train + 555 validation rows only.
No seen-test or new evaluation audio is accessed. Resume with identical command.
Run from the original SpeechBrain venv, not the Whisper venv.
"""
import argparse
import csv
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
META = ROOT / 'dataset_whisper_2999/metadata.csv'
ENC = ROOT / 'models/commonaccent_ecapa/embedding_model.ckpt'
OUT = ROOT / 'features_commonaccent_development_2999'
EXPECTED_ENCODER = '7ffa5ac9c0ec21fd6677fa8a39b3b045f182236f5c312a8edca385dfa79e7e3c'
EXPECTED_META = '1c7dd1f009cb23168bd61ccb7e30c38f8757a66e31d91bbedff6aae06ee23933'
LABELS = {'american': 0, 'english': 1, 'scottish': 2}
COUNTS = { 'train': {'american':595,'english':594,'scottish':700},
           'validation': {'american':202,'english':203,'scottish':150} }

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def write_json(p, obj):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(tmp, p)

def save_array(p, arr):
    tmp = p.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.save(f, arr, allow_pickle=False)
    os.replace(tmp, p)

def load_rows():
    if sha(META) != EXPECTED_META:
        raise RuntimeError('Development metadata hash differs from frozen project metadata. Stop and review.')
    with META.open(encoding='utf-8-sig', newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['split'] in COUNTS]
    # Match the cached-head train-then-validation order, NOT the original Whisper embedding order.
    rows = [r for s in COUNTS for r in rows if r['split']==s]
    for split, counts in COUNTS.items():
        assert Counter(r['accent'] for r in rows if r['split']==split)==counts
    for field in ('source_client_id','source_clip','pcm_sha256'):
        tr={r[field] for r in rows if r['split']=='train'}
        va={r[field] for r in rows if r['split']=='validation'}
        assert '' not in tr|va and not tr&va, f'Split overlap or missing {field}'
    assert len(rows)==2444 and len({r['source_clip'] for r in rows})==2444
    assert len({r['wav_sha256'] for r in rows})==2444
    return rows

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--limit', type=int, default=0, help='Maximum NEW embeddings; zero means all')
    a=ap.parse_args()
    assert a.threads>0 and a.limit>=0
    os.environ['HF_HUB_OFFLINE']='1'
    import torch, torchaudio, soundfile as sf
    if not hasattr(torchaudio,'list_audio_backends'):
        torchaudio.list_audio_backends=lambda: ['soundfile']
    import speechbrain
    from speechbrain.lobes.features import Fbank
    from speechbrain.processing.features import InputNormalization
    from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
    torch.set_num_threads(a.threads)
    rows=load_rows()
    assert sha(ENC)==EXPECTED_ENCODER, 'Unexpected CommonAccent encoder checkpoint'
    sig={'metadata_sha256':EXPECTED_META,'encoder_sha256':EXPECTED_ENCODER,
         'torch':str(torch.__version__),'torchaudio':str(torchaudio.__version__),
         'speechbrain':str(speechbrain.__version__),'class_order':list(LABELS),
         'rows':2444,'order':'train then validation in metadata relative order',
         'feature':'raw CommonAccent 192 FP32; Fbank80 + sentence mean normalization; LeakyReLU; no embedding normalization'}
    OUT.mkdir(parents=True,exist_ok=True)
    cache=OUT/'rows'; settings=OUT/'settings.json'
    if settings.exists():
        assert json.loads(settings.read_text(encoding='utf-8'))==sig,'Cache settings differ; preserve old cache and review'
    else:
        assert not cache.exists(), 'Untracked cache directory'
        write_json(settings,sig)
    cache.mkdir(exist_ok=True)
    # Reuse the same architecture and feature pipeline as test_commonaccent.py.
    model=ECAPA_TDNN(input_size=80, activation=torch.nn.LeakyReLU,
        channels=[1024,1024,1024,1024,3072],kernel_sizes=[5,3,3,3,1],
        dilations=[1,2,3,4,1],attention_channels=128,lin_neurons=192).eval()
    model.load_state_dict(torch.load(ENC,map_location='cpu',weights_only=True),strict=True)
    model.requires_grad_(False)
    fb=Fbank(n_mels=80).eval(); norm=InputNormalization(norm_type='sentence',std_norm=False).eval()
    def valid(p):
        if not p.exists(): return False
        z=np.load(p,allow_pickle=False)
        assert z.shape==(192,) and z.dtype==np.float32 and np.isfinite(z).all(),f'Invalid cached embedding: {p}'
        return True
    paths=[cache/f'{i:05d}.npy' for i in range(len(rows))]
    complete=[valid(p) for p in paths]
    done=sum(complete); new=0; start=time.perf_counter()
    print(f'Strict CommonAccent checkpoint: PASS | Development split: PASS | cached {done}/2444 | test audio not loaded',flush=True)
    with torch.inference_mode():
        for i,(r,dest) in enumerate(zip(rows,paths)):
            if complete[i]: continue
            if a.limit and new>=a.limit: break
            p=Path(r['audio_path']); p=p if p.is_absolute() else ROOT/p
            assert sha(p)==r['wav_sha256'],f'WAV hash mismatch: {p}'
            x,sr=sf.read(p,dtype='float32')
            assert sr==16000 and x.ndim==1 and 0<len(x)<=480000 and np.isfinite(x).all()
            assert sf.info(p).subtype=='PCM_16'
            lens=torch.ones(1)
            e=model(norm(fb(torch.from_numpy(x)[None,:]),lens),lens).reshape(192).cpu().numpy()
            assert e.dtype==np.float32 and np.isfinite(e).all()
            save_array(dest,e)
            done+=1; new+=1
            if new==1 or new%25==0 or done==len(rows):
                print(f'Saved {done}/2444 | new {new} | {time.perf_counter()-start:.1f}s',flush=True)
    if done!=len(rows):
        print('Status: PARTIAL (resume with same command without --limit)'); return
    x=np.stack([np.load(p,allow_pickle=False) for p in paths])
    assert x.shape==(2444,192) and np.isfinite(x).all()
    save_array(OUT/'embeddings.npy',x)
    save_array(OUT/'labels.npy',np.array([LABELS[r['accent']] for r in rows],dtype=np.int64))
    save_array(OUT/'splits.npy',np.array([r['split'] for r in rows]))
    save_array(OUT/'speaker_ids.npy',np.array([r['source_client_id'] for r in rows]))
    manifest=OUT/'embedding_manifest.csv'; tmp=manifest.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['embedding_index']+list(rows[0])); w.writeheader()
        for i,r in enumerate(rows): w.writerow(dict(embedding_index=i,**r))
    os.replace(tmp,manifest)
    report={'status':'DEVELOPMENT_EMBEDDINGS_PASS','train':1889,'validation':555,'test':0,
            'shape':list(x.shape),'encoder_sha256':EXPECTED_ENCODER,
            'embedding_sha256':sha(OUT/'embeddings.npy'),'manifest_sha256':sha(manifest),
            'pretraining_overlap_verified':False,'new_rows':new,'seconds_this_run':time.perf_counter()-start}
    write_json(OUT/'report.json',report)
    print(json.dumps(report,indent=2)); print('Results:',OUT)
if __name__=='__main__': main()
