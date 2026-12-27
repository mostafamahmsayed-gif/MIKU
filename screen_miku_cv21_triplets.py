"""Screen frozen MIKU 1800 CV21 triplet candidates against all prior recordings, without inference.
Requires existing prepare_miku_fresh_4020.py, numpy, scipy, soundfile, threadpoolctl.
Run from accent_evaluation. Writes separate results, never changes audio/selection.
"""
import argparse, hashlib, json, time, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np
import soundfile as sf
from scipy import signal
from threadpoolctl import threadpool_limits
import prepare_miku_fresh_4020 as prep

ROOT=prep.ROOT
D=ROOT/'dataset_miku_cv21_triplets_1800_prepared'
OUT=ROOT/'results/miku_cv21_triplets_1800_near_duplicates'
EXPECTED='e7ff1019c9b4cd6f52b8fbe43450d9c9932c18207784e43c887d90d5856ee975'
PRIOR='1543d14de4c1cd2e3200aa9f6b5052e2acaa8486e16659971eac092c3e8a86b6'
SELECTION='145919333c131d2a2144b7a34a6608957477dbee08f2bc81bb29a1dddfd61b22'
BLOCK=64
TOP=5
SHORT=.85
FTH=.95
WTH=.85
VERSION='gain_insensitive_spectral_waveform_v1'


def require(ok,msg):
    if not ok: raise RuntimeError(msg)


def historical(settings):
    for rel, info in settings['historical_manifests'].items():
        require(prep.sha(ROOT/rel)==info['sha256'],'Historical manifest changed: '+rel)
    h={}
    for rel in prep.HIST_AUDIO:
        for r in prep.readcsv(ROOT/rel):
            digest=r['wav_sha256'].strip().lower()
            if digest in h: continue
            p=ROOT/'dataset_independent_test_600'/r['path'] if rel.startswith('dataset_independent_test_600/') else Path(r['audio_path'])
            if not p.is_absolute(): p=ROOT/p
            h[digest]=(r['source_clip'],p,digest)
    require(len(h)==6558,'Historical WAV count mismatch: '+str(len(h)))
    previous=prep.OUT/'candidate_metadata.csv'
    require(settings['prior_manifest_sha256']==PRIOR==prep.sha(previous),'Prior evaluation manifest changed')
    prior_rows=prep.readcsv(previous)
    require(len(prior_rows)==4020,'Prior evaluation count mismatch')
    for r in prior_rows:
        digest=r['wav_sha256'].strip().lower()
        require(digest not in h,'Unexpected prior WAV overlap')
        p=Path(r['audio_path'])
        if not p.is_absolute(): p=ROOT/p
        h[digest]=(r['recording_id'],p,digest)
    require(len(h)==10578,'Combined comparison WAV count mismatch')
    return list(h.values())


def features(item):
    rid,p,expected=item
    require(prep.sha(p)==expected,'WAV changed: '+str(p))
    x,sr=sf.read(p,dtype='float32')
    require(sr==16000 and x.ndim==1 and len(x)>0 and np.isfinite(x).all(),'Invalid audio: '+rid)
    x=signal.resample_poly(x,1,4).astype(np.float32)
    x-=x.mean()
    peak=float(np.max(np.abs(x)))
    require(peak>0,'Silent waveform: '+rid)
    active=np.flatnonzero(np.abs(x)>peak*.02)
    if active.size: x=x[active[0]:active[-1]+1]
    x=x/max(float(np.linalg.norm(x)),1e-12)
    if len(x)<128: x=np.pad(x,(0,128-len(x)))
    _,_,z=signal.stft(x,fs=4000,nperseg=128,noverlap=96)
    power=np.abs(z)**2
    bands=np.stack([power[a:b].sum(axis=0) for a,b in zip(range(1,65,4),range(5,69,4))])
    bands=np.log(np.maximum(bands,1e-12))
    bands-=bands.mean(axis=1,keepdims=True)
    grid=np.linspace(0,bands.shape[1]-1,32)
    v=np.stack([np.interp(grid,np.arange(bands.shape[1]),b) for b in bands]).ravel().astype(np.float32)
    v/=max(float(np.linalg.norm(v)),1e-12)
    return v,x.astype(np.float32,copy=False)


def load(items,label,ex):
    vectors=[]; waves=[]
    for i,(v,x) in enumerate(ex.map(features,items),1):
        vectors.append(v); waves.append(x)
        if i%500==0 or i==len(items): print(f'{label} fingerprints: {i}/{len(items)}',flush=True)
    return np.stack(vectors),waves


def shortlist(scores):
    k=min(TOP,len(scores))
    return set(np.argpartition(scores,-k)[-k:]) | set(np.flatnonzero(scores>=SHORT))


def corr(a,b):
    c=signal.correlate(a,b,mode='full',method='fft')
    # lag 0 is at len(b)-1; examine +/- 0.5 seconds only.
    center=len(b)-1
    return float(np.max(np.abs(c[max(0,center-2000):min(len(c),center+2001)])))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--workers',type=int,default=4,choices=range(1,9)); a=ap.parse_args()
    start=time.monotonic()
    report=prep.js(D/'preparation_report.json'); settings=prep.js(D/'settings.json')
    manifest=D/'candidate_metadata.csv'; digest=prep.sha(manifest)
    require(report['status']=='EXACT_INTEGRITY_PASS' and report['converted']==1800 and not report['model_evaluated'] and not report['issues'] and report['selection_sha256']==SELECTION and report['historical_wavs_verified']==6558 and report['previous_evaluation_wavs_verified']==4020,'Preparation not eligible')
    require(digest==EXPECTED==report['manifest_sha256'],'Candidate manifest hash mismatch')
    rows=prep.readcsv(manifest)
    require(len(rows)==1800 and len({r['recording_id'] for r in rows})==1800 and len({r['pcm_sha256'] for r in rows})==1800,'Candidate count/IDs mismatch')
    require(Counter((r['dataset'],r['accent']) for r in rows)=={('cv21_triplets','american'):900,('cv21_triplets','english'):900},'Candidate class distribution mismatch')
    require(len({r['speaker_id'] for r in rows})==600 and all(n==3 for n in Counter(r['speaker_id'] for r in rows).values()),'Speaker count mismatch')
    require(len(report['quality_warnings'])==27,'Quality warning count mismatch')
    require(settings['selection_sha256']==SELECTION,'Selection settings mismatch')
    hist=historical(settings)
    cand=[(r['recording_id'],ROOT/Path(r['audio_path']),r['wav_sha256']) for r in rows]
    sig=dict(method=VERSION,manifest=digest,prior_manifest=PRIOR,selection=SELECTION,historical_manifests=settings['historical_manifests'],historical_index_sha256=hashlib.sha256(json.dumps([(i,h) for i,p,h in hist]).encode()).hexdigest(),block=BLOCK,top=TOP,shortlist=SHORT,fingerprint=FTH,waveform=WTH)
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'blocks').mkdir(exist_ok=True)
    sp=OUT/'settings.json'
    if sp.exists(): require(prep.js(sp)==sig,'Screening settings changed; preserve existing output')
    else: prep.save(sp,sig)
    print('Frozen candidate manifest and historical manifests: PASS',flush=True)
    with threadpool_limits(limits=a.workers,user_api='blas'), ThreadPoolExecutor(max_workers=a.workers) as ex:
        H,hw=load(hist,'Historical',ex); T,tw=load(cand,'Candidate',ex)
        print('All fingerprints ready; screening all pairs in bounded blocks',flush=True)
        flagged={}; checked=0
        for lo in range(0,len(cand),BLOCK):
            hi=min(lo+BLOCK,len(cand)); bp=OUT/'blocks'/f'{lo:05d}.json'
            if bp.exists():
                b=prep.js(bp); require(b['signature']==sig and b['start']==lo and b['stop']==hi,'Invalid resume block')
            else:
                S=T[lo:hi]@H.T; U=T[lo:hi]@T.T
                jobs=[]
                for local,i in enumerate(range(lo,hi)):
                    U[local,i]=-np.inf
                    for scores,internal in ((S[local],False),(U[local],True)):
                        for j in sorted(shortlist(scores)):
                            if internal and i==j: continue
                            jobs.append((i,int(j),float(scores[j]),internal))
                def compare(job):
                    i,j,s,internal=job
                    c=corr(tw[i],tw[j] if internal else hw[j])
                    if s>=FTH or c>=WTH:
                        # Canonical internal key avoids double-counting a flagged pair.
                        if internal: i,j=sorted((i,j))
                        return dict(candidate_id=cand[i][0],comparison_id=cand[j][0] if internal else hist[j][0],comparison_type='internal' if internal else 'historical',comparison_sha256=cand[j][2] if internal else hist[j][2],fingerprint_cosine=s,waveform_correlation=c,review_required=True)
                    return None
                hits=[v for v in ex.map(compare,jobs) if v is not None]
                b=dict(signature=sig,start=lo,stop=hi,checked=len(jobs),flagged=hits)
                prep.save(bp,b)
            checked+=b['checked']
            for r in b['flagged']:
                key=(r['candidate_id'],r['comparison_type'],r['comparison_sha256'])
                if key not in flagged: flagged[key]=r
                else:
                    flagged[key]['fingerprint_cosine']=max(flagged[key]['fingerprint_cosine'],r['fingerprint_cosine'])
                    flagged[key]['waveform_correlation']=max(flagged[key]['waveform_correlation'],r['waveform_correlation'])
            if hi==len(cand) or (lo//BLOCK)%4==0:
                print(f'Screened {hi}/{len(cand)} | flagged unique pairs {len(flagged)} | elapsed {time.monotonic()-start:.1f}s',flush=True)
    # Always emit a CSV header, including when there are no flagged pairs.
    import csv
    with (OUT/'flagged_pairs.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['candidate_id','comparison_id','comparison_type','comparison_sha256','fingerprint_cosine','waveform_correlation','review_required']); w.writeheader(); w.writerows(flagged.values())
    result=dict(status='REVIEW_REQUIRED' if flagged else 'NEAR_DUPLICATE_SCREEN_PASS',candidate_manifest_sha256=digest,historical_recordings=len(hist),original_historical_recordings=6558,previous_evaluation_recordings=4020,prior_manifest_sha256=PRIOR,candidate_recordings=len(cand),cross_dataset_fingerprint_pairs=len(hist)*len(cand),internal_unique_fingerprint_pairs=len(cand)*(len(cand)-1)//2,waveform_comparisons=checked,waveform_count_includes_possible_reverse_internal_pairs=True,flagged_unique_pairs=len(flagged),method=VERSION,fingerprint_review_threshold=FTH,waveform_review_threshold=WTH,shortlist_top_k=TOP,shortlist_cosine_threshold=SHORT,quality_warning_recordings_retained=len(report['quality_warnings']),recordings_removed=0,model_evaluated=False,slr83_cross_corpus_speaker_overlap_verified=False,pretraining_overlap_verified=False,limitations='Heuristic; can miss partial excerpts, time stretching, substantial transformations, or pairs outside shortlist. Does not establish speaker identity or pretrained-data independence.',elapsed_seconds=round(time.monotonic()-start,1))
    prep.save(OUT/'screening_report.json',result)
    print(json.dumps(result,indent=2)); print('Results:',OUT); print('Status:',result['status'],'| no inference')

if __name__=='__main__': main()
