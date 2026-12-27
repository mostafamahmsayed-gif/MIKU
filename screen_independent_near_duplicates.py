from pathlib import Path
import hashlib, json, time
import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal

ROOT=Path.cwd(); D=ROOT/'dataset_independent_test_600'; OUT=ROOT/'results'/'independent_near_duplicate_screening'
OUT.mkdir(parents=True,exist_ok=True)
start=time.time()
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return pd.read_csv(p,dtype=str,keep_default_na=False)
report=json.loads((ROOT/'results/independent_local_verification.json').read_text())
assert report['status']=='PASS' and report['test_evaluated'] is False
assert sha(D/'verified_metadata.csv')==report['verified_metadata_sha256']
t=read(D/'verified_metadata.csv')
h=pd.concat([read(ROOT/'dataset_2999/metadata_2999.csv'),read(ROOT/'dataset_4047/metadata_4047.csv')],ignore_index=True).drop_duplicates('wav_sha256')
assert len(t)==600 and len(h)==4958
assert not set(t.source_client_id)&set(h.source_client_id)
assert not set(t.wav_sha256)&set(h.wav_sha256)
# Gain-insensitive time-frequency fingerprint. Keep a second waveform representation
# for confirmation of shortlisted pairs (not a proof of universal duplicate absence).
def features(p,expected):
    assert sha(p)==expected, f'File changed: {p}'
    x,sr=sf.read(p,dtype='float32'); assert sr==16000 and x.ndim==1 and len(x)>0
    x=signal.resample_poly(x,1,4).astype(np.float32)
    x=x-x.mean()
    assert np.isfinite(x).all()
    peak=np.max(np.abs(x)); assert peak>0,f'Silent recording: {p}'
    # Remove only very quiet boundary samples for fingerprinting, never modify WAVs.
    active=np.flatnonzero(np.abs(x)>peak*.02)
    if len(active): x=x[active[0]:active[-1]+1]
    x=x/max(np.linalg.norm(x),1e-12)
    if len(x)<128: x=np.pad(x,(0,128-len(x)))
    _,_,z=signal.stft(x,fs=4000,nperseg=128,noverlap=96)
    power=np.abs(z)**2
    bands=np.stack([power[a:b].sum(axis=0) for a,b in zip(range(1,65,4),range(5,69,4))])
    bands=np.log(np.maximum(bands,1e-12))
    bands-=bands.mean(axis=1,keepdims=True)
    grid=np.linspace(0,bands.shape[1]-1,32)
    v=np.stack([np.interp(grid,np.arange(bands.shape[1]),b) for b in bands]).ravel().astype(np.float32)
    v/=max(np.linalg.norm(v),1e-12)
    return v,x

def load(df,is_test):
    vectors=[]; waves=[]; ids=[]
    for i,row in enumerate(df.to_dict('records'),1):
        p=D/row['path'] if is_test else Path(row['audio_path'])
        if not p.is_absolute(): p=ROOT/p
        v,x=features(p,row['wav_sha256']); vectors.append(v); waves.append(x)
        ids.append(row['recording_id'] if is_test else row['source_clip'])
        if i%500==0 or i==len(df): print(('Independent' if is_test else 'Historical'),i,'/',len(df),flush=True)
    return np.stack(vectors),waves,ids
print('MIKU - NEAR-DUPLICATE SCREENING',flush=True)
H,hw,hi=load(h,False); T,tw,ti=load(t,True)
print('Fingerprints ready; comparing all cross-dataset and internal pairs',flush=True)
# All fingerprint similarities, followed by waveform confirmation for top 5
# and any additional pair with fingerprint cosine >= .85.
S=T@H.T; U=T@T.T; np.fill_diagonal(U,-np.inf)
rows=[]; checked=0; internal_seen=set()
def compare(i,j,score,internal):
    global checked
    a=tw[i]; b=tw[j] if internal else hw[j]
    # Full-waveform normalized cross-correlation, allowing +/- 0.5 sec offset.
    # Normalization uses full signal energy; partial excerpts/time stretch may be missed.
    corr=signal.correlate(a,b,mode='full',method='fft')
    lags=signal.correlation_lags(len(a),len(b),mode='full'); mask=np.abs(lags)<=2000
    c=float(np.max(np.abs(corr[mask])))
    checked+=1
    if c>=.85 or score>=.95:
        rows.append(dict(test_recording=ti[i],comparison_recording=ti[j] if internal else hi[j],comparison_type='internal' if internal else 'historical',fingerprint_cosine=float(score),waveform_correlation=c,review_required=True))
for i in range(len(t)):
    for scores,internal in [(S[i],False),(U[i],True)]:
        candidates=set(np.argpartition(scores,-5)[-5:])|set(np.flatnonzero(scores>=.85))
        for j in sorted(candidates):
            if internal:
                pair=tuple(sorted((i,int(j))))
                if i==j or pair in internal_seen: continue
                internal_seen.add(pair)
            compare(i,int(j),scores[j],internal)
    if (i+1)%100==0: print('Screened',i+1,'/600',flush=True)
cols=['test_recording','comparison_recording','comparison_type','fingerprint_cosine','waveform_correlation','review_required']
pd.DataFrame(rows,columns=cols).to_csv(OUT/'flagged_pairs.csv',index=False)
result=dict(status='REVIEW_REQUIRED' if rows else 'PASS',historical_recordings=4958,independent_recordings=600,cross_dataset_fingerprint_pairs=600*4958,internal_fingerprint_pairs=600*599//2,waveform_pairs_checked=checked,flagged_pairs=len(rows),method='gain-insensitive spectral fingerprints and shortlisted waveform cross-correlation',fingerprint_review_threshold=.95,waveform_review_threshold=.85,shortlist_top_k=5,shortlist_cosine_threshold=.85,limitations='Heuristic; may miss excerpts, time stretch, substantial changes, or pairs outside shortlist. No universal near-duplicate guarantee.',test_evaluated=False,recordings_removed=0,processing_seconds=round(time.time()-start,2))
(OUT/'screening_report.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2)); print('Results:',OUT)
