from pathlib import Path
import hashlib,json
import pandas as pd
import numpy as np
import soundfile as sf
ROOT=Path.cwd(); D=ROOT/'dataset_independent_test_600'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
def read(p): return pd.read_csv(p,dtype=str,keep_default_na=False)
m=json.loads((D/'transfer_manifest.json').read_text())
assert m['status']=='PASS' and m['test_evaluated'] is False
for rel,info in m['files'].items():
 p=D/rel; assert p.is_file() and p.stat().st_size==info['size_bytes'] and sha(p)==info['sha256'],rel
print('Transfer manifest files verified:',len(m['files']))
t=read(D/'verified_metadata.csv'); old=read(ROOT/'dataset_2999/metadata_2999.csv'); new=read(ROOT/'dataset_4047/metadata_4047.csv')
assert (len(t),len(old),len(new))==(600,2999,4047)
assert t.accent.value_counts().to_dict()==dict(american=200,australian=200,british=200)
assert t.source_client_id.nunique()==300 and t.groupby('source_client_id').size().eq(2).all()
assert t.groupby('source_client_id').accent.nunique().eq(1).all()
assert t.groupby('accent').source_client_id.nunique().eq(100).all()
for col in ['source_client_id','source_clip','source_mp3_sha256','wav_sha256']:
 assert t[col].str.strip().ne('').all()
 assert not set(t[col]) & (set(old[col])|set(new[col])),col
 print(col,'historical overlap: 0')
assert t.recording_id.is_unique and t.source_clip.is_unique and t.source_mp3_sha256.is_unique and t.wav_sha256.is_unique
assert set(p.name for p in (D/'wav').glob('*.wav'))==set(Path(p).name for p in t.path)
# Compare decoded PCM with historical WAVs, independent of container headers.
def pcm(p):
 x,r=sf.read(p,dtype='int16'); assert r==16000 and x.ndim==1 and len(x)>0,p
 assert sf.info(p).subtype=='PCM_16',p
 return hashlib.sha256(x.astype('<i2').tobytes()).hexdigest()
lookup={}
for row in t.to_dict('records'):
 p=D/row['path']; assert sha(p)==row['wav_sha256']; h=pcm(p); assert h==row['pcm_sha256'] and h not in lookup
 lookup[h]=row['recording_id']
print('600 WAV formats and PCM hashes: PASS')
seen=set(); matches=[]
for row in pd.concat([old,new],ignore_index=True).to_dict('records'):
 h=row['wav_sha256'];
 if h in seen: continue
 p=Path(row['audio_path']); p=p if p.is_absolute() else ROOT/p
 assert p.is_file(),f'Missing historical WAV: {p}'
 assert sha(p)==h,f'Historical WAV changed: {p}'
 ph=pcm(p); seen.add(h)
 if ph in lookup: matches.append({'test':lookup[ph],'historical':str(p)})
 if len(seen)%500==0: print('Historical WAVs checked:',len(seen))
assert not matches,matches
print('Historical WAV files verified:',len(seen)); print('Historical exact decoded PCM overlap: 0')
print(pd.crosstab(t.accent,t.quality_status))
print(pd.crosstab(t.accent,t.seen_sentence_in_previous_datasets))
report=dict(status='PASS',recordings=600,unique_speaker_ids=300,verified_transfer_files=len(m['files']),historical_unique_wavs_verified=len(seen),historical_exact_pcm_overlap=0,near_duplicate_screening_completed=False,test_evaluated=False,verified_metadata_sha256=sha(D/'verified_metadata.csv'))
out=ROOT/'results'/'independent_local_verification.json'; out.parent.mkdir(exist_ok=True); out.write_text(json.dumps(report,indent=2))
print('Report:',out); print('Near-duplicate screening: PENDING'); print('Test evaluated: NO'); print('Status: PASS')
