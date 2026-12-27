import csv, hashlib, json, shutil, subprocess
from pathlib import Path
from collections import Counter, defaultdict
import soundfile as sf
import numpy as np
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'dataset_whisper_2999'
OLD=ROOT/'dataset_4047_701515'/'metadata_4047_701515.csv'
SCOT=ROOT/'dataset_scottish_1000'/'selected_metadata.csv'
IND=ROOT/'dataset_independent_test_600'
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def pcm(p):
    x,sr=sf.read(p,dtype='int16')
    assert sr==16000 and x.ndim==1 and 0<len(x)<=480000 and sf.info(p).subtype=='PCM_16',f'Invalid or >30s WAV: {p}'
    return hashlib.sha256(x.astype('<i2').tobytes()).hexdigest(),len(x)/sr

def main():
    ffmpeg=shutil.which('ffmpeg')
    if not ffmpeg: raise RuntimeError('ffmpeg not found on PATH; no audio converted')
    old=[r for r in read(OLD) if r['accent'] in ('american','british')]
    scot=read(SCOT); independent=read(IND/'verified_metadata.csv')
    assert len(old)==1999 and len(scot)==1000 and len(independent)==600
    assert Counter(r['split'] for r in scot)=={'train':700,'validation':150,'test':150}
    for col in ('source_client_id','source_clip'):
        blocked={r[col] for r in independent}; assert not blocked & {r[col] for r in old+scot},col
    assert len({r['source_clip'] for r in old+scot})==2999
    owners=defaultdict(set)
    for r in old+scot: owners[r['source_client_id']].add((r['accent'],r['split']))
    assert all(k and len(v)==1 for k,v in owners.items()),'Speaker overlap or conflicting label'
    seen={r['pcm_sha256'] for r in independent}; mp3={r['source_mp3_sha256'] for r in independent}; rows=[]
    def add(r,p,source_hash):
        h,d=pcm(p); assert h not in seen,f'Duplicate decoded audio: {p}'; seen.add(h)
        rows.append(dict(audio_path=str(p),accent={'british':'english'}.get(r['accent'],r['accent']),split=r['split'],source_client_id=r['source_client_id'],source_clip=r['source_clip'],sentence_id=r.get('sentence_id',''),transcript=r.get('transcript',''),source_mp3_sha256=source_hash,wav_sha256=sha(p),pcm_sha256=h,duration_seconds=d))
    for r in old:
        p=Path(r['audio_path']); p=p if p.is_absolute() else ROOT/p
        assert sha(p)==r['wav_sha256'],f'Historical WAV changed: {p}'
        h=r['source_mp3_sha256']; assert h and h not in mp3,f'Duplicate MP3: {p}'; mp3.add(h)
        add(r,p,h)
    print('Existing American/English WAVs verified:',len(rows),flush=True)
    wavdir=OUT/'scottish_wav'; wavdir.mkdir(parents=True,exist_ok=True)
    for i,r in enumerate(scot,1):
        src=Path(r['source_mp3_path']); h=sha(src); assert h not in mp3,f'Duplicate MP3: {src}'; mp3.add(h)
        p=wavdir/f'SCOT_{i:04d}.wav'; tmp=p.with_suffix('.tmp.wav')
        subprocess.run([ffmpeg,'-nostdin','-hide_banner','-loglevel','error','-y','-i',str(src),'-map','0:a:0','-vn','-ac','1','-ar','16000','-c:a','pcm_s16le','-map_metadata','-1',str(tmp)],check=True)
        tmp.replace(p); add(r,p,h)
        if i%100==0: print(f'Scottish converted: {i}/1000',flush=True)
    assert Counter(r['accent'] for r in rows)=={'american':999,'english':1000,'scottish':1000}
    with (OUT/'metadata.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    counts={s:{a:sum(r['split']==s and r['accent']==a for r in rows) for a in ('american','english','scottish')} for s in ('train','validation','test')}
    report=dict(status='PASS',recordings=len(rows),counts=counts,speaker_ids=len(owners),exact_pcm_overlap=0,pretraining_overlap_verified=False,internal_test_not_fresh_for_historical_models=True,near_duplicate_screening_completed=False)
    (OUT/'preparation_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2)); print('Metadata:',OUT/'metadata.csv')
if __name__=='__main__': main()
