"""Prepare frozen CV21/SLR83 evaluation candidates; no model inference or tuning.
Requires existing FFmpeg, numpy, soundfile and audit_cv21_fresh_speakers_v2.py.
Run from accent_evaluation. Preserves source files, resumes verified conversions.
"""
import argparse, csv, hashlib, json, os, re, shutil, subprocess, time, zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf
import audit_cv21_fresh_speakers_v2 as audit
ROOT=Path(__file__).resolve().parent
CV=ROOT/'dataset_cv21_fresh_3000'; SLR=ROOT/'dataset_slr83_candidate/selected_1020_v1'
OUT=ROOT/'dataset_miku_fresh_4020_prepared'
CV_SHA='9a7b64ac6214630f5e8e0358f866e218c07a1ce156bcd94e78c9ba8435c5c3e2'
HIST_AUDIO=['dataset_2999/metadata_2999.csv','dataset_4047/metadata_4047.csv','dataset_independent_test_600/verified_metadata.csv','dataset_whisper_2999/metadata.csv']
EXPECTED={('cv21','american'):1500,('cv21','english'):1500,('slr83','english'):510,('slr83','scottish'):510}

def require(condition,message):
    if not condition: raise RuntimeError(message)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def js(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8'); os.replace(tmp,p)
def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def writecsv(p,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r)); tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    os.replace(tmp,p)
def pcm(p):
    info=sf.info(p); require(info.samplerate==16000 and info.channels==1 and info.subtype=='PCM_16' and info.frames>0,f'Invalid PCM16 WAV: {p}')
    x,sr=sf.read(p,dtype='int16'); require(x.ndim==1 and len(x)==info.frames,f'Invalid samples: {p}')
    return hashlib.sha256(x.astype('<i2',copy=False).tobytes()).hexdigest(),x

def load_selection():
    require(sha(CV/'selection.json')==CV_SHA,'Frozen CV21 selection hash mismatch')
    c=js(CV/'selection.json'); s=js(SLR/'selection.json')
    require(c['repository']==audit.REPO and c['revision']==audit.REV,'CV21 provenance mismatch')
    require(s['index_sha256']==sha(SLR.parent/'line_index_all.csv'),'SLR83 index changed')
    require(len(c['rows'])==3000 and len(s['rows'])==1020,'Wrong selection size')
    require(len({r['source_client_id'] for r in c['rows']})==3000,'CV21 speaker count wrong')
    require(len({r['speaker_id'] for r in s['rows']})==74,'SLR83 speaker count wrong')
    require(Counter(r['group'] for r in s['rows'])=={'scf':180,'scm':330,'sof':180,'som':330},'SLR83 group counts wrong')
    require(Counter(r['speaker_id'] for r in s['rows'] if r['accent']=='scottish').values() and all(v==30 for v in Counter(r['speaker_id'] for r in s['rows'] if r['accent']=='scottish').values()),'Scottish per-speaker counts wrong')
    ids,clips,history=audit.historical(); require(c['history']==history,'Historical manifests differ from frozen selection')
    require(not ids & {audit.norm(r['source_client_id']) for r in c['rows']},'CV21 historical speaker overlap')
    require(not clips & {audit.basename(r['source_clip']) for r in c['rows']},'CV21 historical clip overlap')
    archives={g:js(SLR/f'archive_{g}.json') for g in ('scf','scm','sof','som')}
    entries={e['recording_id']:(g,e) for g,a in archives.items() for e in a['entries']}
    require(len(entries)==1020,'SLR archive manifest count wrong')
    rows=[]
    for r in c['rows']:
        rid=r['recording_id']; require(re.fullmatch(r'(AMERICAN|ENGLISH)_\d{4}',rid),'Invalid CV recording ID')
        p=CV/'mp3'/f'{rid}.mp3'; receipt=js(CV/'receipts'/f'{rid}.json')
        require(receipt['selection_sha256']==CV_SHA and receipt['source_clip']==r['source_clip'],'CV receipt provenance mismatch: '+rid)
        require(audit.basename(receipt['archive_member'])==r['source_clip'] and receipt['source_archive'].startswith('audio/en/validated/'),'CV archive member mismatch: '+rid)
        require(p.stat().st_size==receipt['bytes'] and sha(p)==receipt['source_mp3_sha256'],'CV audio integrity failure: '+rid)
        rows.append(dict(dataset='cv21',recording_id=rid,accent=r['accent'],speaker_id=r['source_client_id'],source_clip=r['source_clip'],sentence_id=r['sentence_id'],transcript=r['transcript'],gender=r['gender'],source_sha256=receipt['source_mp3_sha256'],source_mp3_sha256=receipt['source_mp3_sha256'],source_archive=receipt['source_archive'],source_path=str(p)))
    for r in s['rows']:
        rid=r['recording_id']; require(re.fullmatch(r'[a-z]{3}_\d+_\d+',rid),'Invalid SLR ID')
        p=SLR/'source_wav'/f'{rid}.wav'; receipt=js(SLR/'receipts'/f'{rid}.json'); g,e=entries[rid]
        require(g==r['group'] and all(receipt[k]==v for k,v in r.items()),'SLR receipt selection mismatch: '+rid)
        require(receipt['member']==e['member'] and receipt['crc32']==e['crc32'] and receipt['archive_etag']==archives[g]['etag'],'SLR receipt archive mismatch: '+rid)
        data=p.read_bytes(); require(len(data)==e['source_bytes']==receipt['source_bytes'] and hashlib.sha256(data).hexdigest()==receipt['source_sha256'] and f'{zlib.crc32(data):08x}'==e['crc32'],'SLR audio integrity failure: '+rid)
        rows.append(dict(dataset='slr83',recording_id=rid,accent=r['accent'],speaker_id=r['speaker_id'],source_clip=rid+'.wav',sentence_id=r['sentence_id'],transcript=r['transcript'],gender=r['gender'],source_sha256=receipt['source_sha256'],source_mp3_sha256='',source_archive=r['source_archive'],source_path=str(p)))
    require(Counter((r['dataset'],r['accent']) for r in rows)==EXPECTED,'Selection distribution mismatch')
    require(len({r['recording_id'] for r in rows})==4020,'Duplicate IDs')
    require(len({r['source_sha256'] for r in rows})==4020,'Duplicate source bytes; review required')
    for d,sub,suffix in [(CV,'mp3','.mp3'),(SLR,'source_wav','.wav')]:
        want={Path(r['source_path']).name for r in rows if Path(r['source_path']).parent==d/sub}
        require({p.name for p in (d/sub).glob('*'+suffix)}==want,f'Extra or missing files: {d/sub}')
    print('Source selection and 4020 acquisition receipts: PASS',flush=True)
    return rows,history,clips

def history_hashes(history,clips):
    # All seven manifests: collect any recorded hash values; verify all historical
    # canonical WAVs across the four audio manifests, including replaced AU and Scottish.
    old=set(); decoded=set(); verified={}; covered=set()
    for rel in history:
        for r in readcsv(ROOT/rel):
            for k in ('source_mp3_sha256','wav_sha256','pcm_sha256','source_sha256'):
                v=r.get(k,'').strip().lower()
                if re.fullmatch(r'[a-f0-9]{64}',v):
                    (decoded if k=='pcm_sha256' else old).add(v)
    for rel in HIST_AUDIO:
        for r in readcsv(ROOT/rel):
            clip=audit.basename(r['source_clip']); h=r['wav_sha256'].strip().lower()
            require(re.fullmatch(r'[a-f0-9]{64}',h),'Missing historical WAV hash: '+clip)
            if h not in verified:
                p=(ROOT/'dataset_independent_test_600'/r['path']) if rel.startswith('dataset_independent_test_600/') else Path(r['audio_path'])
                if not p.is_absolute(): p=ROOT/p
                require(p.is_file() and sha(p)==h,'Missing/changed historical WAV: '+str(p))
                ph,_=pcm(p); verified[h]=ph; decoded.add(ph)
                if len(verified)%500==0: print('Historical WAVs verified:',len(verified),flush=True)
            if r.get('pcm_sha256','').strip(): require(verified[h]==r['pcm_sha256'],'Historical PCM hash mismatch: '+clip)
            covered.add(clip)
    require(clips<=covered,'Historical WAV coverage incomplete; missing '+str(len(clips-covered))+' clip names. Review before evaluation.')
    print('Historical WAVs verified:',len(verified),'| historical clip names covered:',len(covered),flush=True)
    return old,decoded,len(verified)

def prepare_one(r,ffmpeg,signature):
    p=Path(r['source_path']); rid=r['recording_id']; dst=OUT/'wav'/f'{rid}.wav'; side=OUT/'conversion_receipts'/f'{rid}.json'
    if side.exists():
        v=js(side); require(v['signature']==signature and v['source_sha256']==r['source_sha256'] and dst.is_file() and sha(dst)==v['wav_sha256'],'Conversion receipt mismatch: '+rid)
        h,x=pcm(dst); require(h==v['pcm_sha256'],'Cached PCM mismatch: '+rid)
        return v
    tmp=dst.with_suffix('.tmp.wav')
    cmd=[ffmpeg,'-nostdin','-hide_banner','-loglevel','error','-xerror','-y','-threads','1','-i',str(p),'-map','0:a:0','-vn','-ac','1','-ar','16000','-c:a','pcm_s16le','-map_metadata','-1',str(tmp)]
    try:
        result=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
        if result.returncode: return dict(**r,error='FFmpeg decode failed: '+result.stderr[-400:])
        h,x=pcm(tmp)
        # Do not crop or normalize. Keep out-of-range clips for review, not inference.
        peak=float(np.max(np.abs(x.astype(np.float32))))/32768
        rms=float(np.sqrt(np.mean((x.astype(np.float64)/32768)**2)))
        warnings=[]; errors=[]
        if len(x)>480000: errors.append('duration_over_30s')
        if peak==0: errors.append('digital_silence')
        if len(x)<16000: warnings.append('duration_under_1s')
        if rms<10**(-45/20): warnings.append('rms_below_minus45_dbfs')
        clipping=float(np.mean(np.abs(x.astype(np.int32))>=32760))
        if clipping>=.001: warnings.append('near_clipping_fraction_ge_0.001')
        os.replace(tmp,dst)
        v=dict(**r,signature=signature,audio_path=str(dst),wav_sha256=sha(dst),pcm_sha256=h,duration_seconds=len(x)/16000,sample_rate=16000,channels=1,bit_depth=16,rms_dbfs=20*np.log10(rms) if rms else None,peak_dbfs=20*np.log10(peak) if peak else None,near_clipping_fraction=clipping,quality_warnings=warnings,quality_errors=errors)
        save(side,v); return v
    finally:
        if tmp.exists(): tmp.unlink()

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--workers',type=int,default=4,choices=range(1,9)); a=ap.parse_args()
    start=time.monotonic(); ffmpeg=shutil.which('ffmpeg'); require(ffmpeg,'FFmpeg not found')
    version=subprocess.check_output([ffmpeg,'-version'],text=True).splitlines()[0]
    rows,history,clips=load_selection()
    sig=dict(cv21_selection=CV_SHA,slr83_selection=sha(SLR/'selection.json'),historical_manifests=history,conversion='ffmpeg mono 16000 PCM16 no crop/no normalization',ffmpeg=version)
    OUT.mkdir(exist_ok=True); (OUT/'wav').mkdir(exist_ok=True)
    settings=OUT/'settings.json'
    if settings.exists(): require(js(settings)==sig,'Preparation signature changed; preserve existing output')
    else: save(settings,sig)
    old,decoded,n=history_hashes(history,clips)
    print('Converting with',a.workers,'workers; no inference',flush=True)
    results=[]
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i,v in enumerate(ex.map(lambda r:prepare_one(r,ffmpeg,sig),rows),1):
            results.append(v)
            if i%100==0 or i==len(rows): print(f'Prepared {i}/{len(rows)} | elapsed {time.monotonic()-start:.1f}s',flush=True)
    issues=[]; warn=[]; converted=[r for r in results if 'wav_sha256' in r]; groups=defaultdict(list)
    for r in results:
        errors=list(r.get('quality_errors',[]))
        if 'error' in r: errors.append(r['error'])
        if r['source_sha256'] in old: errors.append('historical_source_hash_overlap')
        if r.get('wav_sha256') in old: errors.append('historical_wav_hash_overlap')
        if r.get('pcm_sha256') in decoded: errors.append('historical_pcm_overlap')
        if 'pcm_sha256' in r: groups[r['pcm_sha256']].append(r['recording_id'])
        if errors: issues.append(dict(recording_id=r['recording_id'],errors=errors))
        if r.get('quality_warnings'): warn.append(dict(recording_id=r['recording_id'],warnings=r['quality_warnings']))
    for h,rs in groups.items():
        if len(rs)>1: issues.append(dict(recording_ids=rs,errors=['internal_pcm_duplicate']))
    status='REVIEW_REQUIRED' if issues or len(converted)!=4020 else 'EXACT_INTEGRITY_PASS'
    # Candidate manifest only; no final acceptance freeze before near-duplicate review.
    manifest=OUT/'candidate_metadata.csv'; writecsv(manifest,[{k:(json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v) for k,v in r.items() if k!='signature'} for r in converted])
    report=dict(status=status,selected=4020,converted=len(converted),counts={d:{c:sum(r['dataset']==d and r['accent']==c for r in converted) for c in ('american','english','scottish')} for d in ('cv21','slr83')},historical_unique_wavs_verified=n,issues=issues,quality_warnings=warn,manifest_sha256=sha(manifest),near_duplicate_screening_completed=False,slr83_cross_corpus_speaker_overlap_verified=False,pretraining_overlap_verified=False,model_evaluated=False,elapsed_seconds=round(time.monotonic()-start,1))
    save(OUT/'preparation_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('issues','quality_warnings')},indent=2),flush=True)
    print('Blocking issues:',len(issues),'| quality warnings:',len(warn),flush=True)
    for issue in issues[:15]: print(issue)
    print('Report:',OUT/'preparation_report.json'); print('Status:',status,'| near-duplicate review pending | no inference')
if __name__=='__main__': main()
