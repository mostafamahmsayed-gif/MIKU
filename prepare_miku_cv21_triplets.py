"""Verify and convert the frozen 1800 CV21 recordings. No model inference.
Reuse original preparation routines and include prior 4020 in exact overlap checks.
Run in accent_evaluation after extracting the Colab ZIP.
"""
import argparse, json, shutil, subprocess, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import prepare_miku_fresh_4020 as p
import acquire_miku_cv21_triplets as t
import audit_cv21_fresh_speakers_v2 as a
ROOT=p.ROOT
SOURCE=ROOT/'dataset_cv21_fresh_triplets_1800'
OUT=ROOT/'dataset_miku_cv21_triplets_1800_prepared'
OLD=p.OUT
SELECTION='145919333c131d2a2144b7a34a6608957477dbee08f2bc81bb29a1dddfd61b22'
OLD_MANIFEST='1543d14de4c1cd2e3200aa9f6b5052e2acaa8486e16659971eac092c3e8a86b6'

def require(ok,msg): p.require(ok,msg)

def selection():
    path=SOURCE/'selection.json'
    require(p.sha(path)==SELECTION,'Triplet selection SHA mismatch')
    m=t.load_triplets(path)
    ids, clips, history=a.historical()
    require(history==m['history'],'Historical manifests changed')
    prior=p.CV/'selection.json'
    require(p.sha(prior)==t.PRIOR,'Prior CV21 selection changed')
    old=p.js(prior)['rows']
    ids.update(a.norm(r['source_client_id']) for r in old)
    names=clips|{a.basename(r['source_clip']) for r in old}
    require(not ids.intersection(a.norm(r['source_client_id']) for r in m['rows']),'Known speaker ID overlap')
    require(not names.intersection(a.basename(r['source_clip']) for r in m['rows']),'Known source filename overlap')
    report=p.js(SOURCE/'acquisition_report.json')
    require(report['selection_sha256']==SELECTION and report['selected']==report['retrieved']==1800 and report['missing']==0,'Acquisition incomplete or mismatched')
    rows=[]
    for r in m['rows']:
        rid=r['recording_id']; src=SOURCE/'mp3'/f'{rid}.mp3'; rec=p.js(SOURCE/'receipts'/f'{rid}.json')
        require(rec['selection_sha256']==SELECTION and rec['source_clip']==r['source_clip'],'Receipt mismatch: '+rid)
        require(a.basename(rec['archive_member'])==r['source_clip'] and rec['source_archive'].startswith('audio/en/validated/'),'Archive mismatch: '+rid)
        require(src.stat().st_size==rec['bytes'] and p.sha(src)==rec['source_mp3_sha256'],'Source hash mismatch: '+rid)
        rows.append(dict(r,dataset='cv21_triplets',speaker_id=r['source_client_id'],source_sha256=rec['source_mp3_sha256'],source_mp3_sha256=rec['source_mp3_sha256'],source_archive=rec['source_archive'],source_path=str(src)))
    require({x.name for x in (SOURCE/'mp3').glob('*.mp3')}=={Path(r['source_path']).name for r in rows},'Extra/missing MP3 files')
    require(len({r['source_sha256'] for r in rows})==1800,'Duplicate MP3 bytes')
    print('Frozen selection, historical exclusions and 1800 acquisition receipts: PASS',flush=True)
    return rows,history,clips

def prior_hashes(old_hashes,decoded):
    path=OLD/'candidate_metadata.csv'; require(p.sha(path)==OLD_MANIFEST,'Prior 4020 manifest changed')
    rows=p.readcsv(path); require(len(rows)==4020,'Prior count mismatch')
    for i,r in enumerate(rows,1):
        f=Path(r['audio_path']); require(p.sha(f)==r['wav_sha256'],'Prior WAV changed: '+str(f))
        h,_=p.pcm(f); require(h==r['pcm_sha256'],'Prior PCM changed: '+str(f))
        old_hashes.update(r[k] for k in ('wav_sha256','source_sha256') if r.get(k))
        decoded.add(h)
        if i%1000==0 or i==4020: print(f'Prior evaluation WAVs verified: {i}/4020',flush=True)

def triplet_lengths(rows):
    groups=defaultdict(list)
    for r in rows: groups[r['triplet_id']].append(r)
    result=[]
    for tid,rs in sorted(groups.items()):
        if len(rs)!=3: continue
        rs.sort(key=lambda r:r['utterance_index'])
        frames=sum(round(r['duration_seconds']*16000) for r in rs)+6400
        result.append(dict(triplet_id=tid,accent=rs[0]['accent'],speaker_id=rs[0]['speaker_id'],recording_ids='|'.join(r['recording_id'] for r in rs),merged_duration_seconds=frames/16000,within_30_seconds=frames<=480000))
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--workers',type=int,default=4,choices=range(1,9)); args=ap.parse_args()
    start=time.monotonic(); ff=shutil.which('ffmpeg'); require(ff,'FFmpeg not found')
    rows,history,clips=selection(); old,decoded,n=p.history_hashes(history,clips); prior_hashes(old,decoded)
    sig=dict(selection_sha256=SELECTION,prior_manifest_sha256=OLD_MANIFEST,historical_manifests=history,conversion='ffmpeg mono 16000 PCM16 no crop/no normalization',ffmpeg=subprocess.check_output([ff,'-version'],text=True).splitlines()[0])
    OUT.mkdir(exist_ok=True); (OUT/'wav').mkdir(exist_ok=True)
    settings=OUT/'settings.json'
    if settings.exists(): require(p.js(settings)==sig,'Preparation settings changed')
    else: p.save(settings,sig)
    p.OUT=OUT # Existing conversion writes only to this new dataset.
    converted=[]; issues=[]; warnings=[]; seen=set()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i,r in enumerate(ex.map(lambda row:p.prepare_one(row,ff,sig),rows),1):
            errors=list(r.get('quality_errors',[]))
            if 'error' in r: errors.append(r['error'])
            if r['source_sha256'] in old or r.get('wav_sha256') in old: errors.append('historical_or_prior_source_overlap')
            h=r.get('pcm_sha256')
            if h:
                if h in decoded: errors.append('historical_or_prior_pcm_overlap')
                if h in seen: errors.append('internal_pcm_duplicate')
                seen.add(h); converted.append(r)
            if errors: issues.append(dict(recording_id=r['recording_id'],errors=errors))
            if r.get('quality_warnings'): warnings.append(dict(recording_id=r['recording_id'],warnings=r['quality_warnings']))
            if i%100==0 or i==1800: print(f'Prepared {i}/1800 | elapsed {time.monotonic()-start:.1f}s',flush=True)
    require(converted,'No conversions completed')
    manifest=OUT/'candidate_metadata.csv'; p.writecsv(manifest,[{k:(json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v) for k,v in r.items() if k!='signature'} for r in converted])
    groups=triplet_lengths(converted)
    if groups: p.writecsv(OUT/'triplet_durations.csv',groups)
    stats={}
    for c in ('american','english'):
        g=[r for r in groups if r['accent']==c]
        stats[c]=dict(complete_triplets=len(g),mean_merged_seconds=sum(r['merged_duration_seconds'] for r in g)/len(g) if g else None,over_30_seconds=sum(not r['within_30_seconds'] for r in g))
    report=dict(status='EXACT_INTEGRITY_PASS' if not issues and len(converted)==1800 and len(groups)==600 else 'REVIEW_REQUIRED',selection_sha256=SELECTION,manifest_sha256=p.sha(manifest),converted=len(converted),historical_wavs_verified=n,previous_evaluation_wavs_verified=4020,triplet_duration_statistics=stats,issues=issues,quality_warnings=warnings,near_duplicate_screening_completed=False,model_evaluated=False,pretraining_overlap_verified=False,elapsed_seconds=round(time.monotonic()-start,1))
    p.save(OUT/'preparation_report.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('issues','quality_warnings')},indent=2))
    print('Blocking issues:',len(issues),'| quality warnings:',len(warnings))
    print('Report:',OUT/'preparation_report.json'); print('No inference. Overlong triplets retained for protocol review; none truncated or replaced.')
if __name__=='__main__': main()
