"""Select capped Scottish CV26 held-out diagnostic triplets and prepare WAVs; no inference."""
import argparse, random, json, shutil, subprocess, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import audit_miku_scottish_cv26_local as a
import audit_cv21_fresh_speakers_v2 as h
import prepare_miku_fresh_4020 as p

ROOT=p.ROOT
OUT=ROOT/'dataset_miku_scottish_diagnostic_99_prepared'
AUDIT=ROOT/'results/miku_scottish_cv26_local_audit_v1/report.json'
PRIOR={
 'dataset_miku_fresh_4020_prepared/candidate_metadata.csv':(4020,'1543d14de4c1cd2e3200aa9f6b5052e2acaa8486e16659971eac092c3e8a86b6'),
 'dataset_miku_cv21_triplets_1800_prepared/candidate_metadata.csv':(1800,'e7ff1019c9b4cd6f52b8fbe43450d9c9932c18207784e43c887d90d5856ee975')}
SOURCE_HASH={'train':'612d767f5e9f49463d74973affd1f2997167f64e2692a36cc36876757120c898','dev':'3f2f4414465d939e354956061257736d0f758829fcae78222c8ddfb9c95ee3f4','test':'d89e5c3cacf2a5567a64f6bd6b9300a4495e6a44a131b683526d7be2e7ec8a96'}
require=p.require

def choose(groups):
    rng=random.Random(42); result=[]; counts={}
    for cid, texts in sorted(groups.items()):
        keys=sorted(texts); rng.shuffle(keys); k=min(4,len(keys)//3)
        if not k: continue
        counts[cid]=k
        for i in range(k):
            tid=f'scdiag_{len(counts):02d}_{i+1:02d}'
            for j,key in enumerate(keys[3*i:3*i+3],1):
                r=rng.choice(sorted(texts[key],key=lambda x:x['path']))
                result.append((cid,tid,j,r))
    return result,counts

def selection(src):
    report,detail=a.audit(src,ROOT)
    prev=p.js(AUDIT)
    for key in ('source_splits','by_project_role','exclusion_counts','history_sha256'):
        require(report[key]==prev[key],'Local audit changed: '+key)
    require(all(report['source_splits'][s]['sha256']==v for s,v in SOURCE_HASH.items()),'Source metadata changed')
    _,clips,history=h.historical()
    for rel,(_,digest) in a.SELECTIONS.items():
        require(p.sha(ROOT/rel)==digest,'Previous selection changed')
        clips.update(a.name(r['source_clip']) for r in p.js(ROOT/rel)['rows'])
    roles={r['speaker_id']:r for r in detail if r['project_role']=='test'}
    require(len(roles)==15,'Original test speaker count changed')
    model=a.read(ROOT/'dataset_whisper_2999/metadata.csv'); used=defaultdict(set); train=set()
    for r in model:
        text=a.norm(r['transcript']); cid=a.norm(r['source_client_id'])
        if r['split']=='train': train.add(text)
        if r['accent']=='scottish': used[cid].add(text)
    allrows=[r for s in ('train','dev','test') for r in a.read(src/(s+'.tsv'),'\t')]
    names=Counter(a.name(r['path']) for r in allrows); labels=defaultdict(set)
    for r in allrows: labels[a.norm(r['client_id'])].add(a.norm(r['accents']))
    groups=defaultdict(lambda:defaultdict(list))
    for r in allrows:
        cid=a.norm(r['client_id']); raw=r['path']; clip=a.name(raw); text=a.norm(r['sentence'])
        if cid not in roles or clip in clips or names[clip]!=1 or labels[cid]!={'scottish english'} or not a.votes(r) or not text or text in used[cid]: continue
        if '/' in raw or '\\' in raw or not clip.endswith('.mp3') or not (src/'clips'/raw).is_file(): continue
        groups[cid][text].append(r)
    chosen,counts=choose(groups)
    expected={cid:min(4,int(r['max_disjoint_new_sentence_triplets'])) for cid,r in roles.items() if int(r['max_disjoint_new_sentence_triplets'])>0}
    require(counts==expected and len(counts)==9 and len(chosen)==99,'Selection count differs from audit')
    rows=[]
    for cid,tid,j,r in chosen:
        path=src/'clips'/r['path']; digest=p.sha(path)
        rows.append(dict(recording_id=f'{tid}_{j}',triplet_id=tid,utterance_index=j,dataset='cv26_scottish_diagnostic',accent='scottish',speaker_id=cid,source_client_id=cid,source_clip=r['path'],transcript=r['sentence'],sentence_seen_in_model_training=a.norm(r['sentence']) in train,source_path=str(path),source_sha256=digest,source_mp3_sha256=digest))
    require(len({r['source_clip'] for r in rows})==len({r['source_sha256'] for r in rows})==99,'Duplicate source recording')
    return dict(method='seed42_cap4_distinct_new_to_speaker_sentences',source_metadata_sha256=SOURCE_HASH,historical_manifests=history,prior_selections={k:v[1] for k,v in a.SELECTIONS.items()},prior_prepared_manifests={k:v[1] for k,v in PRIOR.items()},speaker_triplet_counts=counts,rows=rows,limitations=['Previously evaluated test speaker IDs; diagnostic only.','New to speaker transcript means absent from original selected Scottish recordings for that ID; not necessarily absent from model training or pretraining.']),history

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--source',type=Path,default=Path.home()/'Downloads'/'1784535410774-cv26-scottish-english'); ap.add_argument('--workers',type=int,choices=range(1,9),default=4); args=ap.parse_args()
    start=time.monotonic(); ff=shutil.which('ffmpeg'); require(ff,'FFmpeg missing')
    manifest,history=selection(args.source.resolve()); rows=manifest['rows']; OUT.mkdir(exist_ok=True); (OUT/'wav').mkdir(exist_ok=True)
    sel=OUT/'selection.json'
    if sel.exists(): require(p.js(sel)==manifest,'Frozen selection differs; preserve existing output')
    else: p.save(sel,manifest)
    print('Frozen selection: PASS | 9 previously evaluated test speaker IDs | 33 triplets | 99 recordings',flush=True)
    _,historical_clips,_=h.historical(); old,decoded,n=p.history_hashes(history,historical_clips)
    require(n==6558,'Historical WAV count changed')
    for rel,(count,digest) in PRIOR.items():
        f=ROOT/rel; require(p.sha(f)==digest,'Prior manifest changed: '+rel); rr=p.readcsv(f); require(len(rr)==count,'Prior manifest count changed')
        for i,r in enumerate(rr,1):
            f=ROOT/Path(r['audio_path']); require(p.sha(f)==r['wav_sha256'],'Prior WAV changed: '+str(f)); ph,_=p.pcm(f); require(ph==r['pcm_sha256'],'Prior PCM changed'); decoded.add(ph)
            old.update(r[k] for k in ('source_sha256','wav_sha256') if r.get(k))
            if i%1000==0 or i==count: print(f'{rel}: {i}/{count} verified',flush=True)
    sig=dict(selection_sha256=p.sha(sel),historical_manifests=history,prior_prepared_manifests=manifest['prior_prepared_manifests'],conversion='ffmpeg mono 16000 PCM16 no crop/no normalization',ffmpeg=subprocess.check_output([ff,'-version'],text=True).splitlines()[0])
    settings=OUT/'settings.json'
    if settings.exists(): require(p.js(settings)==sig,'Preparation settings changed')
    else: p.save(settings,sig)
    p.OUT=OUT; converted=[]; issues=[]; warnings=[]; seen=set()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i,r in enumerate(ex.map(lambda row:p.prepare_one(row,ff,sig),rows),1):
            errs=list(r.get('quality_errors',[])); ph=r.get('pcm_sha256')
            if 'error' in r: errs.append(r['error'])
            if r['source_sha256'] in old or r.get('wav_sha256') in old or ph in decoded: errs.append('historical_or_prior_overlap')
            if ph:
                if ph in seen: errs.append('internal_pcm_duplicate')
                seen.add(ph); converted.append(r)
            if errs: issues.append(dict(recording_id=r['recording_id'],errors=errs))
            if r.get('quality_warnings'): warnings.append(dict(recording_id=r['recording_id'],warnings=r['quality_warnings']))
            if i%20==0 or i==len(rows): print(f'Prepared {i}/{len(rows)}',flush=True)
    require(converted,'No conversions completed')
    path=OUT/'candidate_metadata.csv'; p.writecsv(path,[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items() if k!='signature'} for r in converted]); groups=defaultdict(list)
    for r in converted: groups[r['triplet_id']].append(r)
    durations={tid:(sum(round(r['duration_seconds']*16000) for r in rr)+6400)/16000 for tid,rr in groups.items() if len(rr)==3}
    over=[tid for tid,d in durations.items() if d>30]
    if over: issues.append(dict(overlong_triplet_ids=over,errors=['merged_duration_over_30_seconds']))
    report=dict(status='EXACT_INTEGRITY_PASS' if not issues and len(converted)==99 and len(durations)==33 else 'REVIEW_REQUIRED',selection_sha256=p.sha(sel),manifest_sha256=p.sha(path),speakers=9,converted=len(converted),complete_triplets=len(durations),mean_merged_seconds=sum(durations.values())/len(durations) if durations else None,over_30_seconds=len(over),historical_wavs_verified=n,prior_evaluation_wavs_verified=5820,quality_warnings=warnings,issues=issues,near_duplicate_screening_completed=False,model_evaluated=False,diagnostic_only=True,elapsed_seconds=round(time.monotonic()-start,1))
    p.save(OUT/'preparation_report.json',report); print(json.dumps(report,indent=2)); print('Report:',OUT/'preparation_report.json')
if __name__=='__main__': main()
