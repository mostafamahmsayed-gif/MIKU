"""Stage 35.1: read-only capacity audit for three-utterance training.
No network, audio decoding, model inference, selection or changes to old data.
Python 3.11+; existing HF cache or --cv21-metadata is required.
"""
import argparse, csv, hashlib, json, time
from pathlib import Path
from collections import Counter, defaultdict

ROOT=Path(__file__).resolve().parent
CLASSES=('american','english','scottish')
LEVELS=(3,6,9,12,15,18,30)
HISTORY={
 'dataset_888/metadata_with_splits.csv':(888,'b7d779eeac7675299a4bc096b96e693e2ccec45ff869a882879bd264b49c074f'),
 'dataset_2999/metadata_2999.csv':(2999,'fb436a1a37064c8631dc2e2f442278c050e5637d4aad2e71d3accbc6538accf7'),
 'dataset_4047/metadata_4047.csv':(4047,'2b05a2b85aecf4c1047881feb62649f5e03af8c4f926b5e12d06d182b809539f'),
 'dataset_4047_701515/metadata_4047_701515.csv':(4047,'8213338b1523bcb0d20d7e68122bd340dd5d37c8c16810afd1da780dadd4dbd7'),
 'dataset_independent_test_600/verified_metadata.csv':(600,'1c13f33191efe299fa1c43db4198ecf9f63078d8ba7575f7f62d3429f4476495'),
 'dataset_scottish_1000/selected_metadata.csv':(1000,'a4a992cc8528dd1eabaaa2f81aaf882d29b8ba0f5c0c4f45061d132095863a29'),
 'dataset_whisper_2999/metadata.csv':(2999,'1c7dd1f009cb23168bd61ccb7e30c38f8757a66e31d91bbedff6aae06ee23933')}
SELECTIONS={
 'dataset_cv21_fresh_3000/selection.json':(3000,'9a7b64ac6214630f5e8e0358f866e218c07a1ce156bcd94e78c9ba8435c5c3e2'),
 'dataset_cv21_fresh_triplets_1800/selection.json':(1800,'145919333c131d2a2144b7a34a6608957477dbee08f2bc81bb29a1dddfd61b22')}
CV_SHA='d93245cd3140f944d7f74b29dc280397bcaac0a8d220d5056c5346c73be28bfe'
SC_HASH={'train':'612d767f5e9f49463d74973affd1f2997167f64e2692a36cc36876757120c898','dev':'3f2f4414465d939e354956061257736d0f758829fcae78222c8ddfb9c95ee3f4','test':'d89e5c3cacf2a5567a64f6bd6b9300a4495e6a44a131b683526d7be2e7ec8a96'}
LABELS={'united states english':'american','american english':'american','england english':'english','scottish english':'scottish'}
ROLES=('train','validation','other_historical_development','unused_known_id','excluded_test','conflicting_history')
def norm(s): return ' '.join((s or '').casefold().split())
def name(s): return (s or '').replace('\\','/').rsplit('/',1)[-1].casefold()
def accent(s): return {'british':'english'}.get(norm(s),norm(s))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def read(p,delim=','):
    with p.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f,delimiter=delim)
def exists_path(s,root):
    if not s: return False
    p=Path(s); return (p if p.is_absolute() else root/p).is_file()
def role_for(cid,c,history,model,blocked):
    if cid in blocked: return 'excluded_test'
    roles=history.get(cid,set())
    if any(a!=c for a,s in roles): return 'conflicting_history'
    if cid in model:
        a,s=model[cid]
        if a!=c: return 'conflicting_history'
        if s=='train' and any(z=='validation' for _,z in roles): return 'other_historical_development'
        return s
    if roles: return 'other_historical_development'
    return 'unused_known_id'
def history_load(root):
    history=defaultdict(set); model={}; blocked=set(); blocked_names=set(); known=defaultdict(set); local=defaultdict(set); local_names=set(); owner=defaultdict(set); provenance={}
    for rel,(n,h) in HISTORY.items():
        p=root/rel; require(sha(p)==h,'Historical SHA mismatch: '+rel); rows=list(read(p)); require(len(rows)==n,'Historical row count mismatch: '+rel); provenance[rel]=h
        for r in rows:
            cid=norm(r['source_client_id']); clip=name(r['source_clip']); c=accent(r['accent']); s=norm(r.get('split'))
            require(cid and clip,'Missing historical ID or clip: '+rel)
            if 'independent_test' in rel: s='test'
            # Earlier unsplit corpora are historical development, never presumed fresh.
            s={'dev':'validation','val':'validation'}.get(s,s or 'unspecified')
            require(s in ('train','validation','test','unspecified'),'Unknown historical split: '+s)
            history[cid].add((c,s)); owner[clip].add((cid,c))
            if s=='test': blocked.add(cid); blocked_names.add(clip)
            if rel.startswith('dataset_whisper_2999/'):
                require(cid not in model or model[cid]==(c,s),'Whisper speaker split conflict'); model[cid]=(c,s)
            text=norm(r.get('transcript') or r.get('sentence'))
            if text:
                known[(c,cid)].add(text)
                if any(exists_path(r.get(k),root) for k in ('audio_path','source_mp3_path','wav_path')):
                    local[(c,cid)].add(text); local_names.add((cid,c,clip))
    for rel,(n,h) in SELECTIONS.items():
        p=root/rel; require(sha(p)==h,'Previous selection SHA mismatch: '+rel); rows=json.loads(p.read_text(encoding='utf-8'))['rows']; require(len(rows)==n,'Previous selection row count mismatch'); provenance[rel]=h
        for r in rows:
            cid=norm(r['source_client_id']); clip=name(r['source_clip']); require(cid and clip,'Missing evaluation ID or clip'); blocked.add(cid); blocked_names.add(clip)
    # A clip associated with any held-out speaker or ambiguous historical ownership is excluded.
    for clip,owners in owner.items():
        if len(owners)!=1 or any(cid in blocked for cid,_ in owners): blocked_names.add(clip)
    return history,model,blocked,blocked_names,known,local,local_names,owner,provenance

def scan(paths,source,raw_dirs,history,model,blocked,blocked_names,local_names,owner):
    labels=defaultdict(set); names=Counter(); rows=0; target=('scottish',) if source=='cv26' else ('american','english')
    for p in paths:
        for r in read(p,'\t'):
            rows+=1; cid=norm(r['client_id']); label=norm(r['accents']); clip=name(r['path'])
            if cid and cid not in blocked and label: labels[cid].add(LABELS.get(label,'OTHER:'+label))
            if clip: names[clip]+=1
    print(source, 'pass 1 complete:',rows,'rows',flush=True)
    eligible=defaultdict(set); local=defaultdict(set); new=defaultdict(set); counts=Counter()
    for p in paths:
        for r in read(p,'\t'):
            c=LABELS.get(norm(r['accents'])); cid=norm(r['client_id']); clip=name(r['path']); text=norm(r.get('sentence')); raw=r['path']
            if c not in target: continue
            if not cid or cid in blocked or clip in blocked_names: counts['held_out_or_missing_id']+=1; continue
            if labels[cid]!={c} or names[clip]!=1 or not text or not clip.endswith('.mp3') or '/' in raw or '\\' in raw: counts['label_filename_or_text']+=1; continue
            if clip in owner and owner[clip]!={(cid,c)}: counts['historical_clip_owner_conflict']+=1; continue
            try: valid=int(r['up_votes'])>=2 and int(r['down_votes'])==0
            except (ValueError,TypeError,KeyError): valid=False
            if not valid: counts['vote_filter']+=1; continue
            k=(c,cid); eligible[k].add(text)
            if clip not in owner: new[k].add(text)
            if (cid,c,clip) in local_names or any((d/raw).is_file() for d in raw_dirs): local[k].add(text)
    return rows,eligible,local,new,dict(counts)
def capacity(values):
    return {'speaker_ids':len(values),'distinct_sentences_total':sum(values),'max_disjoint_triplets':sum(n//3 for n in values),**{f'at_least_{n}':sum(v>=n for v in values) for n in LEVELS}}
def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--cv21-metadata',type=Path); ap.add_argument('--cv21-clips',type=Path,action='append',default=[]); ap.add_argument('--scottish-source',type=Path,default=Path.home()/'Downloads'/'1784535410774-cv26-scottish-english'); args=ap.parse_args(); start=time.monotonic()
    history,model,blocked,blocked_names,known,historical_local,local_names,owner,provenance=history_load(ROOT)
    print('Historical manifests and previous evaluation selections: PASS | blocked IDs:',len(blocked),flush=True)
    if args.cv21_metadata: cv=args.cv21_metadata
    else:
        from huggingface_hub import hf_hub_download
        cv=Path(hf_hub_download('mteb/common_voice_21_0','transcripts/en/validated.tsv',repo_type='dataset',revision='a6f490798cf4d9b03de3b7f5af83277e03c4d64b',local_files_only=True))
    require(sha(cv)==CV_SHA,'CV21 metadata SHA mismatch')
    src=args.scottish_source; require((src/'clips').is_dir(),'Missing Scottish clips directory; use --scottish-source')
    sc=[src/(s+'.tsv') for s in SC_HASH]
    for s,p in zip(SC_HASH,sc): require(sha(p)==SC_HASH[s],'Scottish TSV SHA mismatch: '+s)
    for p in args.cv21_clips: require(p.is_dir(),'Missing --cv21-clips directory: '+str(p))
    print('Source TSV hashes: PASS | no network or audio inference',flush=True)
    all_e={}; all_l={}; all_n={}; sources={}
    for paths,source,dirs,expected in [(sc,'cv26',[src/'clips'],20293),([cv],'cv21',args.cv21_clips,1844985)]:
        n,e,l,u,rejects=scan(paths,source,dirs,history,model,blocked,blocked_names,local_names,owner); require(n==expected,'Unexpected TSV row count: '+source)
        all_e.update(e); all_l.update(l); all_n.update(u); sources[source]={'metadata_rows':n,'exclusions':rejects}
        print(source,'pass 2 complete | strict eligible speaker IDs:',len(e),flush=True)
    details=[]
    for c,cid in sorted(set(all_e)|set(historical_local)|set(known)):
        if c not in CLASSES: continue
        k=(c,cid); role=role_for(cid,c,history,model,blocked)
        e=all_e.get(k,set()); l=all_l.get(k,set()); u=all_n.get(k,set()); h=historical_local.get(k,set())
        details.append(dict(accent=c,speaker_id=cid,role=role,strict_metadata_distinct=len(e),strict_local_distinct=len(l),strict_new_filename_distinct=len(u),historical_local_distinct_unverified_votes=len(h),historical_or_strict_local_distinct=len(h|l)))
    fields=('strict_metadata_distinct','strict_local_distinct','strict_new_filename_distinct','historical_local_distinct_unverified_votes','historical_or_strict_local_distinct')
    by={c:{role:{f:capacity([r[f] for r in details if r['accent']==c and r['role']==role and r[f]>0]) for f in fields} for role in ROLES} for c in CLASSES}
    compact={c:{role:{'metadata_12':by[c][role]['strict_metadata_distinct']['at_least_12'],'metadata_6':by[c][role]['strict_metadata_distinct']['at_least_6'],'local_12':by[c][role]['strict_local_distinct']['at_least_12'],'local_6':by[c][role]['strict_local_distinct']['at_least_6'],'local_including_unverified_historical_12':by[c][role]['historical_or_strict_local_distinct']['at_least_12'],'local_including_unverified_historical_6':by[c][role]['historical_or_strict_local_distinct']['at_least_6']} for role in ROLES if role not in ('excluded_test','conflicting_history')} for c in CLASSES}
    report=dict(status='MERGED_DEVELOPMENT_CAPACITY_AUDIT_COMPLETE',sources=sources,history_sha256=provenance,blocked_known_speaker_ids=len(blocked),blocked_filenames=len(blocked_names),by_accent_role=by,compact=compact,preferred_design=dict(train_speakers_per_accent=60,train_distinct_recordings_per_speaker=12,validation_speakers_per_accent=15,validation_distinct_recordings_per_speaker=6),limitations=['Counts are upper bounds; no duration, PCM hashes, near duplicates or actual person identity verified.','Strict metadata includes eligible previously used development clips, not only new clips. Strict local counts require a matching historical file or explicitly supplied raw clips directory. Other local archives/folders are not searched. Historical local counts without confirmed current TSV votes are shown separately, not eligible by default.','All known historical test IDs and the two recent CV21 evaluation selections are excluded from development. OpenSLR identities cannot be linked to Common Voice.','Existing Whisper train/validation roles preserved; other historical development quarantined for review, not automatically eligible for train. Unused IDs counted separately and not selected, to avoid spending remaining acceptance speakers blindly.','No split chosen, audio acquired, or model trained.'],elapsed_seconds=round(time.monotonic()-start,2))
    out=ROOT/'results/miku_merged_development_capacity_v1'; out.mkdir(parents=True,exist_ok=True)
    dest=out/'report.json'; tmp=out/'report.json.tmp'; tmp.write_text(json.dumps(report,indent=2),encoding='utf-8'); tmp.replace(dest)
    with (out/'speaker_inventory.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(details[0])); w.writeheader(); w.writerows(details)
    print(json.dumps({'status':report['status'],'compact':compact,'elapsed_seconds':report['elapsed_seconds']},indent=2)); print('Full report:',dest)
if __name__=='__main__': main()
