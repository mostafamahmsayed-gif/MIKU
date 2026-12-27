"""Read-only Scottish CV26 inventory. No audio decoding, downloads, selection, or model inference."""
import argparse, csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HISTORY = {
    'dataset_888/metadata_with_splits.csv': 888,
    'dataset_2999/metadata_2999.csv': 2999,
    'dataset_4047/metadata_4047.csv': 4047,
    'dataset_4047_701515/metadata_4047_701515.csv': 4047,
    'dataset_independent_test_600/verified_metadata.csv': 600,
    'dataset_scottish_1000/selected_metadata.csv': 1000,
    'dataset_whisper_2999/metadata.csv': 2999,
}
SELECTIONS = {
    'dataset_cv21_fresh_3000/selection.json': (3000,'9a7b64ac6214630f5e8e0358f866e218c07a1ce156bcd94e78c9ba8435c5c3e2'),
    'dataset_cv21_fresh_triplets_1800/selection.json': (1800,'145919333c131d2a2144b7a34a6608957477dbee08f2bc81bb29a1dddfd61b22'),
}
MODEL_META_SHA='1c7dd1f009cb23168bd61ccb7e30c38f8757a66e31d91bbedff6aae06ee23933'
SELECTED_SHA='a4a992cc8528dd1eabaaa2f81aaf882d29b8ba0f5c0c4f45061d132095863a29'
def norm(x): return ' '.join((x or '').casefold().split())
def name(x): return (x or '').replace('\\','/').rsplit('/',1)[-1].casefold()
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def require(ok, msg):
    if not ok: raise RuntimeError(msg)
def read(p, delim=','):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f,delimiter=delim))
def index(rows, ids, clips):
    for r in rows:
        cid=norm(r['source_client_id']); clip=name(r['source_clip'])
        require(cid and clip,'Missing ID/clip in history')
        ids.add(cid); clips.add(clip)
def votes(r):
    try: return int(r['up_votes'])>=2 and int(r['down_votes'])==0
    except (KeyError,ValueError,TypeError): return False

def audit(src, root):
    hist_ids=set(); hist_clips=set(); history={}
    for rel,n in HISTORY.items():
        p=root/rel; rows=read(p); require(len(rows)==n,'Historical count mismatch: '+rel)
        h=sha(p); history[rel]=h
        if rel.endswith('dataset_whisper_2999/metadata.csv'):
            require(h==MODEL_META_SHA,'Frozen Whisper metadata hash mismatch'); model=rows
        if rel.endswith('dataset_scottish_1000/selected_metadata.csv'):
            require(h==SELECTED_SHA,'Original Scottish selection hash mismatch'); selected=rows
        index(rows,hist_ids,hist_clips)
    prior_ids=set(); prior_clips=set()
    for rel,(n,expected) in SELECTIONS.items():
        p=root/rel; require(sha(p)==expected,'Frozen selection hash mismatch: '+rel)
        rows=json.loads(p.read_text(encoding='utf-8'))['rows']; require(len(rows)==n,'Selection count mismatch: '+rel)
        index(rows,prior_ids,prior_clips); history[rel]=expected
    model_roles=defaultdict(set); selected_roles=defaultdict(set); used_text=defaultdict(set); used_counts=Counter(); train_text=set()
    for r in model:
        cid=norm(r['source_client_id']); s=r['split']; c=r['accent']; text=norm(r.get('transcript'))
        model_roles[cid].add((c,s))
        if s=='train' and text: train_text.add(text)
        if c=='scottish':
            used_counts[cid]+=1
            if text: used_text[cid].add(text)
    for r in selected: selected_roles[norm(r['source_client_id'])].add(r['split'])
    require(all(len(v)==1 for v in model_roles.values()),'Conflicting model speaker roles')
    require(all(model_roles[c]=={('scottish',next(iter(v)))} and len(v)==1 for c,v in selected_roles.items()),'Scottish selection/model split disagreement')
    require(Counter(next(iter(v)) for v in selected_roles.values())=={'train':171,'validation':25,'test':15},'Unexpected Scottish speaker counts')
    records=[]; source_splits=defaultdict(set); labels=defaultdict(set); names=Counter(); source_summary={}
    for s in ('train','dev','test'):
        p=src/(s+'.tsv'); rows=read(p,'\t'); ss=set()
        for r in rows:
            cid=norm(r['client_id']); clip=name(r['path']); label=norm(r['accents'])
            if cid: source_splits[cid].add(s); ss.add(cid); labels[cid].add(label)
            if clip: names[clip]+=1
            records.append((s,r))
        source_summary[s]={'rows':len(rows),'speaker_ids':len(ss),'sha256':sha(p)}
    require(not any(len(v)>1 for v in source_splits.values()),'Source split speaker overlap; review before proceeding')
    def role(cid):
        if cid in selected_roles: return next(iter(selected_roles[cid]))
        if cid in hist_ids or cid in prior_ids: return 'other_project_history'
        return 'unused_known_id'
    groups=defaultdict(lambda: {'total_source_rows':0,'unused_existing_clips':0,'strict_eligible_clips':0,'strict_texts':set(),'strict_new_speaker_texts':set(),'strict_unseen_training_texts':set()})
    rejects=Counter(); missing=[]
    for s,r in records:
        cid=norm(r['client_id']); clip=name(r['path']); text=norm(r.get('sentence')); raw=r['path']
        if not cid or not clip: rejects['missing_id_or_name']+=1; continue
        z=groups[cid]; z['total_source_rows']+=1
        if clip in hist_clips or clip in prior_clips: rejects['known_used_filename']+=1; continue
        if names[clip]!=1: rejects['nonunique_filename']+=1; continue
        if '/' in raw or '\\' in raw or not clip.endswith('.mp3'): rejects['invalid_mp3_name']+=1; continue
        if not (src/'clips'/raw).is_file(): rejects['missing_source_audio']+=1; missing.append(raw); continue
        if labels[cid]!={'scottish english'}: rejects['nonexclusive_scottish_label']+=1; continue
        z['unused_existing_clips']+=1
        if not text: rejects['empty_transcript']+=1; continue
        if not votes(r): rejects['vote_filter']+=1; continue
        z['strict_eligible_clips']+=1; z['strict_texts'].add(text)
        if text not in used_text[cid]: z['strict_new_speaker_texts'].add(text)
        if text not in train_text: z['strict_unseen_training_texts'].add(text)
    detail=[]
    for cid,z in sorted(groups.items()):
        n=len(z['strict_texts']); fresh=len(z['strict_new_speaker_texts']); unseen=len(z['strict_unseen_training_texts'])
        detail.append(dict(speaker_id=cid,source_split=next(iter(source_splits[cid])),project_role=role(cid),previous_scottish_model_clips=used_counts[cid],total_source_rows=z['total_source_rows'],unused_existing_clips=z['unused_existing_clips'],strict_eligible_clips=z['strict_eligible_clips'],strict_distinct_sentences=n,strict_new_sentences_for_speaker=fresh,strict_sentences_unseen_in_model_training=unseen,max_disjoint_distinct_sentence_triplets=n//3,max_disjoint_new_sentence_triplets=fresh//3))
    stats={}
    for k in ('train','validation','test','other_project_history','unused_known_id'):
        rr=[r for r in detail if r['project_role']==k]
        stats[k]=dict(speaker_ids=len(rr),source_rows=sum(r['total_source_rows'] for r in rr),previous_scottish_model_clips=sum(r['previous_scottish_model_clips'] for r in rr),unused_existing_clips=sum(r['unused_existing_clips'] for r in rr),strict_eligible_clips=sum(r['strict_eligible_clips'] for r in rr),speakers_with_at_least_3_distinct_sentences=sum(r['strict_distinct_sentences']>=3 for r in rr),speakers_with_at_least_3_new_sentences=sum(r['strict_new_sentences_for_speaker']>=3 for r in rr),speakers_with_at_least_3_sentences_unseen_in_training=sum(r['strict_sentences_unseen_in_model_training']>=3 for r in rr),max_disjoint_distinct_sentence_triplets=sum(r['max_disjoint_distinct_sentence_triplets'] for r in rr),max_disjoint_new_sentence_triplets=sum(r['max_disjoint_new_sentence_triplets'] for r in rr))
    report=dict(status='LOCAL_SCOTTISH_INVENTORY_COMPLETE',source_folder=str(src),source_splits=source_summary,total_metadata_rows=len(records),total_source_speaker_ids=len(source_splits),by_project_role=stats,exclusion_counts=dict(rejects),history_sha256=history,limitations=['Metadata and file existence only; no audio hashes, duration, near duplicates, or actual speaker identity verified.','Triplet counts are upper bounds before audio checks; one speaker can contribute multiple correlated triplets.','Strict eligibility uses >=2 positive votes, zero negative votes, exclusive Scottish label and nonempty distinct normalized transcripts.','Train/validation/test refer to original Whisper split, not the source TSV partition. Previously evaluated test speakers are diagnostic only.','Known unused IDs are not proof of pretraining independence or cross-corpus identity independence. OpenSLR identity mapping unavailable.','No selection, downloads, model execution or training.'])
    return report,detail

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--source',type=Path,default=Path.home()/'Downloads'/'1784535410774-cv26-scottish-english'); args=ap.parse_args()
    src=args.source.resolve(); require((src/'clips').is_dir(),'Missing clips folder: '+str(src)+'; supply --source with extracted dataset path')
    report,detail=audit(src,ROOT)
    out=ROOT/'results/miku_scottish_cv26_local_audit_v1'; out.mkdir(parents=True,exist_ok=True)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    if detail:
        with (out/'speaker_inventory.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(detail[0])); w.writeheader(); w.writerows(detail)
    print(json.dumps({k:v for k,v in report.items() if k!='history_sha256'},indent=2,allow_nan=False)); print('Report:',out/'report.json')
if __name__=='__main__': main()
