"""Metadata-only feasibility audit for unseen CV21 speaker triplets. No inference or audio downloads."""
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path
import audit_cv21_fresh_speakers_v2 as a
import acquire_cv21_3000 as ac

CLASSES=('american','english','scottish')
EXPECTED_SHA='9a7b64ac6214630f5e8e0358f866e218c07a1ce156bcd94e78c9ba8435c5c3e2'

def scan(p, old_ids, old_clips, seen_ids, seen_clips):
    labels=defaultdict(set); names=Counter(); n=0
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            n+=1; cid=a.norm(r['client_id']); label=a.norm(r['accents']); c=a.LABELS.get(label); name=a.basename(r['path'])
            if cid and label and cid not in old_ids: labels[cid].add(c or 'OTHER:'+label)
            if name and c: names[name]+=1
    fresh={c:defaultdict(set) for c in CLASSES}; diagnostic={c:defaultdict(set) for c in CLASSES}
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            c=a.LABELS.get(a.norm(r['accents'])); cid=a.norm(r['client_id']); name=a.basename(r['path']); sentence=a.norm(r['sentence'])
            if c not in CLASSES or not cid or cid in old_ids or name in old_clips or not name.endswith('.mp3') or not sentence or names[name]!=1 or labels[cid]!={c}: continue
            try: valid=int(r['up_votes'])>=2 and int(r['down_votes'])==0
            except (ValueError,TypeError): continue
            if not valid: continue
            if cid not in seen_ids and name not in seen_clips: fresh[c][cid].add(sentence)
            elif cid in seen_ids and name not in seen_clips: diagnostic[c][cid].add(sentence)
    def stats(groups):
        return {c:{'speaker_ids_with_eligible_sentences':len(z),'at_least_2_distinct_sentences':sum(len(s)>=2 for s in z.values()),'at_least_3_distinct_sentences':sum(len(s)>=3 for s in z.values()),'at_least_4_distinct_sentences':sum(len(s)>=4 for s in z.values()),'at_least_6_distinct_sentences':sum(len(s)>=6 for s in z.values())} for c,z in groups.items()}
    return {'metadata_rows':n,'fresh_speakers':stats(fresh),'previously_evaluated_speakers_additional_sentences_only':stats(diagnostic)}

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--metadata',type=Path); args=ap.parse_args()
    ids,clips,history=a.historical()
    psel=a.ROOT/'dataset_cv21_fresh_3000/selection.json'
    if ac.sha(psel)!=EXPECTED_SHA: raise SystemExit('Prior selection hash mismatch')
    m=ac.load_manifest(psel)
    if m['history']!=history: raise SystemExit('Historical manifests changed')
    seen_ids={a.norm(r['source_client_id']) for r in m['rows']}; seen_clips={a.basename(r['source_clip']) for r in m['rows']}
    if args.metadata: p=args.metadata
    else:
        from huggingface_hub import hf_hub_download
        p=Path(hf_hub_download(ac.REPO,ac.META,repo_type='dataset',revision=ac.REV,local_files_only=True))
    if ac.sha(p)!=ac.META_SHA: raise SystemExit('Metadata hash mismatch')
    print('Metadata and exclusion manifests: PASS | scanning cached TSV twice; no audio downloads',flush=True)
    r=scan(p,ids,clips,seen_ids,seen_clips)
    if r['metadata_rows']!=1844985: raise SystemExit('Unexpected row count')
    r.update(status='METADATA_TRIPLET_AUDIT_COMPLETE',metadata_sha256=ac.META_SHA,previous_selection_sha256=EXPECTED_SHA,historical_manifests=history,limitations=['Counts only; distinct normalized transcripts, strict labels and vote filter. Audio duration, integrity, actual speaker identity and pretraining overlap unverified.','Previously evaluated speakers are diagnostic only. No recordings selected or downloaded. Scottish fresh CV21 availability may be zero.'])
    out=a.ROOT/'results/miku_fresh_triplet_audit_v1'; out.mkdir(parents=True,exist_ok=True); dest=out/'report.json'
    ac.write_json(dest,r); print(json.dumps(r,indent=2)); print('Report:',dest)
if __name__=='__main__': main()
