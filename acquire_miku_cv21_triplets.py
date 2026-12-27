"""Select 300 unused CV21 speaker IDs per accent, three distinct transcripts each.
Selection uses cached metadata only. Acquisition optionally reuses the existing
acquire_cv21_3000.py streaming/receipt implementation with a triplet validator.
No inference or training. Run selection locally; acquisition may run on Colab.
"""
import argparse, csv, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import acquire_cv21_3000 as ac
ROOT=Path(__file__).resolve().parent
CLASSES=('american','english'); N=300; K=3; SEED=42
PRIOR='9a7b64ac6214630f5e8e0358f866e218c07a1ce156bcd94e78c9ba8435c5c3e2'

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def rank(*parts): return hashlib.sha256('|'.join(map(str,(SEED,*parts))).encode()).digest()
def norm(s): return ' '.join((s or '').casefold().split())
def load_triplets(p):
    m=json.loads(Path(p).read_text(encoding='utf-8'))
    require((m['repository'],m['revision'],m['metadata_sha256'])==(ac.REPO,ac.REV,ac.META_SHA),'Provenance mismatch')
    require(m['previous_selection_sha256']==PRIOR and m['seed']==SEED and m['speakers_per_accent']==N and m['clips_per_speaker']==K,'Protocol mismatch')
    rows=m['rows']; require(Counter(r['accent'] for r in rows)=={c:N*K for c in CLASSES},'Wrong accent counts')
    for key in ('source_clip','recording_id'):
        require(len({r[key] for r in rows})==len(rows),'Duplicate '+key)
    groups=defaultdict(list)
    for r in rows:
        c=r['accent']; cid=r['source_client_id']; name=r['source_clip']; rid=r['recording_id']
        require(cid and norm(r['transcript']) and name.endswith('.mp3') and '/' not in name and '\\' not in name,'Invalid source row')
        require(rid.startswith(c.upper()+'_') and rid.rsplit('_',1)[-1].isdigit(),'Invalid recording ID')
        groups[cid].append(r)
    require(len(groups)==2*N,'Wrong speaker count')
    require(Counter(rs[0]['accent'] for rs in groups.values())=={c:N for c in CLASSES},'Wrong speaker distribution')
    for rs in groups.values():
        require(len(rs)==K and len({r['accent'] for r in rs})==1 and len({norm(r['transcript']) for r in rs})==K,'Invalid triplet')
        require(len({r['triplet_id'] for r in rs})==1 and sorted(r['utterance_index'] for r in rs)==list(range(1,K+1)),'Wrong triplet ordering')
    require(len({rs[0]['triplet_id'] for rs in groups.values()})==2*N,'Duplicate triplet ID')
    return m

def scan(p, blocked_ids, blocked_clips, a):
    labels=defaultdict(set); names=Counter(); n=0
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            n+=1; cid=a.norm(r['client_id']); label=a.norm(r['accents']); c=a.LABELS.get(label); name=a.basename(r['path'])
            if cid and label and cid not in blocked_ids: labels[cid].add(c or 'OTHER:'+label)
            if name and c: names[name]+=1
    print('Pass 1: metadata label and clip-name index ready',flush=True)
    candidates={c:defaultdict(dict) for c in CLASSES}
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            c=a.LABELS.get(a.norm(r['accents'])); cid=a.norm(r['client_id']); name=a.basename(r['path']); text=a.norm(r['sentence'])
            if c not in CLASSES or not cid or cid in blocked_ids or name in blocked_clips or not name.endswith('.mp3') or not text or names[name]!=1 or labels[cid]!={c}: continue
            try: up,down=int(r['up_votes']),int(r['down_votes'])
            except (TypeError,ValueError): continue
            if up<2 or down!=0: continue
            score=rank('clip',cid,name); group=candidates[c][cid]
            if text in group and score>=group[text][0]: continue
            if text not in group and len(group)==K:
                worst=max(group,key=lambda t:group[t][0])
                if score>=group[worst][0]: continue
                del group[worst]
            group[text]=(score,dict(accent=c,source_client_id=cid,source_clip=name,sentence_id=r.get('sentence_id',''),transcript=r['sentence'],source_accent_label=r['accents'],age=r.get('age',''),gender=r.get('gender',''),up_votes=up,down_votes=down))
    rows=[]; counts={}
    for c in CLASSES:
        ids=sorted((cid for cid,g in candidates[c].items() if len(g)==K),key=lambda cid:rank('speaker',c,cid))
        counts[c]=len(ids); print(c,'eligible triplet speaker IDs:',len(ids),flush=True)
        require(len(ids)>=N,'Insufficient triplet speakers')
        for i,cid in enumerate(ids[:N],1):
            for j,(_,row) in enumerate(sorted(candidates[c][cid].values(),key=lambda x:x[0]),1):
                row.update(triplet_id=f'{c.upper()}_{i:04d}',utterance_index=j,recording_id=f'{c.upper()}_{(i-1)*K+j:04d}')
                rows.append(row)
    return rows,counts,n

def select(args):
    import audit_cv21_fresh_speakers_v2 as a
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True); dest=out/'selection.json'
    old_ids,old_clips,history=a.historical()
    prior=ROOT/'dataset_cv21_fresh_3000/selection.json'; require(ac.sha(prior)==PRIOR,'Previous selection hash mismatch')
    previous=ac.load_manifest(prior); require(previous['history']==history,'Historical manifests changed')
    ids=old_ids|{a.norm(r['source_client_id']) for r in previous['rows']}; clips=old_clips|{a.basename(r['source_clip']) for r in previous['rows']}
    if dest.exists():
        m=load_triplets(dest); require(m['history']==history,'Frozen history mismatch'); require(not ids & {r['source_client_id'] for r in m['rows']} and not clips & {r['source_clip'] for r in m['rows']},'Existing selection overlap'); print('Existing selection preserved:',dest,'SHA256:',ac.sha(dest)); return
    if args.metadata: p=args.metadata
    else:
        from huggingface_hub import hf_hub_download
        p=Path(hf_hub_download(ac.REPO,ac.META,repo_type='dataset',revision=ac.REV,local_files_only=True))
    require(ac.sha(p)==ac.META_SHA,'Metadata hash mismatch')
    print('Metadata and exclusion manifests: PASS | no audio downloads',flush=True)
    rows,counts,n=scan(p,ids,clips,a)
    require(n==1844985 and counts=={'american':5254,'english':380},'Counts differ from completed triplet audit; review required')
    require(not ids & {r['source_client_id'] for r in rows} and not clips & {r['source_clip'] for r in rows},'Historical overlap')
    m=dict(repository=ac.REPO,revision=ac.REV,metadata_sha256=ac.META_SHA,previous_selection_sha256=PRIOR,history=history,seed=SEED,speakers_per_accent=N,clips_per_speaker=K,eligible_speaker_counts=counts,selection_rule='Seeded SHA256 ranking of speaker IDs and three distinct normalized transcripts per speaker; strict labels and votes; no prediction or duration information used',rows=rows,duration_verified=False,pretraining_overlap_verified=False)
    with dest.open('x',encoding='utf-8') as f: json.dump(m,f,indent=2,ensure_ascii=False)
    load_triplets(dest)
    print('Selection: PASS | 600 speaker IDs | 1800 recordings | no audio downloaded',flush=True)
    print('Frozen selection:',dest,'SHA256:',ac.sha(dest),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=['select','acquire']); p.add_argument('--out',type=Path,default=ROOT/'dataset_cv21_fresh_triplets_1800'); p.add_argument('--metadata',type=Path); p.add_argument('--manifest',type=Path); p.add_argument('--archive-dir',type=Path,action='append',default=[]); p.add_argument('--stream',action='store_true'); args=p.parse_args()
    if args.stage=='select': select(args)
    else:
        # The existing acquisition routine only needs a validated manifest with rows,
        # repository constants, source clip names and unique recording IDs.
        # Swap its validator for this invocation, retaining receipt/stream logic.
        original=ac.load_manifest
        try:
            ac.load_manifest=load_triplets; ac.acquire(args)
        finally: ac.load_manifest=original
if __name__=='__main__': main()
