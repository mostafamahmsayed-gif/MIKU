"""MIKU Stage 35.2: freeze 60x12 train and 15x6 validation per accent.
Select from original development IDs only. No downloads in select mode.
Acquisition mode reuses the existing CV21 TAR stream and receipt implementation.
"""
import argparse, hashlib, json
from collections import Counter, defaultdict
from pathlib import Path
import acquire_cv21_3000 as ac

ROOT=Path(__file__).resolve().parent
CLASSES=('american','english','scottish')
DESIGN={'train':(60,12),'validation':(15,6)}
SEED=42

def require(ok,msg):
    if not ok: raise RuntimeError(msg)
def norm(s): return ' '.join((s or '').casefold().split())
def rank(*parts): return hashlib.sha256('|'.join(map(str,(SEED,*parts))).encode()).digest()
def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def validate_rows(rows, classes):
    groups=defaultdict(list); trips=defaultdict(list)
    for r in rows:
        c,s,cid=r['accent'],r['split'],r['source_client_id']; clip=r['source_clip']; rid=r['recording_id']
        require(c in classes and s in DESIGN and cid and norm(r['transcript']),'Invalid row')
        require(clip.endswith('.mp3') and '/' not in clip and '\\' not in clip,'Invalid clip')
        require(rid.startswith(c.upper()+'_') and rid.rsplit('_',1)[-1].isdigit(),'Invalid recording ID')
        require(r['source']==('cv26' if c=='scottish' else 'cv21'),'Invalid source')
        require(int(r['up_votes'])>=2 and int(r['down_votes'])==0,'Vote rule violated')
        groups[cid].append(r); trips[r['triplet_id']].append(r)
    for key in ('recording_id','source_clip'):
        require(len({r[key] for r in rows})==len(rows),'Duplicate '+key)
    counts=Counter()
    for rs in groups.values():
        c,s=rs[0]['accent'],rs[0]['split']; counts[c,s]+=1
        require(len({(r['accent'],r['split']) for r in rs})==1,'Speaker crosses accent/split')
        require(len(rs)==DESIGN[s][1] and len({norm(r['transcript']) for r in rs})==len(rs),'Wrong speaker clip count or repeated text')
    require(counts==Counter({(c,s):DESIGN[s][0] for c in classes for s in DESIGN}),'Incorrect speaker counts')
    for rs in trips.values():
        require(len(rs)==3 and len({r['source_client_id'] for r in rs})==1 and sorted(r['utterance_index'] for r in rs)==[1,2,3],'Invalid triplet')
    require(not ({norm(r['transcript']) for r in rows if r['split']=='train'} & {norm(r['transcript']) for r in rows if r['split']=='validation'}),'Sentence leakage between splits')

def load_remote(p):
    m=load(p)
    require((m['repository'],m['revision'],m['metadata_sha256'])==(ac.REPO,ac.REV,ac.META_SHA),'CV21 provenance mismatch')
    require(m['seed']==SEED and m['design']=={k:list(v) for k,v in DESIGN.items()},'Design mismatch')
    validate_rows(m['rows'],CLASSES[:2]); return m

def collect(paths, source, src, a, history,model,blocked,blocked_names,owner):
    labels=defaultdict(set); names=Counter(); n=0
    target={'scottish'} if source=='cv26' else {'american','english'}
    for p in paths:
        for r in a.read(p,'\t'):
            n+=1; cid=a.norm(r['client_id']); label=a.norm(r['accents']); clip=a.name(r['path'])
            if cid and cid not in blocked and label: labels[cid].add(a.LABELS.get(label,'OTHER:'+label))
            if clip: names[clip]+=1
    require(n==(20293 if source=='cv26' else 1844985),'Source row count mismatch')
    groups=defaultdict(dict)
    for p in paths:
        for r in a.read(p,'\t'):
            c=a.LABELS.get(a.norm(r['accents'])); cid=a.norm(r['client_id']); clip=a.name(r['path']); text=a.norm(r.get('sentence')); raw=r['path']
            if c not in target or not cid or cid in blocked or clip in blocked_names or labels[cid]!={c} or names[clip]!=1 or not text or not clip.endswith('.mp3') or '/' in raw or '\\' in raw: continue
            if clip in owner and owner[clip]!={(cid,c)}: continue
            role=a.role_for(cid,c,history,model,blocked)
            if role not in DESIGN: continue
            try: up,down=int(r['up_votes']),int(r['down_votes'])
            except (ValueError,TypeError,KeyError): continue
            if up<2 or down!=0: continue
            if source=='cv26' and not (src/'clips'/raw).is_file(): continue
            row=dict(accent=c,split=role,source=source,source_client_id=cid,source_clip=clip,source_filename=raw,sentence_id=r.get('sentence_id',''),transcript=r['sentence'],source_accent_label=r['accents'],age=r.get('age',''),gender=r.get('gender',''),up_votes=up,down_votes=down)
            k=(c,role,cid); score=rank('clip',cid,clip)
            old=groups[k].get(text)
            if old is None or score<old[0]: groups[k][text]=(score,row)
    print(source,'eligible original development speakers:',len(groups),flush=True)
    return groups

def choose(groups):
    rows=[]; counts={}; val_text=set(); used_ids=set(); used_clips=set(); serial=Counter()
    # Fix validation first, then exclude its transcripts from all training accents.
    for split in ('validation','train'):
        n,k=DESIGN[split]
        for c in CLASSES:
            pool=[]
            for (a,s,cid),texts in groups.items():
                if (a,s)!=(c,split) or cid in used_ids: continue
                choices=sorted((v for text,v in texts.items() if (split!='train' or text not in val_text) and v[1]['source_clip'] not in used_clips),key=lambda x:x[0])
                if len(choices)>=k: pool.append((rank('speaker',c,split,cid),cid,choices))
            counts[f'{c}_{split}']=len(pool)
            print(c,split,'eligible after constraints:',len(pool),'required:',n,flush=True)
            require(len(pool)>=n,'Insufficient eligible speakers after sentence separation; no selection written')
            selected=0
            for _,cid,choices in sorted(pool):
                choices=[v for v in choices if v[1]['source_clip'] not in used_clips]
                if len(choices)<k: continue
                selected+=1; used_ids.add(cid)
                for j,(_,r) in enumerate(choices[:k]):
                    r=dict(r); serial[c]+=1
                    r.update(recording_id=f'{c.upper()}_{serial[c]:04d}',triplet_id=f'{c}_{split}_{selected:03d}_{j//3+1:02d}',utterance_index=j%3+1)
                    rows.append(r); used_clips.add(r['source_clip'])
                    if split=='validation': val_text.add(norm(r['transcript']))
                if selected==n: break
            require(selected==n,'Insufficient speakers after cross-source filename exclusion; no selection written')
    validate_rows(rows,CLASSES); return rows,counts

def select(args):
    import audit_miku_merged_development as a
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    full=out/'selection.json'; remote=out/'cv21_selection.json'
    history,model,blocked,blocked_names,_,_,_,owner,provenance=a.history_load(ROOT)
    require(len(blocked)==4284,'Blocked ID count changed since completed audit')
    if full.exists() or remote.exists():
        require(full.exists() and remote.exists(),'Incomplete prior selection; inspect output directory before retrying')
        m=load(full); rm=load_remote(remote); validate_rows(m['rows'],CLASSES)
        require(m['history_sha256']==provenance and m['cv21_selection_sha256']==ac.sha(remote),'Frozen manifest provenance mismatch')
        require([r for r in m['rows'] if r['source']=='cv21']==rm['rows'],'Remote manifest mismatch')
        for r in m['rows']:
            require(a.role_for(r['source_client_id'],r['accent'],history,model,blocked)==r['split'] and r['source_clip'] not in blocked_names,'Invalid frozen speaker/clip')
        print('Existing selection preserved:',full,'SHA256:',ac.sha(full)); return
    if args.metadata: cv=args.metadata
    else:
        from huggingface_hub import hf_hub_download
        cv=Path(hf_hub_download(ac.REPO,ac.META,repo_type='dataset',revision=ac.REV,local_files_only=True))
    require(ac.sha(cv)==ac.META_SHA,'CV21 metadata hash mismatch')
    src=args.scottish_source; sc=[src/(s+'.tsv') for s in a.SC_HASH]
    for s,p in zip(a.SC_HASH,sc): require(ac.sha(p)==a.SC_HASH[s],'Scottish metadata hash mismatch: '+s)
    print('Historical and source metadata hashes: PASS | no network',flush=True)
    groups=collect(sc,'cv26',src,a,history,model,blocked,blocked_names,owner)
    groups.update(collect([cv],'cv21',src,a,history,model,blocked,blocked_names,owner))
    rows,counts=choose(groups)
    for r in rows:
        require(a.role_for(r['source_client_id'],r['accent'],history,model,blocked)==r['split'] and r['source_clip'] not in blocked_names,'Role or exclusion violation')
    rm=dict(repository=ac.REPO,revision=ac.REV,metadata_sha256=ac.META_SHA,seed=SEED,design=DESIGN,rows=[r for r in rows if r['source']=='cv21'])
    with remote.open('x',encoding='utf-8') as f: json.dump(rm,f,indent=2,ensure_ascii=False)
    load_remote(remote)
    m=dict(seed=SEED,design=DESIGN,history_sha256=provenance,cv21_selection_sha256=ac.sha(remote),cv21_metadata_sha256=ac.META_SHA,cv26_metadata_sha256=a.SC_HASH,blocked_ids=len(blocked),counts_after_constraints=counts,rows=rows,limitations=['Original development speakers only; no new-person independence established.','Normalized sentence strings disjoint between new train and validation; no guarantee of phonetic or semantic disjointness.','Existing development recordings may be reused; duration and audio integrity not checked.','CV21 audio acquisition pending; Scottish local existence checked only.'])
    with full.open('x',encoding='utf-8') as f: json.dump(m,f,indent=2,ensure_ascii=False)
    print(json.dumps(dict(status='MERGED_DEVELOPMENT_SELECTION_COMPLETE',source_clips=len(rows),speakers=len({r['source_client_id'] for r in rows}),triplets=len({r['triplet_id'] for r in rows}),cv21_to_acquire=len(rm['rows']),cv26_local=len(rows)-len(rm['rows']),speaker_overlap=0,normalized_sentence_overlap=0,counts_after_constraints=counts,selection_sha256=ac.sha(full),cv21_selection_sha256=ac.sha(remote)),indent=2))
    print('Frozen manifests:',full,remote,sep='\n')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=['select','acquire']); p.add_argument('--out',type=Path,default=ROOT/'dataset_miku_merged_development_v1'); p.add_argument('--metadata',type=Path); p.add_argument('--scottish-source',type=Path,default=Path.home()/'Downloads'/'1784535410774-cv26-scottish-english'); p.add_argument('--manifest',type=Path); p.add_argument('--archive-dir',type=Path,action='append',default=[]); p.add_argument('--stream',action='store_true'); args=p.parse_args()
    if args.stage=='select': select(args)
    else:
        require(args.manifest is not None,'Supply the frozen cv21_selection.json with --manifest')
        original=ac.load_manifest
        try: ac.load_manifest=load_remote; ac.acquire(args)
        finally: ac.load_manifest=original
if __name__=='__main__': main()
