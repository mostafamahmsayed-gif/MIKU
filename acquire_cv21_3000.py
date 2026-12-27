"""MIKU: select 1500 American + 1500 England CV21 speakers, one clip each.
Select locally; acquire from local TARs first or stream explicitly authorized HF shards.
No model inference. No training. No previous datasets modified.
"""
import argparse, csv, hashlib, json, os, random, shutil, sys, tarfile, time
from collections import Counter, defaultdict
from pathlib import Path

REPO='mteb/common_voice_21_0'
REV='a6f490798cf4d9b03de3b7f5af83277e03c4d64b'
META='transcripts/en/validated.tsv'
META_SHA='d93245cd3140f944d7f74b29dc280397bcaac0a8d220d5056c5346c73be28bfe'
ROOT=Path(__file__).resolve().parent
CLASSES=('american','english')
N=1500
SEED=42

def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def write_json(p, v):
    p=Path(p); tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(v,indent=2,ensure_ascii=False),encoding='utf-8'); tmp.replace(p)

def select(args):
    # Reuse exactly the same history and label rules as the successful audit.
    import audit_cv21_fresh_speakers_v2 as audit
    from huggingface_hub import hf_hub_download
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    manifest=out/'selection.json'
    if manifest.exists():
        m=load_manifest(manifest); print('Existing frozen selection preserved:',manifest); return
    ids, clips, history=audit.historical()
    print(f'Historical manifests: PASS ({len(history)}); {len(ids)} IDs; {len(clips)} filenames',flush=True)
    p=Path(args.metadata) if args.metadata else Path(hf_hub_download(REPO,META,repo_type='dataset',revision=REV,token=True,local_files_only=True))
    if sha(p)!=META_SHA: raise SystemExit('Metadata hash mismatch; selection stopped.')
    labels=defaultdict(set); names=Counter(); n=0
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            n+=1; label=audit.norm(r['accents']); cid=audit.norm(r['client_id']); name=audit.basename(r['path']); c=audit.LABELS.get(label)
            if cid and label and cid not in ids: labels[cid].add(c or 'OTHER:'+label)
            if name and c: names[name]+=1
    if n!=1844985: raise SystemExit(f'Unexpected metadata row count: {n}')
    print('Pass 1: speaker labels and clip names indexed',flush=True)
    # Choose the minimum seeded hash per speaker: uniform deterministic clip selection.
    candidates={c:{} for c in CLASSES}; counts=Counter()
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f,delimiter='\t'):
            c=audit.LABELS.get(audit.norm(r['accents']))
            if c not in CLASSES: continue
            cid=audit.norm(r['client_id']); name=audit.basename(r['path'])
            if not cid or not name.endswith('.mp3') or not audit.norm(r.get('sentence')): continue
            if cid in ids or name in clips or names[name]!=1 or labels[cid]!={c}: continue
            try: up,down=int(r['up_votes']),int(r['down_votes'])
            except (ValueError,TypeError): continue
            if up<2 or down!=0: continue
            counts[c]+=1
            score=hashlib.sha256(f'{SEED}|clip|{cid}|{name}'.encode()).digest()
            prior=candidates[c].get(cid)
            if prior is None or score<prior[0]:
                candidates[c][cid]=(score,dict(accent=c,source_client_id=cid,source_clip=name,sentence_id=r.get('sentence_id',''),transcript=r['sentence'],source_accent_label=r['accents'],age=r.get('age',''),gender=r.get('gender',''),up_votes=up,down_votes=down))
    rows=[]
    for c in CLASSES:
        speakers=sorted(candidates[c],key=lambda cid:hashlib.sha256(f'{SEED}|speaker|{c}|{cid}'.encode()).digest())
        print(c, 'eligible clips:',counts[c], '| speaker IDs:',len(speakers),flush=True)
        if len(speakers)<N: raise SystemExit('Insufficient distinct eligible IDs; no selection saved.')
        for i,cid in enumerate(speakers[:N],1):
            row=candidates[c][cid][1]; row['recording_id']=f'{c.upper()}_{i:04d}'; rows.append(row)
    m=dict(repository=REPO,revision=REV,metadata_sha256=META_SHA,seed=SEED,selection_rule='one deterministic randomly ranked eligible clip per speaker; 1500 ranked distinct IDs per accent; no predictions',history=history,rows=rows,pretraining_overlap_verified=False,duration_verified=False)
    # create only; no overwrite of frozen selections
    with manifest.open('x',encoding='utf-8') as f: json.dump(m,f,indent=2,ensure_ascii=False)
    load_manifest(manifest)
    print('Selection: PASS | 3000 recordings | 3000 distinct IDs | audio not downloaded',flush=True)
    print('Frozen selection:',manifest,'SHA256:',sha(manifest),flush=True)

def load_manifest(p):
    m=json.loads(Path(p).read_text(encoding='utf-8'))
    if (m.get('repository'),m.get('revision'),m.get('metadata_sha256'))!=(REPO,REV,META_SHA): raise SystemExit('Selection provenance mismatch')
    rows=m['rows']; assert len(rows)==2*N and Counter(r['accent'] for r in rows)=={c:N for c in CLASSES}
    for key in ('source_client_id','source_clip','recording_id'): assert len({r[key] for r in rows})==len(rows),key
    for r in rows:
        assert r['source_clip']==Path(r['source_clip']).name and r['source_clip'].endswith('.mp3') and '/' not in r['source_clip'] and '\\' not in r['source_clip']
        assert r['recording_id'].startswith(r['accent'].upper()+'_') and r['recording_id'].rsplit('_',1)[-1].isdigit()
    return m

class StreamReader:
    def __init__(self, response): self.it=response.iter_raw(chunk_size=1024*1024); self.buf=bytearray(); self.bytes=0
    def read(self,n):
        while len(self.buf)<n:
            try: b=next(self.it)
            except StopIteration: break
            self.bytes+=len(b); self.buf.extend(b)
        b=bytes(self.buf[:n]); del self.buf[:n]; return b

def acquire(args):
    from huggingface_hub import HfApi, get_token, hf_hub_url, try_to_load_from_cache
    out=args.out.resolve(); mp3=out/'mp3'; receipts=out/'receipts'; mp3.mkdir(parents=True,exist_ok=True); receipts.mkdir(exist_ok=True)
    manifest=args.manifest.resolve() if args.manifest else out/'selection.json'
    m=load_manifest(manifest); sig=sha(manifest); rows=m['rows']; missing={r['source_clip']:r for r in rows}; seen=set()
    for r in rows:
        dst=mp3/(r['recording_id']+'.mp3'); rp=receipts/(r['recording_id']+'.json')
        if rp.exists():
            rec=json.loads(rp.read_text(encoding='utf-8'))
            if rec['selection_sha256']!=sig or rec['source_clip']!=r['source_clip'] or not dst.is_file() or sha(dst)!=rec['source_mp3_sha256']: raise SystemExit(f'Receipt mismatch: {rp}')
            if rec['source_mp3_sha256'] in seen: raise SystemExit('Duplicate MP3 hash in completed receipts')
            seen.add(rec['source_mp3_sha256']); missing.pop(r['source_clip'])
    print('Verified completed:',len(rows)-len(missing),'| remaining:',len(missing),flush=True)
    progress=out/'completed_archives.json'
    done=json.loads(progress.read_text(encoding='utf-8')) if progress.exists() else {'selection_sha256':sig,'archives':[]}
    if done['selection_sha256']!=sig: raise SystemExit('Archive progress belongs to another selection')
    if not missing: print('All selected MP3s already verified'); return
    api=HfApi(); entries=api.list_repo_files(REPO,repo_type='dataset',revision=REV,token=True)
    archives=sorted(p for p in entries if p.startswith('audio/en/validated/') and p.endswith('.tar'))
    if not archives: raise SystemExit('No validated English TAR shards found')
    sizes={e.path:e.size for e in api.get_paths_info(REPO,paths=archives,repo_type='dataset',revision=REV,token=True)}
    if set(sizes)!=set(archives) or any(not sizes[p] for p in archives): raise SystemExit('Could not verify archive sizes')
    local={}
    for name in archives:
        cached=try_to_load_from_cache(REPO,name,revision=REV,repo_type='dataset')
        choices=[Path(cached)] if isinstance(cached,str) else []
        for root in args.archive_dir: choices.extend((root/name,root/Path(name).name))
        for p in choices:
            if p.is_file() and p.stat().st_size==sizes[name]: local[name]=p; break
    remaining=[p for p in archives if p not in done['archives']]
    print('Validated TAR shards:',len(archives),'| available locally:',len(local),'| not yet scanned:',len(remaining),flush=True)
    print('Upper bound for uncached remaining shards: %.2f GB'%(sum(sizes[p] for p in remaining if p not in local)/1e9),flush=True)
    if not args.stream: remaining=[p for p in remaining if p in local]
    else: remaining.sort(key=lambda p:p not in local)
    def scan(f, name):
        found=0
        with tarfile.open(fileobj=f,mode='r|',bufsize=1024*1024) as tar:
            for member in tar:
                clip=member.name.replace('\\','/').rsplit('/',1)[-1].casefold()
                if not member.isfile() or clip not in missing: continue
                if not 0<member.size<=20*1024*1024: raise RuntimeError(f'Unexpected MP3 size for {clip}')
                row=missing[clip]; data=tar.extractfile(member).read(); h=hashlib.sha256(data).hexdigest()
                if len(data)!=member.size or h in seen: raise RuntimeError(f'Bad length or duplicate MP3: {clip}')
                dst=mp3/(row['recording_id']+'.mp3'); temp=dst.with_suffix('.tmp'); temp.write_bytes(data); temp.replace(dst)
                write_json(receipts/(row['recording_id']+'.json'),dict(selection_sha256=sig,source_clip=clip,source_archive=name,archive_member=member.name,source_mp3_sha256=h,bytes=len(data)))
                seen.add(h); missing.pop(clip); found+=1
                if len(missing)%100==0: print('Retrieved:',len(rows)-len(missing),'/',len(rows),flush=True)
                if not missing: break
        return found
    start=time.monotonic()
    for i,name in enumerate(remaining,1):
        if not missing: break
        print(f'Archive {i}/{len(remaining)}: {name} | '+('local' if name in local else 'remote stream'),flush=True)
        if name in local:
            with local[name].open('rb') as f: found=scan(f,name)
        else:
            import httpx
            token=get_token()
            if not token: raise SystemExit('HF token unavailable. Authenticate locally/Colab first.')
            # httpx strips authorization on cross-origin redirects; signed storage URLs stay private.
            with httpx.Client(follow_redirects=True,timeout=httpx.Timeout(90,connect=30)) as client:
                with client.stream('GET',hf_hub_url(REPO,name,repo_type='dataset',revision=REV),headers={'Authorization':'Bearer '+token,'Accept-Encoding':'identity'}) as response:
                    if response.status_code!=200: raise SystemExit(f'Archive HTTP {response.status_code}; no access bypass attempted')
                    if response.headers.get('Content-Encoding','identity')!='identity': raise SystemExit('Unexpected compressed HTTP encoding')
                    f=StreamReader(response); found=scan(f,name)
        done['archives'].append(name); write_json(progress,done)
        print('Found:',found,'| retrieved:',len(rows)-len(missing),'| elapsed:',round(time.monotonic()-start,1),'s',flush=True)
    write_json(out/'acquisition_report.json',dict(selection_sha256=sig,selected=len(rows),retrieved=len(rows)-len(missing),missing=len(missing),status='MP3 ACQUISITION COMPLETE' if not missing else 'PARTIAL',duration_verified=False,pcm_overlap_verified=False,pretraining_overlap_verified=False,model_evaluated=False))
    print('Status:', 'MP3 ACQUISITION COMPLETE' if not missing else 'PARTIAL (selection preserved; rerun to resume)', '| remaining:',len(missing),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('stage',choices=['select','acquire']); ap.add_argument('--out',type=Path,default=ROOT/'dataset_cv21_fresh_3000'); ap.add_argument('--metadata',type=Path); ap.add_argument('--manifest',type=Path); ap.add_argument('--archive-dir',type=Path,action='append',default=[]); ap.add_argument('--stream',action='store_true',help='Explicitly allow remote full TAR streaming; may consume tens of GB')
    a=ap.parse_args(); select(a) if a.stage=='select' else acquire(a)
