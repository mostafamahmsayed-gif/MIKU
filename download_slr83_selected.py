"""MIKU SLR83 acquisition. No model inference. Run in accent_evaluation.
Requires existing httpx and soundfile. Source WAVs retained unchanged.
"""
import argparse, collections, concurrent.futures, hashlib, io, json, os, random, re, time, zipfile
from pathlib import Path, PurePosixPath
import httpx
import soundfile as sf

ROOT = Path('dataset_slr83_candidate')
INDEX = ROOT / 'line_index_all.csv'
OUT = ROOT / 'selected_1020_v1'
BASE = 'https://openslr.trmal.net/resources/83/'
GROUPS = {'scf': ('scottish_english_female.zip', 6, 180, 894),
          'scm': ('scottish_english_male.zip', 11, 330, 1649),
          'sof': ('southern_english_female.zip', 28, 180, 4161),
          'som': ('southern_english_male.zip', 29, 330, 4331)}
SEED = 42
MAX_WINDOW = 8 * 1024 * 1024
MAX_GAP = 16 * 1024


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def atomic_json(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + '.tmp')
    t.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(t, p)


def freeze(p, value):
    if p.exists():
        if json.loads(p.read_text(encoding='utf-8')) != value:
            raise RuntimeError(f'Frozen manifest changed: {p}; do not overwrite.')
    else: atomic_json(p, value)


def selection(index):
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    seen = set(); n = 0
    for line in index.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip(): continue
        sid, rid, text = [v.strip() for v in line.split(',', 2)]
        n += 1
        if rid in seen: raise RuntimeError(f'Duplicate recording ID: {rid}')
        seen.add(rid)
        g = rid.split('_')[0]
        if g not in GROUPS: continue
        if not re.fullmatch(r'[a-z]{3}_[0-9]+_[0-9]+', rid):
            raise RuntimeError(f'Unexpected recording ID: {rid}')
        sp = rid.rsplit('_', 1)[0]
        groups[g][sp].append(dict(recording_id=rid, speaker_id=sp, sentence_id=sid,
            transcript=text, group=g, accent='scottish' if g.startswith('sc') else 'english',
            gender='female' if g.endswith('f') else 'male', source_archive=GROUPS[g][0]))
    if n != 17877: raise RuntimeError(f'Unexpected index row count: {n}')
    rows=[]
    for g, (_, ns, target, nr) in GROUPS.items():
        d=groups[g]
        if len(d)!=ns or sum(map(len,d.values()))!=nr:
            raise RuntimeError(f'Unexpected speaker/recording counts for {g}')
        rng=random.Random(f'{SEED}:{g}')
        speakers=sorted(d); rng.shuffle(speakers)
        q,r=divmod(target,ns)
        for i,sp in enumerate(speakers):
            clips=sorted(d[sp],key=lambda x:x['recording_id']); rng.shuffle(clips)
            # Prefer distinct sentence IDs within a speaker; selection uses metadata only.
            unique=[]; used=set()
            for clip in clips:
                if clip['sentence_id'] not in used:
                    unique.append(clip); used.add(clip['sentence_id'])
            k=q+(i<r)
            if len(unique)<k: raise RuntimeError(f'Insufficient unique sentences: {sp}')
            rows.extend(unique[:k])
    return sorted(rows,key=lambda x:x['recording_id'])


class RemoteZip(io.RawIOBase):
    """Seekable range-backed reader. Never accept HTTP 200 archive payloads."""
    def __init__(self, url, client):
        self.url=url; self.client=client; self.pos=0; self.size=None; self.etag=None
        self.transferred=0; self.window_start=0; self.window=b''
        self.fetch(0,0)
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        if whence not in (0,1,2): raise ValueError('Invalid whence')
        pos=off if whence==0 else (self.pos if whence==1 else self.size)+off
        if pos<0: raise ValueError('Negative offset')
        self.pos=pos; return pos
    def fetch(self, start, end):
        if end<start: return b''
        headers={'Range':f'bytes={start}-{end}', 'Accept-Encoding':'identity'}
        if self.etag: headers['If-Match']=self.etag
        for attempt in range(5):
            try:
                with self.client.stream('GET',self.url,headers=headers) as res:
                    if res.status_code in (408,429,500,502,503,504):
                        raise httpx.HTTPStatusError('Transient HTTP error',request=res.request,response=res)
                    if res.status_code!=206:
                        raise RuntimeError(f'Range request rejected: HTTP {res.status_code}; {self.url}')
                    m=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',res.headers.get('Content-Range',''))
                    if not m or tuple(map(int,m.groups()[:2]))!=(start,end):
                        raise RuntimeError('Unexpected Content-Range')
                    size=int(m.group(3)); etag=res.headers.get('ETag')
                    if self.size is not None and (size!=self.size or etag!=self.etag):
                        raise RuntimeError('Remote archive changed during acquisition')
                    if not etag: raise RuntimeError('Archive has no ETag; cannot freeze identity')
                    if res.headers.get('Content-Encoding','identity')!='identity':
                        raise RuntimeError('Unexpected HTTP content encoding')
                    data=bytearray(); expected=end-start+1
                    for chunk in res.iter_raw():
                        self.transferred+=len(chunk); data.extend(chunk)
                        if len(data)>expected: raise RuntimeError('Range exceeded requested length')
                    if len(data)!=expected: raise httpx.ReadError('Truncated response')
                    self.size=size; self.etag=etag
                    return bytes(data)
            except (httpx.TransportError,httpx.HTTPStatusError):
                if attempt==4: raise
                time.sleep(2**attempt)
    def prefetch(self,start,end):
        self.window=self.fetch(start,end); self.window_start=start
    def read(self,n=-1):
        n=max(0,self.size-self.pos) if n is None or n<0 else max(0,min(n,self.size-self.pos))
        if not n: return b''
        start=self.pos; end=start+n
        if self.window_start<=start and end<=self.window_start+len(self.window):
            data=self.window[start-self.window_start:end-self.window_start]
        else: data=self.fetch(start,end-1)
        self.pos=end; return data


def inspect_archive(g, rows, z, remote):
    infos=collections.defaultdict(list)
    all_infos=sorted(z.infolist(),key=lambda i:i.header_offset)
    for i in all_infos:
        p=PurePosixPath(i.filename)
        if not i.is_dir() and p.suffix.lower()=='.wav': infos[p.stem].append(i)
    ends={i.header_offset:(all_infos[k+1].header_offset if k+1<len(all_infos) else z.start_dir)
          for k,i in enumerate(all_infos)}
    pairs=[]; entries=[]
    for row in rows:
        rid=row['recording_id']; matches=infos[rid]
        if len(matches)!=1: raise RuntimeError(f'{g}: expected one WAV for {rid}, found {len(matches)}')
        i=matches[0]; end=ends[i.header_offset]
        if end<=i.header_offset or end-i.header_offset>32*1024*1024:
            raise RuntimeError(f'Unexpected ZIP entry span: {i.filename}')
        pairs.append((i.header_offset,end,i,row))
        entries.append(dict(recording_id=rid, member=i.filename, crc32=f'{i.CRC:08x}',
                            compressed_bytes=i.compress_size, source_bytes=i.file_size))
    freeze(OUT/f'archive_{g}.json',dict(url=remote.url,size=remote.size,etag=remote.etag,entries=entries))
    return sorted(pairs,key=lambda p:p[0])


def windows(pairs):
    batch=[]; start=end=0
    for p in pairs:
        a,b=p[:2]
        if batch and (a-end>MAX_GAP or b-start>MAX_WINDOW):
            yield start,end,batch; batch=[]
        if not batch: start=a
        end=b; batch.append(p)
    if batch: yield start,end,batch


def existing(row,i):
    p=OUT/'source_wav'/f"{row['recording_id']}.wav"
    side=OUT/'receipts'/f"{row['recording_id']}.json"
    if not side.exists(): return None
    v=json.loads(side.read_text(encoding='utf-8'))
    if not p.exists() or v['source_sha256']!=sha(p) or v['member']!=i.filename or v['crc32']!=f'{i.CRC:08x}':
        raise RuntimeError(f'Existing receipt failed verification: {p}')
    return v


def acquire(g, rows, plan_only=False):
    url=BASE+GROUPS[g][0]
    with httpx.Client(follow_redirects=True,timeout=httpx.Timeout(90.0,connect=30.0)) as client:
        remote=RemoteZip(url,client)
        with zipfile.ZipFile(remote) as z:
            pairs=inspect_archive(g,rows,z,remote)
            result=[]; todo=[]
            for pair in pairs:
                v=existing(pair[3],pair[2])
                if v is None: todo.append(pair)
                else: result.append(v)
            compressed=sum(p[2].compress_size for p in todo)
            print(f'{g}: {len(pairs)} selected | {len(result)} already saved | remaining compressed audio {compressed/1e6:.1f} MB',flush=True)
            if plan_only: return dict(group=g,selected=len(pairs),remaining=len(todo),remaining_compressed_bytes=compressed,range_bytes=remote.transferred)
            n=0
            for start,end,batch in windows(todo):
                remote.prefetch(start,end-1)
                for _,_,i,row in batch:
                    data=z.read(i)  # zipfile verifies CRC
                    if len(data)!=i.file_size: raise RuntimeError('ZIP length mismatch')
                    info=sf.info(io.BytesIO(data))
                    if info.frames<=0 or info.samplerate<=0 or info.format not in ('WAV','WAVEX','RF64'):
                        raise RuntimeError(f'Invalid WAV: {i.filename}')
                    p=OUT/'source_wav'/f"{row['recording_id']}.wav"
                    p.parent.mkdir(parents=True,exist_ok=True)
                    t=p.with_suffix('.wav.tmp'); t.write_bytes(data); os.replace(t,p)
                    v=dict(row,member=i.filename,crc32=f'{i.CRC:08x}',source_sha256=hashlib.sha256(data).hexdigest(),
                           source_bytes=len(data),source_path=p.as_posix(),sample_rate=info.samplerate,
                           channels=info.channels,subtype=info.subtype,duration_seconds=info.frames/info.samplerate,
                           source_url=url,archive_etag=remote.etag)
                    atomic_json(OUT/'receipts'/f"{row['recording_id']}.json",v)
                    result.append(v); n+=1
                    if n==1 or n%25==0 or n==len(todo):
                        print(f'{g}: {len(result)}/{len(pairs)} saved | {remote.transferred/1e6:.1f} MB transferred this run',flush=True)
            return dict(group=g,selected=len(pairs),remaining=0,range_bytes=remote.transferred,records=result)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--workers',type=int,choices=range(1,5),default=4); p.add_argument('--plan-only',action='store_true'); a=p.parse_args()
    rows=selection(INDEX)
    OUT.mkdir(parents=True,exist_ok=True)
    freeze(OUT/'selection.json',dict(seed=SEED,index_sha256=sha(INDEX),rule='all speakers, fixed gender-matched counts, random unique sentence IDs per speaker, no predictions',
        source='OpenSLR 83; CC BY-SA 4.0; Demirsahin et al. 2020',rows=rows))
    print(f'Frozen selection: {len(rows)} recordings | {len(set(r["speaker_id"] for r in rows))} speaker IDs',flush=True)
    # Preflight all four central directories and freeze archive identities before any audio download.
    start=time.monotonic()
    def run(plan):
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as ex:
            futures=[ex.submit(acquire,g,[r for r in rows if r['group']==g],plan) for g in GROUPS]
            return [f.result() for f in futures]
    plan=run(True)
    print(f'Preflight PASS | remaining selected compressed audio {sum(x["remaining_compressed_bytes"] for x in plan)/1e6:.1f} MB',flush=True)
    if a.plan_only:
        print('Status: PLAN PASS (no audio downloaded)'); return
    out=run(False)
    records=sorted([r for g in out for r in g['records']],key=lambda r:r['recording_id'])
    assert len(records)==1020 and len({r['recording_id'] for r in records})==1020
    long=[r['recording_id'] for r in records if r['duration_seconds']>30]
    duplicate_hashes=len(records)-len({r['source_sha256'] for r in records})
    atomic_json(OUT/'acquisition_report.json',dict(records=records,source_wav_count=len(records),speakers=len({r['speaker_id'] for r in records}),
        bytes_transferred_this_run=sum(x['range_bytes'] for x in plan+out),elapsed_seconds=time.monotonic()-start,
        over_30_seconds=long,duplicate_source_hashes=duplicate_hashes,pretraining_overlap_verified=False,
        cross_corpus_speaker_overlap_verified=False,model_evaluated=False))
    print(f'Acquired {len(records)} source WAVs | over 30 seconds: {len(long)} | duplicate source hashes: {duplicate_hashes}')
    print('Report:',OUT/'acquisition_report.json')
    print('Status: ACQUISITION PASS (conversion and overlap verification still required)')

if __name__=='__main__': main()
