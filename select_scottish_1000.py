import csv, random, collections, json
from pathlib import Path
ROOT=Path.cwd(); SRC=Path.home()/'Downloads'/'1784535410774-cv26-scottish-english'
OUT=ROOT/'dataset_scottish_1000'; rng=random.Random(42)
def read(p, sep=','):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f,delimiter=sep))
rows={s:read(SRC/(s+'.tsv'),'\t') for s in ('train','dev','test')}
ids={s:{r['client_id'] for r in v} for s,v in rows.items()}
for a,b in [('train','dev'),('train','test'),('dev','test')]:
    assert not ids[a]&ids[b], f'Original speaker overlap: {a}, {b}'
old=read(ROOT/'dataset_4047'/'metadata_4047.csv')
ind=read(ROOT/'dataset_independent_test_600'/'verified_metadata.csv')
blocked={r['source_client_id'] for r in old+ind}
blocked_clips={Path(r['source_clip']).name for r in old+ind}
groups={s:collections.defaultdict(list) for s in rows}
seen=set()
for s, rr in rows.items():
    for r in rr:
        cid=r['client_id']; name=r['path']; p=SRC/'clips'/name
        if not cid or cid in blocked or Path(name).name in blocked_clips or name in seen or r['accents']!='Scottish English' or not p.is_file(): continue
        seen.add(name); groups[s][cid].append(r)
# Preserve all eligible original test speakers; supplement development with training speakers.
train=groups['train']; dev=groups['dev']; test=groups['test']
for g in (train,dev,test):
    for v in g.values(): rng.shuffle(v)
need=max(0,25-len(dev)); candidates=list(train); rng.shuffle(candidates)
# Prefer speakers with enough recordings for validation; retain at least 100 training IDs.
for cid in sorted(candidates,key=lambda c: len(train[c])<6)[:need]:
    dev[cid]=train.pop(cid)
def pick(g,n,split):
    speakers=list(g); rng.shuffle(speakers); q={c:list(g[c]) for c in speakers}; out=[]
    while len(out)<n:
        progress=False
        for c in speakers:
            if q[c] and len(out)<n:
                r=q[c].pop(); progress=True
                out.append(dict(source_client_id=c,source_clip=r['path'],sentence_id=r['sentence_id'],transcript=r['sentence'],accent='scottish',source_accent_label=r['accents'],split=split,source_mp3_path=str(SRC/'clips'/r['path'])))
        if not progress: raise RuntimeError(f'Insufficient eligible recordings for {split}: {len(out)} / {n}')
    return out
selected=pick(train,700,'train')+pick(dev,150,'validation')+pick(test,150,'test')
assert len({r['source_clip'] for r in selected})==1000
report={}
for s in ('train','validation','test'):
    rr=[r for r in selected if r['split']==s]; counts=collections.Counter(r['source_client_id'] for r in rr)
    report[s]={'recordings':len(rr),'speaker_ids':len(counts),'max_clips_per_speaker':max(counts.values())}
for a,b in [('train','validation'),('train','test'),('validation','test')]:
    assert not {r['source_client_id'] for r in selected if r['split']==a}&{r['source_client_id'] for r in selected if r['split']==b}
OUT.mkdir(exist_ok=True)
with (OUT/'selected_metadata.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(selected[0]));w.writeheader();w.writerows(selected)
report['status']='PASS'; report['pretraining_overlap_verified']=False; report['audio_conversion_completed']=False
(OUT/'selection_report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2));print('Metadata:',OUT/'selected_metadata.csv')
