"""Download selected safetensors ranges only; never fall back to a full GET."""
import json, struct, re, hashlib, os
from pathlib import Path
import requests
from huggingface_hub import HfApi, get_token, hf_hub_url, hf_hub_download

REPO = 'mavleo96/whisper-accent-small.en-accent-head-only'
OUT = Path('models/whisper_accent_selective')
TOKEN = get_token()
if not TOKEN:
    raise SystemExit('Run huggingface-cli login first.')
REV = HfApi(token=TOKEN).model_info(REPO).sha
URL = hf_hub_url(REPO, 'model.safetensors', revision=REV)
SESSION = requests.Session()
TOTAL = None

def fetch(start, end):
    global TOTAL
    with SESSION.get(URL, headers={'Authorization': 'Bearer '+TOKEN, 'Range': f'bytes={start}-{end}', 'Accept-Encoding':'identity'}, stream=True, timeout=(30,120)) as r:
        if r.status_code != 206:
            raise RuntimeError(f'Server returned HTTP {r.status_code}, not 206. Stopped without reading full response.')
        m = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', r.headers.get('Content-Range',''))
        if not m or tuple(map(int,m.groups()[:2])) != (start,end):
            raise RuntimeError('Server did not honor exact byte range.')
        total = int(m.group(3))
        if TOTAL is not None and TOTAL != total: raise RuntimeError('Remote size changed')
        TOTAL = total
        if r.headers.get('Content-Encoding','identity') != 'identity': raise RuntimeError('Unexpected content encoding')
        data = r.raw.read(end-start+1)
        if len(data) != end-start+1: raise RuntimeError('Incomplete range')
        return data

n = struct.unpack('<Q',fetch(0,7))[0]
if not 2 <= n <= 16*1024*1024: raise RuntimeError('Invalid header size')
header = json.loads(fetch(8,7+n))
base = 8+n
items = {k:v for k,v in header.items() if k!='__metadata__'}
# Retain all non-decoder tensors, including custom layer fusion, pooling and classifier.
# Only drop unmistakably decoder-related parameters and LM output projection.
def excluded(k):
    p=k.lower().split('.')
    return 'decoder' in p or 'proj_out' in p or 'lm_head' in p
keep = {k:v for k,v in items.items() if not excluded(k)}
if not any('encoder' in k.split('.') for k in keep): raise RuntimeError('Encoder naming not recognized; inspect header.')
if not any('accent' in k.lower() for k in keep): raise RuntimeError('Accent tensors not recognized; inspect header.')
ordered = sorted(keep.items(),key=lambda kv: kv[1]['data_offsets'][0])
size=0; new={}
for k,v in ordered:
    a,b=v['data_offsets']
    if not 0<=a<=b<=TOTAL-base: raise RuntimeError('Invalid offsets')
    new[k]={**v,'data_offsets':[size,size+b-a]}; size+=b-a
print(f'Revision: {REV}\nRemote checkpoint: {TOTAL/1e6:.2f} MB\nSelected tensors: {len(keep)}/{len(items)}\nSelected payload: {size/1e6:.2f} MB',flush=True)
OUT.mkdir(parents=True,exist_ok=True)
(OUT/'tensor_inventory.json').write_text(json.dumps({'revision':REV,'selected':list(keep),'excluded':[k for k in items if excluded(k)],'original_bytes':TOTAL,'selected_bytes':size},indent=2),encoding='utf-8')
if size>450_000_000 or size>=TOTAL: raise RuntimeError('Selected weights exceed 450 MB safety cap; inspect tensor_inventory.json. No weight payload downloaded.')
if input('Download selected payload only? [y/N] ').strip().lower()!='y': raise SystemExit('Cancelled.')
new['__metadata__']={'format':'pt'}
h=json.dumps(new,separators=(',',':')).encode(); h+=b' '*((-len(h))%8)
target=OUT/'encoder_accent.safetensors'; tmp=target.with_suffix('.part')
# Coalesce adjacent tensor ranges; never bridge excluded bytes.
ranges=[]
for k,v in ordered:
    a,b=v['data_offsets']
    if a==b: continue
    if ranges and ranges[-1][1]==a: ranges[-1]=(ranges[-1][0],b)
    else: ranges.append((a,b))
written=0
try:
    with tmp.open('wb') as f:
        f.write(struct.pack('<Q',len(h))); f.write(h)
        for a,b in ranges:
            for pos in range(a,b,8*1024*1024):
                end=min(b,pos+8*1024*1024)
                f.write(fetch(base+pos,base+end-1)); written+=end-pos
                print(f'{written/1e6:.1f}/{size/1e6:.1f} MB',flush=True)
    if written!=size: raise RuntimeError('Payload length mismatch')
    from safetensors import safe_open
    with safe_open(str(tmp),framework='pt',device='cpu') as f:
        if set(f.keys())!=set(keep): raise RuntimeError('Rebuilt tensor names mismatch')
    os.replace(tmp,target)
except BaseException:
    tmp.unlink(missing_ok=True)
    raise
for name in ('config.json','processor_config.json','preprocessor_config.json'):
    try: hf_hub_download(REPO,name,revision=REV,token=TOKEN,local_dir=str(OUT))
    except Exception as e: print(f'{name}: {type(e).__name__} (check repository)')
with target.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
print('Saved:',target,'\nSHA256:',digest,'\nSize:',target.stat().st_size,'bytes\nStatus: DOWNLOAD PASS (inference not yet verified)')
