"""Read-only diagnostics of existing MIKU evaluation; separate output, never tune.
Usage: python investigate_miku_whisper.py audit
       python investigate_miku_whisper.py compare --threads 12
Optional --full for a prechosen 4020-recording comparison instead of fixed 998 sample.
"""
import argparse, csv, hashlib, json, math, os, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import evaluate_miku_fresh_4020 as e
ROOT=e.ROOT
OUT=ROOT/'results/miku_whisper_failure_diagnostics_v1'
META=ROOT/'dataset_whisper_2999/metadata.csv'
CLASSES=e.LABELS
GROUPS=tuple(e.EXPECTED)

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def read(p): return e.readcsv(p)
def sha(p): return e.sha(p)
def js(p): return e.js(p)
def json_native(x):
    # Convert NumPy scalars and arrays recursively; retain strict JSON validation.
    if isinstance(x, np.ndarray):
        return json_native(x.tolist())
    if isinstance(x, np.generic):
        return json_native(x.item())
    if isinstance(x, dict):
        return {k: json_native(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_native(v) for v in x]
    return x

def save(p,x): e.save(p,json_native(x))
def stats(v):
    a=np.asarray(v,dtype=float); a=a[np.isfinite(a)]
    if not len(a): return {'n':0}
    return dict(n=len(a),min=float(a.min()),q25=float(np.quantile(a,.25)),median=float(np.median(a)),q75=float(np.quantile(a,.75)),max=float(a.max()),mean=float(a.mean()))
def num(r,k):
    try: return float(r[k])
    except (ValueError,KeyError,TypeError): return float('nan')
def textkey(s): return ' '.join(''.join(c if c.isalnum() else ' ' for c in s.casefold()).split())
def prob(r): return np.array([float(r['prob_'+c]) for c in CLASSES])
def cm(rows,field='prediction'):
    a=np.zeros((3,3),int)
    for r in rows: a[CLASSES.index(r['truth']),CLASSES.index(r[field])]+=1
    return a.tolist()
def acc(rows,field='prediction'):
    return sum(r['truth']==r[field] for r in rows)/len(rows) if rows else None
def get_data():
    p=e.DATA/'candidate_metadata.csv'; f=e.OUT/'frozen_protocol.json'; pred=e.OUT/'predictions.csv'; report=e.OUT/'report.json'
    need(sha(p)==e.MANIFEST_HASH,'Candidate manifest changed')
    fr=js(f); rep=js(report)
    need(rep['status']=='EVALUATION_COMPLETE' and rep['recordings_evaluated']==4020 and sha(f)==rep['frozen_protocol_sha256'],'Incomplete/mismatched evaluation')
    need(fr['manifest_sha256']==e.MANIFEST_HASH and fr['head_sha256']==e.HEAD_HASH and fr['encoder_sha256']==e.ENCODER_HASH,'Wrong model or manifest')
    need(sha(META)==fr['training_signature']['metadata'],'Training metadata changed')
    rows=read(p); rr=read(pred); by={r['recording_id']:r for r in rr}
    need(len(rows)==len(rr)==len(by)==4020,'Prediction count mismatch')
    result=[]
    for i,x in enumerate(rows):
        r=by[x['recording_id']]; a=prob(r)
        need(int(r['index'])==i and all(r[k]==x[k] for k in ('dataset','speaker_id','wav_sha256')) and r['truth']==x['accent'],'Prediction row mismatch')
        need(np.isfinite(a).all() and (a>=0).all() and abs(a.sum()-1)<1e-5 and CLASSES[a.argmax()]==r['prediction'],'Invalid saved probabilities')
        result.append(dict(x,**{k:r[k] for k in ('truth','prediction','prob_american','prob_english','prob_scottish')}))
    for d in ('cv21','slr83'):
        need(cm([r for r in result if r['dataset']==d])==rep['experiments'][d]['confusion_matrix'],'Confusion reproduction failed')
    need(Counter((r['dataset'],r['accent']) for r in result)==e.EXPECTED,'Unexpected group sizes')
    return result,dict(manifest=sha(p),predictions=sha(pred),protocol=sha(f),training_metadata=sha(META))
def subset(rows,d,c): return [r for r in rows if (r['dataset'],r['accent'])==(d,c)]
def subgroup(rows):
    n=len(rows); errors=[r for r in rows if r['prediction']!=r['truth']]
    return dict(n=n,speakers=len({r['speaker_id'] for r in rows}),correct=n-len(errors),recall=acc(rows),predicted=dict(Counter(r['prediction'] for r in rows)),mean_max_probability=float(np.mean([prob(r).max() for r in rows])) if n else None,mean_scottish_probability=float(np.mean([prob(r)[2] for r in rows])) if n else None)
def bucket(v,edges):
    if not math.isfinite(v): return 'unknown'
    for lo,hi in zip(edges[:-1],edges[1:]):
        if lo<=v<hi: return f'{lo:g} to {hi:g}'
    return 'outside'
def audit(rows,signature):
    import soundfile as sf
    hist=read(META); dev=[r for r in hist if r['split'] in ('train','validation')]
    need(len(dev)==2444,'Wrong development size')
    train=[r for r in dev if r['split']=='train']; train_text={textkey(r['transcript']) for r in train if r['transcript'].strip()}
    # No historical test audio is opened. The prepared candidate quality metrics already exist.
    for i,r in enumerate(dev,1):
        p=Path(r['audio_path']); p=p if p.is_absolute() else ROOT/p
        need(sha(p)==r['wav_sha256'],'Changed development WAV: '+str(p))
        x,sr=sf.read(p,dtype='float32'); need(sr==16000 and x.ndim==1 and 0<len(x)<=480000 and np.isfinite(x).all(),'Invalid development WAV')
        rms=float(np.sqrt(np.mean(x.astype(np.float64)**2))); peak=float(np.max(np.abs(x)))
        r.update(duration_seconds=len(x)/sr,rms_dbfs=20*math.log10(rms) if rms else float('nan'),peak_dbfs=20*math.log10(peak) if peak else float('nan'),near_clipping_fraction=float(np.mean(np.abs(x)>=(32760/32768))))
        if i%500==0: print(f'Development audio audit: {i}/2444',flush=True)
    def profile(a,sp):
        counts=Counter(r[sp] for r in a); txt=[textkey(r['transcript']) for r in a]
        return dict(recordings=len(a),speakers=len(counts),clips_per_speaker=stats(list(counts.values())),unique_nonempty_sentences=len(set(txt)-{''}),duration_seconds=stats([num(r,'duration_seconds') for r in a]),rms_dbfs=stats([num(r,'rms_dbfs') for r in a]),peak_dbfs=stats([num(r,'peak_dbfs') for r in a]),near_clipping_fraction=stats([num(r,'near_clipping_fraction') for r in a]),words=stats([len(t.split()) for t in txt]),fraction_sentence_seen_in_training=sum(t in train_text for t in txt)/len(txt) if txt else None)
    profiles={f'{s}/{c}':profile([r for r in dev if r['split']==s and r['accent']==c],'source_client_id') for s in ('train','validation') for c in CLASSES}
    # Gender/age are not preserved by the combined training manifest. Recover when present in source manifests, without guessing.
    sources=[ROOT/'dataset_4047_701515/metadata_4047_701515.csv',ROOT/'dataset_scottish_1000/selected_metadata.csv']
    source_rows={}
    for p in sources:
        if p.exists():
            for r in read(p):
                if r.get('source_clip'): source_rows[(r.get('source_client_id'),r['source_clip'])]=r
    for s in ('train','validation'):
        for c in CLASSES:
            a=[r for r in dev if r['split']==s and r['accent']==c]; z=profiles[f'{s}/{c}']
            for col in ('gender','age','source_accent_label'):
                z[col]=dict(Counter((source_rows.get((r['source_client_id'],r['source_clip']),{}).get(col) or 'unknown') for r in a))
    groups={}; speaker_rows=[]; strata=[]
    for d,c in GROUPS:
        key=f'{d}/{c}'; a=subset(rows,d,c); g=groups[key]=dict(profile=profile(a,'speaker_id'),predictions=subgroup(a))
        correct=[r for r in a if r['prediction']==c]; wrong=[r for r in a if r['prediction']!=c]; scwrong=[r for r in wrong if r['prediction']=='scottish']
        g['confidence']={name:stats([prob(r).max() for r in z]) for name,z in [('correct',correct),('incorrect',wrong),('false_scottish',scwrong)]}
        g['wrong_scottish_probability']=stats([prob(r)[2] for r in scwrong]); g['high_confidence_errors_ge_0_9']=sum(prob(r).max()>=.9 for r in wrong)
        g['quality_profiles_correct_incorrect']={name:{k:stats([num(r,k) for r in z]) for k in ('duration_seconds','rms_dbfs','peak_dbfs','near_clipping_fraction')} for name,z in [('correct',correct),('incorrect',wrong)]}
        g['confidence_bands']={}
        for low,high in [(0,.5),(.5,.7),(.7,.8),(.8,.9),(.9,1.000001)]:
            z=[r for r in a if low<=prob(r).max()<high]; g['confidence_bands'][f'{low:g}-{min(high,1):g}']=subgroup(z)
        sp=defaultdict(list)
        for r in a: sp[r['speaker_id']].append(r)
        for sid,z in sp.items(): speaker_rows.append(dict(dataset=d,accent=c,speaker_id=sid,n=len(z),correct=sum(r['prediction']==c for r in z),recall=acc(z)))
        g['speaker_recall_distribution']=stats([acc(z) for z in sp.values()]); g['speakers_recall_ge_0_8']=sum(acc(z)>=.8 for z in sp.values())
        funcs={'duration_seconds':lambda r:bucket(num(r,'duration_seconds'),[0,2,4,6,8,12,30.00001]),'rms_dbfs':lambda r:bucket(num(r,'rms_dbfs'),[-np.inf,-45,-35,-25,-15,0.00001]),'peak_dbfs':lambda r:bucket(num(r,'peak_dbfs'),[-np.inf,-30,-15,-6,-1,0.00001]),'near_clipping':lambda r:'positive' if num(r,'near_clipping_fraction')>0 else 'zero', 'quality_warning':lambda r:'warning' if json.loads(r['quality_warnings']) else 'clear','gender':lambda r:r.get('gender') or 'unknown','sentence_seen_in_train':lambda r:'seen' if textkey(r['transcript']) in train_text else 'unseen','word_count':lambda r:bucket(len(textkey(r['transcript']).split()),[0,5,10,15,20,np.inf])}
        for field,fn in funcs.items():
            bins=defaultdict(list)
            for r in a: bins[fn(r)].append(r)
            for label,z in sorted(bins.items()):
                info=subgroup(z); strata.append(dict(dataset=d,accent=c,variable=field,bin=label,n=info['n'],speakers=info['speakers'],correct=info['correct'],recall=info['recall'],predicted_scottish=info['predicted'].get('scottish',0),small_speaker_count=info['speakers']<20))
        print(f'{key}: recall={acc(a):.4f} | false Scottish={len(scwrong)} | speaker recall median={g["speaker_recall_distribution"]["median"]:.3f}',flush=True)
    report=dict(status='AUDIT_COMPLETE',source_signature=signature,training_profiles=profiles,evaluation_groups=groups,limitations=['Descriptive associations, not causal effects.','RMS and peak measure amplitude, not background noise or SNR.','Gender/age missing when source manifest does not preserve them.','Speaker IDs are proxies; cross-corpus identity/pretraining overlap unknown.','Small subgroups and multiple comparisons are exploratory.','No model tuning, no inference, no removal.'])
    save(OUT/'audit_report.json',report); e.writecsv(OUT/'stratified_accuracy.csv',strata); e.writecsv(OUT/'speaker_accuracy.csv',speaker_rows)
    print('Audit reports:',OUT,flush=True)

def ranking(r): return hashlib.sha256(('miku-diagnostic-v1-seed42:'+r['recording_id']).encode()).hexdigest()
def select(rows,full):
    if full: return rows
    selected=[]
    for d,c in GROUPS:
        a=subset(rows,d,c)
        if d=='cv21': selected+=sorted(a,key=ranking)[:300]
        else:
            sp=defaultdict(list)
            for r in a: sp[r['speaker_id']].append(r)
            cap=10 if c=='scottish' else 4
            need(all(len(v)>=cap for v in sp.values()),'Insufficient records for fixed sample')
            for k in sorted(sp): selected+=sorted(sp[k],key=ranking)[:cap]
    need(len(selected)==998,'Wrong comparison sample size')
    return selected

def compare(rows,signature,threads,full):
    import finetune_whisper_cached as m
    import transformers
    from torch import nn
    m.torch.set_num_threads(threads)
    dev,model,cfg,sig=m.setup(); need(m.EXPECTED==e.ENCODER_HASH,'Wrong encoder')
    need(sha(e.HEAD)==e.HEAD_HASH,'Wrong epoch7 checkpoint')
    cp=m.torch.load(e.HEAD,map_location='cpu',weights_only=True); need(cp['signature']['cache']==sig and cp['validation']['epoch']==7,'Wrong checkpoint signature')
    need([cfg['accent_to_id'][c] for c in CLASSES]==[1,0,2],'Original label mapping mismatch')
    original=model.accent_classifier
    # Optional cached validation comparison is independent of the already evaluated 4020.
    import copy
    ft=copy.deepcopy(original); ft.classifier=nn.Linear(cfg['accent_proj_size'],3); ft.load_state_dict(cp['head'],strict=True); ft.eval().requires_grad_(False)
    m.torch.testing.assert_close(original.layer_weights,ft.layer_weights,rtol=0,atol=0)
    cache=m.BASE; need(js(cache/'settings.json')==sig,'Cache signature mismatch')
    x=np.load(cache/'activations.npy',mmap_mode='r'); done=np.load(cache/'done.npy'); need(x.shape==m.SHAPE and x.dtype==np.float32 and done.shape==(2444,) and done.all(),'Incomplete validation cache')
    v=[]
    with m.torch.inference_mode():
        for i in range(1889,2444,8):
            b=m.torch.from_numpy(np.array(x[i:min(i+8,2444)],copy=True))
            a=m.classify(original,b)[:,[1,0,2]].argmax(1).tolist(); z=m.classify(ft,b).argmax(1).tolist()
            for j,(aa,zz) in enumerate(zip(a,z)): v.append(dict(truth=dev[i+j]['accent'],prediction=CLASSES[zz],original_prediction=CLASSES[aa]))
    need(cm(v)==cp['validation']['confusion_matrix'],'Epoch7 cached validation reproduction failed')
    val=dict(original_confusion=cm(v,'original_prediction'),epoch7_confusion=cm(v),original_accuracy=acc(v,'original_prediction'),epoch7_accuracy=acc(v))
    print('Cached validation parity: PASS',json.dumps(val),flush=True)
    chosen=select(rows,full); target=OUT/('paired_full_4020' if full else 'paired_fixed_998'); target.mkdir(exist_ok=True)
    freeze=dict(source_signature=signature,encoder=e.ENCODER_HASH,head=e.HEAD_HASH,script=sha(Path(__file__)),model_setup=sha(ROOT/'finetune_whisper_cached.py'),encoder_code=sha(ROOT/'test_whisper_accent_local.py'),threads=threads,transformers=transformers.__version__,mode='full' if full else 'fixed label/speaker/hash sample without reference to predictions',ids=[r['recording_id'] for r in chosen],decision='original restricted logits rows [1,0,2] vs existing epoch7 probabilities; all three target outputs; no tuning')
    fp=target/'protocol.json'; prog=target/'progress.json'; rp=target/'report.json'
    if fp.exists(): need(js(fp)==freeze,'Diagnostic freeze mismatch')
    else: need(not prog.exists() and not rp.exists(),'Untracked diagnostic output'); save(fp,freeze)
    if rp.exists(): print('Already complete:',rp); return
    old=[]
    if prog.exists():
        z=js(prog); need(z['protocol_sha256']==sha(fp),'Resume protocol mismatch'); old=z['rows']
        need(len(old)<=len(chosen),'Resume count invalid')
        for i,r in enumerate(old):
            a=np.array(r['original_probabilities']); need(r['recording_id']==chosen[i]['recording_id'] and r['wav_sha256']==chosen[i]['wav_sha256'] and a.shape==(3,) and np.isfinite(a).all() and (a>=0).all() and abs(a.sum()-1)<1e-5 and r['original_prediction']==CLASSES[a.argmax()],'Invalid resume row')
    for r in chosen: need(sha(Path(r['audio_path']))==r['wav_sha256'],'Changed candidate WAV')
    fe=m.WhisperFeatureExtractor(**js(m.DIR/'processor_config.json')['feature_extractor'])
    start=time.perf_counter(); initial=len(old)
    print(f'Frozen paired diagnostic: {len(chosen)} | already saved {initial}',flush=True)
    def persist(): save(prog,dict(protocol_sha256=sha(fp),rows=old))
    try:
        with m.torch.inference_mode():
            for i in range(initial,len(chosen)):
                r=chosen[i]; audio,sr=m.sf.read(r['audio_path'],dtype='float32'); need(sr==16000 and audio.ndim==1 and 0<len(audio)<=480000,'Invalid audio')
                features=fe(audio,sampling_rate=sr,return_tensors='pt').input_features; need(tuple(features.shape)==(1,80,3000),'Wrong feature shape')
                logits=model(features); need(tuple(logits.shape)==(1,23) and bool(m.torch.isfinite(logits).all()),'Invalid original logits')
                p=logits[0,[1,0,2]].softmax(-1).tolist(); old.append(dict(recording_id=r['recording_id'],wav_sha256=r['wav_sha256'],original_probabilities=p,original_prediction=CLASSES[int(np.argmax(p))],original_full23_index=int(logits.argmax(-1).item())))
                if (i+1)%25==0 or i+1==len(chosen):
                    persist(); dt=time.perf_counter()-start; print(f'Saved {i+1}/{len(chosen)} | {dt:.1f}s | ETA {(len(chosen)-i-1)*dt/(i+1-initial)/60:.1f} min',flush=True)
    except BaseException: persist(); raise
    persist()
    paired=[dict(r,**{k:z[k] for k in ('original_prediction','original_probabilities','original_full23_index')}) for r,z in zip(chosen,old)]
    reports={}; rng=np.random.default_rng(42)
    for d,c in GROUPS:
        a=subset(paired,d,c); by=defaultdict(list)
        for r in a: by[r['speaker_id']].append(int(r['prediction']==c)-int(r['original_prediction']==c))
        clusters=np.array([[sum(v),len(v)] for v in by.values()]); b=clusters[rng.integers(len(clusters),size=(2000,len(clusters)))].sum(1); ci=np.quantile(b[:,0]/b[:,1],[.025,.975]).tolist()
        reports[f'{d}/{c}']=dict(n=len(a),speakers=len(by),original_recall=acc(a,'original_prediction'),epoch7_recall=acc(a),delta=acc(a)-acc(a,'original_prediction'),paired_delta_95pct_speaker_bootstrap=ci,original_only_correct=sum(r['original_prediction']==c and r['prediction']!=c for r in a),epoch7_only_correct=sum(r['original_prediction']!=c and r['prediction']==c for r in a),original_predicted=dict(Counter(r['original_prediction'] for r in a)),epoch7_predicted=dict(Counter(r['prediction'] for r in a)))
    result=dict(status='PAIRED_DIAGNOSTIC_COMPLETE',protocol_sha256=sha(fp),validation=val,groups=reports,corpora={d:dict(original_confusion=cm([r for r in paired if r['dataset']==d],'original_prediction'),epoch7_confusion=cm([r for r in paired if r['dataset']==d])) for d in ('cv21','slr83')},limitations=['Already evaluated recordings; diagnostic only, never use for model/checkpoint selection or tuning.','Fixed sample may not reproduce full-corpus epoch7 metrics.','Pretraining and cross-corpus identity overlap unverified.'])
    save(rp,result); print(json.dumps(result,indent=2)); print('Results:',rp)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=['audit','compare']); p.add_argument('--threads',type=int,choices=[4,8,12],default=12); p.add_argument('--full',action='store_true'); a=p.parse_args(); OUT.mkdir(parents=True,exist_ok=True)
    rows,sig=get_data(); print('Saved predictions, frozen protocol and confusion matrices: PASS',flush=True)
    if a.stage=='audit': audit(rows,sig)
    else: compare(rows,sig,a.threads,a.full)
if __name__=='__main__': main()
