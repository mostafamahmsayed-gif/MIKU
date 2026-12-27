"""Frozen epoch-7 diagnostic: three separate predictions vs one concatenated input.
Uses only existing SLR83 evaluation recordings. Never trains or selects a model.
"""
import argparse, itertools, time
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import evaluate_miku_fresh_4020 as ev
import investigate_miku_whisper_v2 as audit

OUT=ev.ROOT/'results/miku_concatenation_diagnostic_v1'
LABELS=ev.LABELS
GROUPS=('english','scottish')
TRIALS=4
SEED=42
GAP=3200  # 0.20 seconds between clips
MAX=480000
BOOT=4000

def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def select(rows,frames,trials=TRIALS):
    groups=defaultdict(list)
    for r in rows:
        groups[(r['truth'],r['speaker_id'])].append(r)
    rng=np.random.default_rng(SEED); plan=[]; excluded=0; eligible=0
    for (truth,sid),z in sorted(groups.items()):
        z=sorted(z,key=lambda r:r['recording_id']); ids=[r['recording_id'] for r in z]
        valid=[]
        for combo in itertools.combinations(ids,3):
            if sum(frames[i] for i in combo)+2*GAP<=MAX: valid.append(combo)
            else: excluded+=1
        eligible+=len(valid)
        require(len(valid)>=trials,f'Not enough eligible triplets for speaker {sid}; no silent exclusions')
        for j in rng.choice(len(valid),size=trials,replace=False):
            ids3=[valid[int(j)][int(i)] for i in rng.permutation(3)]
            plan.append(dict(index=len(plan),truth=truth,speaker_id=sid,recording_ids=ids3,
                             frames=sum(frames[i] for i in ids3)+2*GAP))
    return plan,dict(eligible_unordered_triplets=eligible,over_limit_unordered_triplets=excluded)

def merge(arrays):
    require(len(arrays)==3 and all(x.ndim==1 and len(x)>0 and np.isfinite(x).all() for x in arrays),'Invalid source waveform')
    silence=np.zeros(GAP,dtype=np.float32)
    audio=np.concatenate([arrays[0],silence,arrays[1],silence,arrays[2]]).astype(np.float32,copy=False)
    require(len(audio)<=MAX,'Input exceeds Whisper window; no truncation')
    return audio

def baselines(item,by):
    p=np.stack([audit.prob(by[i]) for i in item['recording_ids']]); y=LABELS.index(item['truth'])
    avg=p.mean(axis=0); votes=np.bincount(p.argmax(axis=1),minlength=3)
    vote=int(np.where(votes==votes.max(),avg,-np.inf).argmax())
    return dict(single_accuracy=float(np.mean(p.argmax(axis=1)==y)),average_prediction=LABELS[int(avg.argmax())],majority_prediction=LABELS[vote],average_probabilities=avg.tolist())

def summarize(records):
    rng=np.random.default_rng(SEED+1); result={}; boot={}; keys=('single_accuracy','average_accuracy','majority_accuracy','concatenated_accuracy','concat_minus_average','concat_minus_single')
    for c in GROUPS:
        z=[r for r in records if r['truth']==c]; g=defaultdict(list)
        for r in z:
            a=float(r['average_prediction']==c); b=float(r['majority_prediction']==c); d=float(r['concatenated_prediction']==c); s=r['single_accuracy']
            g[r['speaker_id']].append([s,a,b,d,d-a,d-s])
        x=np.array([np.mean(v,axis=0) for _,v in sorted(g.items())]); bs=x[rng.integers(len(x),size=(BOOT,len(x)))].mean(axis=1); boot[c]=bs
        result[c]=dict(speakers=len(g),triplets=len(z),**{k:float(v) for k,v in zip(keys,x.mean(axis=0))},ci95={k:np.quantile(bs[:,i],[.025,.975]).tolist() for i,k in enumerate(keys)},mean_merged_seconds=float(np.mean([r['frames']/16000 for r in z])),mean_concat_inference_seconds=float(np.mean([r['inference_seconds'] for r in z])),concatenated_prediction_counts=dict(Counter(r['concatenated_prediction'] for r in z)))
    bs=(boot['english']+boot['scottish'])/2
    result['balanced_two_accent']=dict(**{k:float(np.mean([result[c][k] for c in GROUPS])) for k in keys},ci95={k:np.quantile(bs[:,i],[.025,.975]).tolist() for i,k in enumerate(keys)})
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--threads',type=int,choices=(4,8,12),default=12); args=ap.parse_args()
    import finetune_whisper_cached as m
    from torch import nn
    import transformers
    rows,sig=audit.get_data(); require(sig['predictions']=='d7205ca4b33be7b4e87e7a29fb4271beeb5a602ecf5f260d0cf33c5c9d2371fc','Unexpected prediction source')
    rows=[r for r in rows if r['dataset']=='slr83']; by={r['recording_id']:r for r in rows}
    require(len(rows)==len(by)==1020 and Counter(r['truth'] for r in rows)=={'english':510,'scottish':510},'SLR83 counts differ')
    require({c:len({r['speaker_id'] for r in rows if r['truth']==c}) for c in GROUPS}=={'english':57,'scottish':17},'Speaker counts differ')
    frames={}
    for rid,r in by.items():
        p=Path(r['audio_path']); require(ev.sha(p)==r['wav_sha256'],'WAV changed: '+rid)
        info=m.sf.info(p); require(info.samplerate==16000 and info.channels==1 and 0<info.frames<=MAX,'WAV format mismatch')
        frames[rid]=int(info.frames)
    plan,coverage=select(rows,frames); require(len(plan)==296,'Unexpected trial count')
    require(ev.sha(ev.HEAD)==ev.HEAD_HASH and m.EXPECTED==ev.ENCODER_HASH and tuple(m.LABELS)==LABELS,'Wrong model')
    m.torch.set_num_threads(args.threads); _,model,cfg,msig=m.setup()
    checkpoint=m.torch.load(ev.HEAD,map_location='cpu',weights_only=True)
    require(checkpoint['signature']['cache']==msig and checkpoint['validation']['epoch']==7 and checkpoint['validation']['confusion_matrix']==[[169,21,12],[11,171,21],[7,6,137]],'Wrong checkpoint signature')
    original=model.accent_classifier.layer_weights.detach().clone()
    model.accent_classifier.classifier=nn.Linear(cfg['accent_proj_size'],3)
    model.accent_classifier.load_state_dict(checkpoint['head'],strict=True)
    m.torch.testing.assert_close(model.accent_classifier.layer_weights,original,rtol=0,atol=0)
    model.eval().requires_grad_(False)
    fe=m.WhisperFeatureExtractor(**ev.js(m.DIR/'processor_config.json')['feature_extractor'])
    limits=['Previously evaluated SLR83 only; diagnostic, not acceptance or tuning.','No American multi-utterance data; 57 English and 17 Scottish speaker IDs.','Triplets conditioned on fitting the 30-second window; all matched methods use the same triplets.','Four sampled triplets per speaker, possibly sharing clips; bootstrap resamples speakers and is conditional on sampled triplets.','Original single-clip scores reused; concatenated timing is laptop inference only, not Raspberry Pi latency.','Pretraining and cross-corpus identity overlap unverified.']
    protocol=dict(source_signature=sig,model_signature=msig,head_sha256=ev.HEAD_HASH,script_sha256=ev.sha(Path(__file__)),model_setup_sha256=ev.sha(ev.ROOT/'finetune_whisper_cached.py'),model_definition_sha256=ev.sha(ev.ROOT/'test_whisper_accent_local.py'),threads=args.threads,transformers_version=transformers.__version__,class_order=list(LABELS),seed=SEED,gap_frames=GAP,bootstrap=BOOT,coverage=coverage,plan=plan,limitations=limits)
    OUT.mkdir(parents=True,exist_ok=True); pp=OUT/'protocol.json'; progress=OUT/'progress.json'; report=OUT/'report.json'
    if pp.exists(): require(ev.js(pp)==protocol,'Existing protocol differs; preserve old results')
    else:
        require(not progress.exists() and not report.exists(),'Untracked output'); ev.save(pp,protocol)
    ph=ev.sha(pp); records=[]
    if progress.exists():
        saved=ev.js(progress); require(saved['protocol_sha256']==ph,'Progress protocol mismatch'); records=saved['records']
        require(len(records)<=len(plan),'Progress count invalid')
        for i,r in enumerate(records):
            require(all(r[k]==v for k,v in plan[i].items()),'Progress trial mismatch')
            p=np.array(r['concatenated_probabilities']); require(p.shape==(3,) and np.isfinite(p).all() and (p>=0).all() and abs(p.sum()-1)<1e-5 and LABELS[int(p.argmax())]==r['concatenated_prediction'],'Progress prediction invalid')
            require(all(r[k]==v for k,v in baselines(plan[i],by).items()),'Progress baseline mismatch')
    print(f'Frozen model, source WAVs and triplet protocol: PASS | {len(records)}/{len(plan)} already saved',flush=True)
    start=time.perf_counter(); initial=len(records)
    def persist(): ev.save(progress,dict(protocol_sha256=ph,records=records))
    try:
        with m.torch.inference_mode():
            for item in plan[initial:]:
                arrays=[]
                for rid in item['recording_ids']:
                    x,sr=m.sf.read(by[rid]['audio_path'],dtype='float32'); require(sr==16000 and len(x)==frames[rid],'WAV changed'); arrays.append(x)
                audio=merge(arrays); require(len(audio)==item['frames'],'Merged length mismatch')
                t=time.perf_counter(); features=fe(audio,sampling_rate=16000,return_tensors='pt').input_features
                require(tuple(features.shape)==(1,80,3000),'Feature shape mismatch')
                logits=model(features); require(tuple(logits.shape)==(1,3) and bool(m.torch.isfinite(logits).all()),'Invalid logits')
                probs=logits.softmax(-1)[0].tolist(); dt=time.perf_counter()-t
                records.append(dict(**item,**baselines(item,by),concatenated_probabilities=probs,concatenated_prediction=LABELS[int(np.argmax(probs))],inference_seconds=dt))
                n=len(records)
                if n%10==0 or n==len(plan):
                    persist(); elapsed=time.perf_counter()-start
                    print(f'Saved {n}/{len(plan)} | {elapsed:.1f}s this run | ETA {(len(plan)-n)*elapsed/(n-initial)/60:.1f} min',flush=True)
    except BaseException:
        persist(); raise
    persist(); result=summarize(records)
    ev.save(report,dict(status='CONCATENATION_DIAGNOSTIC_COMPLETE',protocol_sha256=ph,triplets=len(records),coverage=coverage,results=result,limitations=limits))
    for c,r in result.items():
        print(f"{c}: single {r['single_accuracy']:.2%} | average {r['average_accuracy']:.2%} | vote {r['majority_accuracy']:.2%} | concatenation {r['concatenated_accuracy']:.2%} | paired concat-average {r['concat_minus_average']*100:+.2f} pp | CI {r['ci95']['concat_minus_average']}")
    print('Results:',report); print('Status: CONCATENATION_DIAGNOSTIC_COMPLETE | no training or tuning')

if __name__=='__main__': main()
