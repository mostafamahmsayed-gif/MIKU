"""Frozen epoch-7 paired CV21 triplet evaluation. No training or tuning.
600 new speaker IDs, 1800 singles and 600 merged inputs, all three classes enabled.
"""
import argparse, time, json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import evaluate_miku_fresh_4020 as ev

ROOT=ev.ROOT
DATA=ROOT/'dataset_miku_cv21_triplets_1800_prepared'
SCREEN=ROOT/'results/miku_cv21_triplets_1800_near_duplicates/screening_report.json'
SELECTION=ROOT/'dataset_cv21_fresh_triplets_1800/selection.json'
OUT=ROOT/'results/miku_epoch07_cv21_triplets_v1'
MANIFEST='e7ff1019c9b4cd6f52b8fbe43450d9c9932c18207784e43c887d90d5856ee975'
SELECT_HASH='145919333c131d2a2144b7a34a6608957477dbee08f2bc81bb29a1dddfd61b22'
LABELS=ev.LABELS
GROUPS=('american','english')
GAP=3200; MAX=480000; BOOT=4000
require=ev.require
LIMITS=['Known historical and previous evaluation speaker IDs excluded; real-person identity and pretraining overlap not established.', 'Near-duplicate screening is heuristic.', 'No fresh Scottish speakers in this corpus; Scottish output retained and every such prediction counted as an error.', 'Three-utterance protocol chosen using earlier SLR83 diagnostics, not these new recordings.', 'All 27 quality-warning recordings retained; no audio truncated or replaced.', 'Results apply to selected eligible CV21 speaker IDs with three distinct sentences; not universal accent recognition or full three-class acceptance.', 'Inference timing is measured on the laptop, not Raspberry Pi.']

def make_plan(rows,frames):
    groups=defaultdict(list)
    for r in rows: groups[r['triplet_id']].append(r)
    plan=[]
    for tid,rs in sorted(groups.items()):
        rs=sorted(rs,key=lambda r:int(r['utterance_index']))
        require(len(rs)==3 and [int(r['utterance_index']) for r in rs]==[1,2,3],'Invalid triplet: '+tid)
        require(len({r['speaker_id'] for r in rs})==len({r['accent'] for r in rs})==1,'Mixed speaker/accent')
        ids=[r['recording_id'] for r in rs]; n=sum(frames[i] for i in ids)+2*GAP
        require(0<n<=MAX,'Overlong triplet: '+tid)
        plan.append(dict(index=len(plan),triplet_id=tid,speaker_id=rs[0]['speaker_id'],truth=rs[0]['accent'],recording_ids=ids,frames=n))
    require(len(plan)==len({r['speaker_id'] for r in plan})==600,'Expected 600 distinct speaker IDs')
    require(Counter(r['truth'] for r in plan)=={'american':300,'english':300},'Unexpected triplet counts')
    return plan

def merge(xs):
    require(len(xs)==3 and all(x.ndim==1 and len(x)>0 and np.isfinite(x).all() for x in xs),'Invalid waveform')
    gap=np.zeros(GAP,dtype=np.float32)
    x=np.concatenate([xs[0],gap,xs[1],gap,xs[2]]).astype(np.float32,copy=False)
    require(len(x)<=MAX,'Merged audio >30 seconds')
    return x

def scores(p):
    p=np.asarray(p,dtype=float)
    require(p.shape==(3,) and np.isfinite(p).all() and (p>=0).all() and abs(p.sum()-1)<1e-5,'Invalid probability vector')
    return p

def methods(singles):
    p=np.stack([scores(s) for s in singles]); require(p.shape==(3,3),'Need three scores')
    avg=p.mean(axis=0); votes=np.bincount(p.argmax(axis=1),minlength=3)
    vote=int(np.where(votes==votes.max(),avg,-np.inf).argmax())
    return dict(single_predictions=[LABELS[int(i)] for i in p.argmax(axis=1)],average_prediction=LABELS[int(avg.argmax())],average_probabilities=avg.tolist(),majority_prediction=LABELS[vote])

def summarize(records):
    rng=np.random.default_rng(43); res={}; boots={}
    keys=('single_accuracy','average_accuracy','majority_accuracy','concatenated_accuracy','concat_minus_single','concat_minus_average')
    methods_names=('single','average','majority','concatenated')
    cm={k:np.zeros((3,3),dtype=int) for k in methods_names}
    for c in GROUPS:
        z=[r for r in records if r['truth']==c]; require(len(z)==300,'Group incomplete')
        vals=[]; i=LABELS.index(c)
        for r in z:
            a=float(np.mean([v==c for v in r['single_predictions']])); b=float(r['average_prediction']==c); d=float(r['majority_prediction']==c); e=float(r['concatenated_prediction']==c)
            vals.append([a,b,d,e,e-a,e-b])
            for pred in r['single_predictions']: cm['single'][i,LABELS.index(pred)]+=1
            for name in methods_names[1:]: cm[name][i,LABELS.index(r[name+'_prediction'])]+=1
        x=np.array(vals); bs=x[rng.integers(len(x),size=(BOOT,len(x)))].mean(axis=1); boots[c]=bs
        res[c]=dict(speakers=len(z),single_recordings=3*len(z),merged_correct=int(x[:,3].sum()),merged_target_met=bool(x[:,3].mean()>=.8),**{k:float(v) for k,v in zip(keys,x.mean(axis=0))},ci95={k:np.quantile(bs[:,j],[.025,.975]).tolist() for j,k in enumerate(keys)},mean_merged_seconds=float(np.mean([r['frames']/16000 for r in z])),mean_merged_inference_seconds=float(np.mean([r['merged_inference_seconds'] for r in z])),mean_three_single_inference_seconds=float(np.mean([sum(r['single_inference_seconds']) for r in z])))
    bs=(boots['american']+boots['english'])/2
    res['balanced_two_accent']=dict(**{k:float(np.mean([res[c][k] for c in GROUPS])) for k in keys},ci95={k:np.quantile(bs[:,j],[.025,.975]).tolist() for j,k in enumerate(keys)})
    return res,{k:v.tolist() for k,v in cm.items()}

def preflight(sf):
    path=DATA/'candidate_metadata.csv'; prep=ev.js(DATA/'preparation_report.json'); screen=ev.js(SCREEN)
    require(ev.sha(path)==MANIFEST==prep['manifest_sha256']==screen['candidate_manifest_sha256'],'Manifest mismatch')
    require(ev.sha(SELECTION)==SELECT_HASH==prep['selection_sha256'],'Selection mismatch')
    require(prep['status']=='EXACT_INTEGRITY_PASS' and prep['converted']==1800 and not prep['issues'] and not prep['model_evaluated'],'Preparation not eligible')
    require(screen['status']=='NEAR_DUPLICATE_SCREEN_PASS' and screen['candidate_recordings']==1800 and screen['historical_recordings']==10578 and screen['prior_manifest_sha256']==ev.MANIFEST_HASH and screen['flagged_unique_pairs']==screen['recordings_removed']==0 and not screen['model_evaluated'],'Screening not eligible')
    for c in GROUPS: require(prep['triplet_duration_statistics'][c]['complete_triplets']==300 and prep['triplet_duration_statistics'][c]['over_30_seconds']==0,'Duration report mismatch')
    rows=ev.readcsv(path); by={r['recording_id']:r for r in rows}
    require(len(rows)==len(by)==len({r['pcm_sha256'] for r in rows})==1800,'Recording count or duplicate mismatch')
    require(Counter(r['accent'] for r in rows)=={'american':900,'english':900} and all(r['dataset']=='cv21_triplets' for r in rows),'Unexpected labels')
    require(sum(bool(json.loads(r['quality_warnings'])) for r in rows)==len(prep['quality_warnings'])==screen['quality_warning_recordings_retained']==27 and all(not json.loads(r['quality_errors']) for r in rows),'Quality count mismatch')
    settings=ev.js(DATA/'settings.json')
    for rel,info in settings['historical_manifests'].items(): require(ev.sha(ROOT/rel)==info['sha256'],'Historical manifest changed: '+rel)
    require(ev.sha(ev.DATA/'candidate_metadata.csv')==ev.MANIFEST_HASH,'Prior evaluation manifest changed')
    frames={}
    for rid,r in by.items():
        f=Path(r['audio_path']); require(ev.sha(f)==r['wav_sha256'],'WAV changed: '+rid)
        info=sf.info(f); require(info.samplerate==16000 and info.channels==1 and info.subtype=='PCM_16' and 0<info.frames<=MAX,'Invalid WAV format: '+rid)
        frames[rid]=int(info.frames)
    return by,frames,make_plan(rows,frames)

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--threads',type=int,choices=(4,8,12),default=12); args=ap.parse_args()
    import finetune_whisper_cached as m
    from torch import nn
    import transformers
    by,frames,plan=preflight(m.sf)
    require(ev.sha(ev.HEAD)==ev.HEAD_HASH and m.EXPECTED==ev.ENCODER_HASH and tuple(m.LABELS)==LABELS,'Wrong model')
    m.torch.set_num_threads(args.threads); _,model,cfg,msig=m.setup()
    ck=m.torch.load(ev.HEAD,map_location='cpu',weights_only=True)
    require(ck['signature']['cache']==msig and ck['validation']['epoch']==7 and ck['validation']['confusion_matrix']==[[169,21,12],[11,171,21],[7,6,137]],'Checkpoint signature mismatch')
    original=model.accent_classifier.layer_weights.detach().clone()
    model.accent_classifier.classifier=nn.Linear(cfg['accent_proj_size'],3); model.accent_classifier.load_state_dict(ck['head'],strict=True)
    m.torch.testing.assert_close(model.accent_classifier.layer_weights,original,rtol=0,atol=0)
    model.eval().requires_grad_(False); fe=m.WhisperFeatureExtractor(**ev.js(m.DIR/'processor_config.json')['feature_extractor'])
    protocol=dict(protocol='cv21_frozen_triplets_v1',selection_sha256=SELECT_HASH,manifest_sha256=MANIFEST,head_sha256=ev.HEAD_HASH,encoder_sha256=ev.ENCODER_HASH,training_signature=msig,prep_sha256=ev.sha(DATA/'preparation_report.json'),screen_sha256=ev.sha(SCREEN),script_sha256=ev.sha(Path(__file__)),model_setup_sha256=ev.sha(ROOT/'finetune_whisper_cached.py'),model_definition_sha256=ev.sha(ROOT/'test_whisper_accent_local.py'),transformers_version=transformers.__version__,threads=args.threads,classes=list(LABELS),gap_frames=GAP,bootstrap_reps=BOOT,bootstrap_seed=43,primary='epoch7 concatenation recall >=0.8 for each present accent; report paired speaker bootstrap intervals',plan=plan,limitations=LIMITS)
    OUT.mkdir(parents=True,exist_ok=True); pp=OUT/'protocol.json'; progress=OUT/'progress.json'; rp=OUT/'report.json'
    if pp.exists(): require(ev.js(pp)==protocol,'Frozen protocol mismatch; do not overwrite')
    else:
        require(not progress.exists() and not rp.exists(),'Untracked output'); ev.save(pp,protocol)
    ph=ev.sha(pp); records=[]
    if progress.exists():
        obj=ev.js(progress); require(obj['protocol_sha256']==ph,'Resume protocol mismatch'); records=obj['records']; require(len(records)<=len(plan),'Resume count invalid')
        for i,r in enumerate(records):
            require(all(r[k]==v for k,v in plan[i].items()),'Resume row mismatch')
            require(all(r[k]==v for k,v in methods(r['single_probabilities']).items()),'Resume baseline mismatch')
            require(r['concatenated_prediction']==LABELS[int(scores(r['concatenated_probabilities']).argmax())],'Resume merged score mismatch')
    print(f'Frozen protocol, all WAV hashes and epoch 7: PASS | {len(records)}/600 triplets saved | 2400 total encoder executions',flush=True)
    initial=len(records); start=time.perf_counter()
    def persist(): ev.save(progress,dict(protocol_sha256=ph,records=records))
    def infer(x):
        t=time.perf_counter(); features=fe(x,sampling_rate=16000,return_tensors='pt').input_features
        require(tuple(features.shape)==(1,80,3000),'Feature shape mismatch')
        logits=model(features); require(tuple(logits.shape)==(1,3) and bool(m.torch.isfinite(logits).all()),'Invalid logits')
        p=logits.softmax(-1)[0].tolist(); scores(p); return p,time.perf_counter()-t
    try:
        with m.torch.inference_mode():
            for item in plan[initial:]:
                xs=[]
                for rid in item['recording_ids']:
                    x,sr=m.sf.read(by[rid]['audio_path'],dtype='float32'); require(sr==16000 and len(x)==frames[rid] and x.ndim==1 and np.isfinite(x).all(),'Invalid audio: '+rid); xs.append(x)
                joined=merge(xs); require(len(joined)==item['frames'],'Merged length mismatch')
                p,dt=infer(joined); singles=[infer(x) for x in xs]; probs=[s[0] for s in singles]
                records.append(dict(**item,**methods(probs),single_probabilities=probs,single_inference_seconds=[s[1] for s in singles],concatenated_probabilities=p,concatenated_prediction=LABELS[int(np.argmax(p))],merged_inference_seconds=dt))
                n=len(records)
                if n%5==0 or n==len(plan):
                    persist(); elapsed=time.perf_counter()-start; print(f'Saved {n}/600 speakers | {4*n}/2400 inferences | {elapsed:.1f}s this run | ETA {(600-n)*elapsed/(n-initial)/60:.1f} min',flush=True)
    except BaseException:
        persist(); raise
    persist(); res,cm=summarize(records)
    report=dict(status='CV21_TRIPLET_EVALUATION_COMPLETE',protocol_sha256=ph,speakers=len(records),individual_recordings=1800,merged_recordings=600,results=res,confusion_matrices=cm,class_order=list(LABELS),both_present_accent_targets_met=all(res[c]['merged_target_met'] for c in GROUPS),three_accent_acceptance_established=False,limitations=LIMITS,elapsed_seconds_this_run=round(time.perf_counter()-start,1))
    ev.save(rp,report); print(json.dumps(report,indent=2)); print('Results:',rp)
if __name__=='__main__': main()
