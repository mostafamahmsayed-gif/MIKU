"""Frozen epoch-7 evaluation on CV21 and SLR83 separately; no training or tuning.
Run in accent_evaluation with existing venv_whisper_accent. Resume in same folder.
"""
import argparse, csv, hashlib, json, os, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'dataset_miku_fresh_4020_prepared'
SCREEN=ROOT/'results/miku_fresh_4020_near_duplicates/screening_report.json'
OUT=ROOT/'results/miku_epoch07_fresh_4020_v1'
HEAD=ROOT/'models/whisper_head_cached/seed_42_all_epochs_replay/epoch_07_head.pt'
MANIFEST_HASH='1543d14de4c1cd2e3200aa9f6b5052e2acaa8486e16659971eac092c3e8a86b6'
HEAD_HASH='73b37b0a43dfb384b9aa45aeb2698fd5777aa0a07f0aa29958e0e059de726640'
ENCODER_HASH='b8b88e132d46eb23a6df40b024f8f64d16f2f9837cc79affe7bd7184a72a7f76'
LABELS=('american','english','scottish')
EXPECTED={('cv21','american'):1500,('cv21','english'):1500,('slr83','english'):510,('slr83','scottish'):510}
SPEAKERS={('cv21','american'):1500,('cv21','english'):1500,('slr83','english'):57,('slr83','scottish'):17}
LIMITATIONS=['CV21 speaker IDs screened against known project history; real-person identity and pretrained overlap not established.', 'SLR83 cross-corpus speaker identity and pretrained overlap unverified.', 'Near-duplicate screening is heuristic.', 'Neither corpus contains all three target accents; no pooled three-class acceptance accuracy.', 'SLR83 English group is Southern English only; 17 Scottish speaker IDs limit generalization.', 'All 55 quality-warning recordings retained.']

def require(condition,message):
    if not condition: raise RuntimeError(message)
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def js(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8'); os.replace(tmp,p)
def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def writecsv(p,records):
    tmp=p.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    os.replace(tmp,p)

def preflight():
    manifest=DATA/'candidate_metadata.csv'; prep=js(DATA/'preparation_report.json'); screen=js(SCREEN)
    require(sha(manifest)==MANIFEST_HASH==prep['manifest_sha256']==screen['candidate_manifest_sha256'],'Manifest hash mismatch')
    require(prep['status']=='EXACT_INTEGRITY_PASS' and prep['converted']==prep['selected']==4020 and not prep['issues'],'Preparation not eligible')
    require(screen['status']=='NEAR_DUPLICATE_SCREEN_PASS' and screen['flagged_unique_pairs']==0 and screen['recordings_removed']==0 and screen['candidate_recordings']==4020 and screen['historical_recordings']==6558,'Screening not eligible')
    require(not prep['model_evaluated'] and not screen['model_evaluated'],'Unexpected evaluation flag')
    rows=readcsv(manifest)
    require(len(rows)==4020 and len({r['recording_id'] for r in rows})==4020 and len({r['pcm_sha256'] for r in rows})==4020,'Candidate count or duplicate mismatch')
    require(Counter((r['dataset'],r['accent']) for r in rows)==EXPECTED,'Class counts changed')
    require(all(len({r['speaker_id'] for r in rows if (r['dataset'],r['accent'])==k})==n for k,n in SPEAKERS.items()),'Speaker counts changed')
    require(sum(bool(json.loads(r['quality_warnings'])) for r in rows)==55==len(prep['quality_warnings'])==screen['quality_warning_recordings_retained'],'Quality warning count changed')
    require(all(not json.loads(r['quality_errors']) for r in rows),'Audio errors found')
    require(sha(HEAD)==HEAD_HASH,'Frozen epoch-7 head hash mismatch')
    settings=js(DATA/'settings.json')
    for rel,info in settings['historical_manifests'].items():
        require(sha(ROOT/rel)==info['sha256'],'Historical manifest changed: '+rel)
    return rows

def summarize(records):
    cm=np.zeros((3,3),dtype=np.int64); clusters=defaultdict(lambda:[0,0]); rng=np.random.default_rng(42)
    for r in records:
        i=LABELS.index(r['truth']); j=LABELS.index(r['prediction']); cm[i,j]+=1
        z=clusters[(i,r['speaker_id'])]; z[0]+=int(i==j); z[1]+=1
    supports=cm.sum(1); pred=cm.sum(0); tp=cm.diagonal(); present=np.flatnonzero(supports)
    B=2000; boot={}; per={}; speaker_acc=[]
    for i,label in enumerate(LABELS):
        n=int(supports[i]); count=int(tp[i]); p=float(count/pred[i]) if pred[i] else None
        if n:
            a=np.array([z for (j,s),z in clusters.items() if j==i],dtype=np.int64)
            # Stratified resampling of complete speaker clusters, fixed original class weights for overall.
            samples=a[rng.integers(len(a),size=(B,len(a)))].sum(axis=1); boot[i]=samples[:,0]/samples[:,1]
            acc=float(np.mean(a[:,0]/a[:,1])); speaker_acc.extend((a[:,0]/a[:,1]).tolist())
            per[label]=dict(n=n,correct=count,predicted=int(pred[i]),speakers=len(a),recall=count/n,precision=p,f1=float(2*count/(n+pred[i])),mean_per_speaker_recall=acc,recall_95pct_speaker_bootstrap=np.quantile(boot[i],[.025,.975]).tolist(),recall_target_met=count/n>=.8)
        else:
            per[label]=dict(n=0,correct=0,predicted=int(pred[i]),speakers=0,recall=None,precision=p,f1=None,mean_per_speaker_recall=None,recall_95pct_speaker_bootstrap=None,recall_target_met=None)
    overall=float(tp.sum()/supports.sum()); b=sum(boot[i]*supports[i]/supports.sum() for i in present)
    return dict(recordings=len(records),correct=int(tp.sum()),overall_accuracy=overall,overall_target_met_for_this_corpus=overall>=.8,balanced_accuracy_present_classes=float(np.mean([per[LABELS[i]]['recall'] for i in present])),macro_f1_present_classes=float(np.mean([per[LABELS[i]]['f1'] for i in present])),mean_per_speaker_accuracy=float(np.mean(speaker_acc)),overall_95pct_stratified_speaker_bootstrap=np.quantile(b,[.025,.975]).tolist(),per_class=per,confusion_matrix=cm.tolist(),class_order=list(LABELS),note='All three output classes enabled; balanced accuracy and macro F1 average only classes with true support. Absent-class predictions still count as errors.')

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--threads',type=int,choices=(4,8,12),default=12); args=ap.parse_args()
    import finetune_whisper_cached as m
    from torch import nn
    import transformers
    start=time.perf_counter(); rows=preflight()
    require(m.EXPECTED==ENCODER_HASH and tuple(m.LABELS)==LABELS,'Unexpected model definition')
    m.torch.set_num_threads(args.threads)
    _,model,cfg,sig=m.setup()
    checkpoint=m.torch.load(HEAD,map_location='cpu',weights_only=True)
    require(checkpoint['signature']['cache']==sig and checkpoint['validation']['epoch']==7 and checkpoint['validation']['confusion_matrix']==[[169,21,12],[11,171,21],[7,6,137]],'Checkpoint signature or epoch mismatch')
    original=model.accent_classifier.layer_weights.detach().clone()
    model.accent_classifier.classifier=nn.Linear(cfg['accent_proj_size'],3)
    model.accent_classifier.load_state_dict(checkpoint['head'],strict=True)
    m.torch.testing.assert_close(model.accent_classifier.layer_weights,original,rtol=0,atol=0)
    model.eval().requires_grad_(False)
    fe=m.WhisperFeatureExtractor(**js(m.DIR/'processor_config.json')['feature_extractor'])
    # Bind actual code and all model/data/config artifacts before candidate inference.
    freeze=dict(protocol='epoch07_two_corpus_v1',manifest_sha256=MANIFEST_HASH,head_sha256=HEAD_HASH,encoder_sha256=ENCODER_HASH,training_signature=sig,preparation_report_sha256=sha(DATA/'preparation_report.json'),screening_report_sha256=sha(SCREEN),evaluation_script_sha256=sha(Path(__file__)),model_setup_script_sha256=sha(ROOT/'finetune_whisper_cached.py'),encoder_definition_sha256=sha(ROOT/'test_whisper_accent_local.py'),transformers_version=transformers.__version__,class_order=list(LABELS),threads=args.threads,preprocessing='official 30-second FP32 Whisper feature extraction; no crop or normalization change',decision='argmax all 3 logits',reporting='separate corpora, no pooled acceptance score; all warnings retained; 2000 stratified speaker bootstrap replicates seed42',limitations=LIMITATIONS)
    OUT.mkdir(parents=True,exist_ok=True); freeze_path=OUT/'frozen_protocol.json'; progress=OUT/'progress.json'; report=OUT/'report.json'
    if freeze_path.exists(): require(js(freeze_path)==freeze,'Frozen protocol mismatch; do not overwrite')
    else:
        require(not progress.exists() and not report.exists(),'Untracked results'); save(freeze_path,freeze)
    if report.exists(): print('Evaluation already completed:',report); return
    frozen_hash=sha(freeze_path)
    records=[]
    if progress.exists():
        saved=js(progress); require(saved['freeze_sha256']==frozen_hash,'Progress protocol mismatch'); records=saved['predictions']
        require(len(records)<=len(rows),'Progress count invalid')
        for i,r in enumerate(records):
            x=rows[i]; require(r['index']==i and r['recording_id']==x['recording_id'] and r['wav_sha256']==x['wav_sha256'] and r['truth']==x['accent'] and r['dataset']==x['dataset'] and r['speaker_id']==x['speaker_id'],'Progress row mismatch')
            prob=np.array([r['prob_'+k] for k in LABELS]); require(np.isfinite(prob).all() and (prob>=0).all() and abs(prob.sum()-1)<1e-5 and r['prediction']==LABELS[int(prob.argmax())],'Progress probability mismatch')
    # Check all current candidate files, including completed ones on resume, before inference.
    for x in rows: require(sha(Path(x['audio_path']))==x['wav_sha256'],'Candidate WAV changed: '+x['recording_id'])
    print(f'Frozen protocol: PASS | 4020 WAV hashes: PASS | epoch 7: PASS | threads {args.threads}',flush=True)
    print(f'Already evaluated: {len(records)}/4020 | all three classes enabled',flush=True)
    initial=len(records); run_start=time.perf_counter()
    def persist(): save(progress,dict(freeze_sha256=frozen_hash,predictions=records))
    try:
        with m.torch.inference_mode():
            for i in range(initial,len(rows)):
                x=rows[i]; p=Path(x['audio_path']); audio,sr=m.sf.read(p,dtype='float32')
                require(sr==16000 and audio.ndim==1 and 0<len(audio)<=480000 and np.isfinite(audio).all(),'Invalid audio: '+x['recording_id'])
                features=fe(audio,sampling_rate=sr,return_tensors='pt').input_features
                require(tuple(features.shape)==(1,80,3000),'Feature shape mismatch')
                logits=model(features); require(tuple(logits.shape)==(1,3) and bool(m.torch.isfinite(logits).all()),'Invalid logits')
                probs=logits.softmax(-1)[0].tolist(); pred=LABELS[int(np.argmax(probs))]
                records.append(dict(index=i,dataset=x['dataset'],recording_id=x['recording_id'],speaker_id=x['speaker_id'],wav_sha256=x['wav_sha256'],truth=x['accent'],prediction=pred,**{'prob_'+k:v for k,v in zip(LABELS,probs)}))
                if (i+1)%25==0 or i+1==len(rows):
                    persist(); elapsed=time.perf_counter()-run_start; rate=elapsed/(i+1-initial)
                    print(f'Saved {i+1}/4020 | {elapsed:.1f}s this run | {rate:.2f}s/clip | estimated remaining {(len(rows)-i-1)*rate/60:.1f} min',flush=True)
    except BaseException:
        persist(); raise
    persist()
    results={d:summarize([r for r in records if r['dataset']==d]) for d in ('cv21','slr83')}
    writecsv(OUT/'predictions.csv',records)
    result=dict(status='EVALUATION_COMPLETE',frozen_protocol_sha256=frozen_hash,recordings_evaluated=len(records),experiments=results,english_recall_slr83_minus_cv21=results['slr83']['per_class']['english']['recall']-results['cv21']['per_class']['english']['recall'],pretraining_overlap_verified=False,slr83_cross_corpus_speaker_overlap_verified=False,three_accent_acceptance_established=False,limitations=LIMITATIONS,elapsed_seconds_this_run=round(time.perf_counter()-start,1))
    save(report,result); print(json.dumps(result,indent=2)); print('Results:',OUT); print('Status: EVALUATION COMPLETE (execution, not acceptance claim)')

if __name__=='__main__': main()
