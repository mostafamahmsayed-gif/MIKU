"""Diagnostic-only speaker-level score aggregation of saved epoch-7 SLR83 predictions.
Run in accent_evaluation with the existing venv_whisper_accent. No model inference.
Requires investigate_miku_whisper_v2.py and evaluate_miku_fresh_4020.py alongside it.
"""
from collections import defaultdict
from pathlib import Path
import numpy as np
import investigate_miku_whisper_v2 as audit
import evaluate_miku_fresh_4020 as ev

OUT = ev.ROOT / 'results/miku_multi_utterance_diagnostic_v1'
CLASSES = tuple(ev.LABELS)
KS = tuple(range(1, 7))
TRIALS = 1000
BOOT = 4000
SEED = 42
GROUPS = ('english', 'scottish')
METHODS = ('probability_average', 'majority_vote')

def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)

def sample_speaker(rows, rng, trials=TRIALS):
    rows = sorted(rows, key=lambda r: r['recording_id'])
    probs = np.array([audit.prob(r) for r in rows], dtype=np.float64)
    duration = np.array([float(r['duration_seconds']) for r in rows])
    n = len(rows)
    require(n >= max(KS), 'Insufficient recordings for matched sampling')
    require(np.isfinite(duration).all() and (duration > 0).all() and (duration <= 30).all(), 'Invalid durations')
    require(len({r['recording_id'] for r in rows}) == n and len({r['truth'] for r in rows}) == 1, 'Invalid speaker grouping')
    # Uniform random ordered samples without replacement. Same nested prefixes for all k and both methods.
    idx = np.argsort(rng.random((trials, n)), axis=1)[:, :max(KS)]
    p = probs[idx]
    cumulative = np.cumsum(p, axis=1)
    vote = np.cumsum(np.eye(len(CLASSES), dtype=np.int32)[p.argmax(axis=2)], axis=1)
    tied = vote == vote.max(axis=2, keepdims=True)
    majority = np.where(tied, cumulative, -np.inf).argmax(axis=2)
    averaged = cumulative.argmax(axis=2)
    truth = CLASSES.index(rows[0]['truth'])
    require(np.array_equal(averaged[:, 0], majority[:, 0]), 'Single-clip predictions disagree')
    return dict(truth=truth, n=n, exact_baseline=float(np.mean(probs.argmax(axis=1) == truth)),
                duration=np.cumsum(duration[idx], axis=1), tie=tied.sum(axis=2)>1,
                predictions={'probability_average': averaged, 'majority_vote': majority})

def evaluate(rows, trials=TRIALS, boot=BOOT):
    by = defaultdict(list)
    for r in rows:
        if r['dataset'] == 'slr83':
            require(r['truth'] in GROUPS, 'Unexpected SLR83 class')
            by[(r['truth'], r['speaker_id'])].append(r)
    require({c:sum(k[0]==c for k in by) for c in GROUPS} == {'english':57,'scottish':17}, 'Unexpected speaker counts')
    require({c:sum(len(z) for k,z in by.items() if k[0]==c) for c in GROUPS} == {'english':510,'scottish':510}, 'Unexpected recording counts')
    rng = np.random.default_rng(SEED)
    data = {k:sample_speaker(z, rng, trials) for k,z in sorted(by.items())}
    bootstrap_rng = np.random.default_rng(SEED+1)
    groups = {c:[v for k,v in data.items() if k[0]==c] for c in GROUPS}
    indices = {c:bootstrap_rng.integers(len(z),size=(boot,len(z))) for c,z in groups.items()}
    summary=[]; per_speaker=[]
    for (c,sid),v in data.items():
        for k in KS:
            for method in METHODS:
                pred=v['predictions'][method][:,k-1]
                per_speaker.append(dict(accent=c,speaker_id=sid,available_recordings=v['n'],k=k,method=method,
                   expected_accuracy=float(np.mean(pred==v['truth'])),exact_single_recording_accuracy=v['exact_baseline'],
                   mean_total_seconds=float(v['duration'][:,k-1].mean())))
    for k in KS:
        duration={c:np.stack([v['duration'][:,k-1] for v in z]) for c,z in groups.items()}
        for method in METHODS:
            rates={}; boots={}; diffs={}; trial_rates={}; matrices={}
            for c,z in groups.items():
                preds=np.stack([v['predictions'][method][:,k-1] for v in z]); truth=CLASSES.index(c)
                correct=preds==truth
                baseline=np.stack([v['predictions'][method][:,0]==truth for v in z])
                rates[c]=correct.mean(axis=1); trial_rates[c]=correct.mean(axis=0)
                boots[c]=rates[c][indices[c]].mean(axis=1)
                diffs[c]=(correct.astype(float)-baseline.astype(float)).mean(axis=1)[indices[c]].mean(axis=1)
                matrices[c]=np.array([(preds==i).sum(axis=0).mean() for i in range(3)])
                d=duration[c]
                summary.append(dict(group=c,k=k,method=method,speakers=len(z),
                  expected_accuracy=float(rates[c].mean()),exact_single_clip_baseline=float(np.mean([v['exact_baseline'] for v in z])),
                  paired_gain_vs_sampled_k1=float((correct.astype(float)-baseline.astype(float)).mean()),
                  speaker_bootstrap_ci_low=float(np.quantile(boots[c],.025)),speaker_bootstrap_ci_high=float(np.quantile(boots[c],.975)),
                  paired_gain_ci_low=float(np.quantile(diffs[c],.025)),paired_gain_ci_high=float(np.quantile(diffs[c],.975)),
                  trial_accuracy_p05=float(np.quantile(trial_rates[c],.05)),trial_accuracy_p95=float(np.quantile(trial_rates[c],.95)),
                  mean_total_seconds=float(d.mean()),duration_p95_seconds=float(np.quantile(d,.95)),
                  fraction_over_30_seconds=float(np.mean(d>30)),
                  vote_tie_fraction=float(np.mean([v['tie'][:,k-1].mean() for v in z])) if method=='majority_vote' else None,
                  expected_predicted_american=float(matrices[c][0]),expected_predicted_english=float(matrices[c][1]),expected_predicted_scottish=float(matrices[c][2])))
            # Equal weighting of the two supported accents; not a three-class acceptance score.
            a,b=GROUPS; combined=(trial_rates[a]+trial_rates[b])/2; cb=(boots[a]+boots[b])/2; cd=(diffs[a]+diffs[b])/2
            pair=[r for r in summary if r['k']==k and r['method']==method and r['group'] in GROUPS]
            dd=np.concatenate([duration[a].ravel(),duration[b].ravel()]); weights=np.concatenate([np.full(duration[c].size,0.5/duration[c].size) for c in GROUPS])
            order=np.argsort(dd); p95=dd[order[np.searchsorted(np.cumsum(weights[order]),.95)]]
            summary.append(dict(group='balanced_two_accent',k=k,method=method,speakers=74,expected_accuracy=float(combined.mean()),
              exact_single_clip_baseline=float(np.mean([r['exact_single_clip_baseline'] for r in pair])),
              paired_gain_vs_sampled_k1=float(np.mean([r['paired_gain_vs_sampled_k1'] for r in pair])),
              speaker_bootstrap_ci_low=float(np.quantile(cb,.025)),speaker_bootstrap_ci_high=float(np.quantile(cb,.975)),
              paired_gain_ci_low=float(np.quantile(cd,.025)),paired_gain_ci_high=float(np.quantile(cd,.975)),
              trial_accuracy_p05=float(np.quantile(combined,.05)),trial_accuracy_p95=float(np.quantile(combined,.95)),
              mean_total_seconds=float(np.mean([r['mean_total_seconds'] for r in pair])),duration_p95_seconds=float(p95),
              fraction_over_30_seconds=float(np.mean([r['fraction_over_30_seconds'] for r in pair])),
              vote_tie_fraction=float(np.mean([r['vote_tie_fraction'] for r in pair])) if method=='majority_vote' else None,
              expected_predicted_american=float(matrices[a][0]+matrices[b][0]),expected_predicted_english=float(matrices[a][1]+matrices[b][1]),expected_predicted_scottish=float(matrices[a][2]+matrices[b][2])))
    return summary,per_speaker

def main():
    rows,sig=audit.get_data()
    require(sig['predictions']=='d7205ca4b33be7b4e87e7a29fb4271beeb5a602ecf5f260d0cf33c5c9d2371fc','Predictions differ from audited file')
    OUT.mkdir(parents=True,exist_ok=True)
    protocol=dict(source_signature=sig,script_sha256=ev.sha(Path(__file__)),ks=list(KS),trials=TRIALS,bootstrap=BOOT,seed=SEED,
        classes=list(CLASSES),groups=list(GROUPS),sampling='nested uniform samples without replacement within the same speaker, equal speaker weights within accent',
        methods=list(METHODS),majority_ties='highest summed probability among tied labels; remaining exact ties use fixed class order',
        reporting='speaker bootstrap of each speaker expected accuracy; paired gain using same sampled first utterance; two-accent balanced macro only',
        diagnostic_only=True,limitations=['Reuses evaluated SLR83 speakers; no new acceptance evidence.','Only 17 Scottish and 57 Southern English speaker IDs. No multi-utterance American data.','No concatenated audio or new inference; duration is summed input duration, not a latency measurement.','Bootstrap describes speaker sampling uncertainty conditional on observed clips; trial percentiles are not confidence intervals.','Pretraining and cross-corpus speaker identity overlap unverified.'])
    p=OUT/'protocol.json'
    if p.exists(): require(ev.js(p)==protocol,'Existing protocol differs; preserve old output')
    else: ev.save(p,protocol)
    print('Frozen source predictions and protocol: PASS | 74 SLR83 speakers | no inference',flush=True)
    summary,speakers=evaluate(rows)
    ev.writecsv(OUT/'aggregation_summary.csv',summary); ev.writecsv(OUT/'speaker_aggregation.csv',speakers)
    ev.save(OUT/'report.json',dict(status='AGGREGATION_DIAGNOSTIC_COMPLETE',protocol_sha256=ev.sha(p),summary=summary,limitations=protocol['limitations']))
    for k in KS:
        for method in METHODS:
            r=[x for x in summary if x['k']==k and x['method']==method]
            z={x['group']:x for x in r}; q=z['balanced_two_accent']
            print(f"k={k} {method:20s} | English {z['english']['expected_accuracy']:.2%} | Scottish {z['scottish']['expected_accuracy']:.2%} | balanced {q['expected_accuracy']:.2%} | mean {q['mean_total_seconds']:.2f}s | >30s {q['fraction_over_30_seconds']:.2%}")
    print('Results:',OUT)
    print('Status: AGGREGATION_DIAGNOSTIC_COMPLETE | no inference or tuning')

if __name__=='__main__':
    main()
