import csv, json, time, hashlib
from collections import Counter
from pathlib import Path
from test_whisper_accent_local import (ROOT, DIR, CKPT, EXPECTED, torch, sf, load_file, WhisperConfig, WhisperFeatureExtractor, EncoderOnly)

def main():
    torch.set_num_threads(2)
    with CKPT.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==EXPECTED
    cfg=json.loads((DIR/'config.json').read_text())
    labels={v:k for k,v in cfg['accent_to_id'].items()}
    assert [labels[i] for i in (0,1,2)]==['english','american','scottish']
    cfg.pop('model_type',None)
    c=WhisperConfig(**cfg)
    for k in ('accent_proj_size','accent_attention_heads','num_accents'): setattr(c,k,cfg[k])
    model=EncoderOnly(c)
    raw=load_file(str(CKPT),device='cpu')
    assert len(raw)==197 and all(k.startswith('model.encoder.') for k in raw)
    model.load_state_dict({k.removeprefix('model.encoder.'):v for k,v in raw.items()},strict=True)
    del raw
    model.eval()
    fe=WhisperFeatureExtractor(**json.loads((DIR/'processor_config.json').read_text())['feature_extractor'])
    base=ROOT/'dataset_independent_test_600'
    with (base/'verified_metadata.csv').open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    assert Counter(r['accent'] for r in rows)=={'american':200,'british':200,'australian':200}
    assert len({r['path'] for r in rows})==600
    out=ROOT/'results/whisper_accent_exploratory_600'; out.mkdir(parents=True,exist_ok=True)
    dest=out/'predictions.csv'
    fields=['path','actual','predicted_23','predicted_3','predicted_2','seconds','quality_status']+[f'p23_{labels[i]}' for i in range(23)]+['p3_american','p3_english','p3_scottish']
    results=[]
    if dest.exists():
        with dest.open(newline='',encoding='utf-8') as f: results=list(csv.DictReader(f))
        assert all(r['path']==rows[i]['path'] and r['actual']==rows[i]['accent'] for i,r in enumerate(results))
    print('Strict loading: PASS | Resuming at',len(results),flush=True)
    start=time.perf_counter()
    with dest.open('a' if results else 'w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields)
        if not results: w.writeheader()
        for i,r in enumerate(rows[len(results):],len(results)+1):
            audio,sr=sf.read(base/r['path'],dtype='float32')
            assert sr==16000 and audio.ndim==1 and 0<len(audio)<=480000, r['path']
            t=time.perf_counter()
            features=fe(audio,sampling_rate=sr,return_tensors='pt').input_features
            with torch.inference_mode():
                logits=model(features)[0]; assert logits.shape==(23,) and torch.isfinite(logits).all()
                p=logits.softmax(-1); q=logits[[1,0,2]].softmax(-1)
            d=dict(path=r['path'],actual=r['accent'],predicted_23=labels[int(p.argmax())],predicted_3=['american','english','scottish'][int(q.argmax())],predicted_2=['american','english'][int(q[:2].argmax())],seconds=time.perf_counter()-t,quality_status=r.get('quality_status',''))
            d.update({f'p23_{labels[j]}':float(p[j]) for j in range(23)})
            d.update({f'p3_{k}':float(v) for k,v in zip(['american','english','scottish'],q)})
            w.writerow(d); f.flush(); results.append(d)
            if i%10==0 or i==1: print(f'Processed {i}/600 | {time.perf_counter()-start:.1f}s this run',flush=True)
    report={'exploratory_only':True,'scottish_recall':None,'three_accent_accuracy':None,'supported_recordings':400,'unsupported_australian_recordings':200}
    for mode in ('23','3','2'):
        key='predicted_'+mode
        recall={a:sum(r[key]==label for r in results if r['actual']==a)/200 for a,label in [('american','american'),('british','english')]}
        report[mode]={'recall':recall,'supported_subset_accuracy':sum(recall.values())/2,'prediction_counts_by_actual':{a:dict(Counter(r[key] for r in results if r['actual']==a)) for a in ('american','british','australian')}}
    report['mean_inference_seconds']=sum(float(r['seconds']) for r in results)/600
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2)); print('Results:',out); print('Status: PASS (Scottish accuracy not evaluated)')
if __name__=='__main__': main()
