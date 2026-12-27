from pathlib import Path
import ast, hashlib, json, time
import numpy as np
import pandas as pd
import soundfile as sf
import torch, torchaudio
if not hasattr(torchaudio, 'list_audio_backends'):
    torchaudio.list_audio_backends = lambda: ['soundfile']
from speechbrain.lobes.features import Fbank
from speechbrain.processing.features import InputNormalization
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN, Classifier
from sklearn.metrics import confusion_matrix, f1_score

P=Path('models/commonaccent_ecapa'); D=Path('dataset_independent_test_600'); O=Path('results/commonaccent_exploratory_600')
C=['american','australian','british']
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    torch.set_num_threads(2)
    for f in ['embedding_model.ckpt','classifier.ckpt','accent_encoder.txt','hyperparams.yaml']:
        if not (P/f).is_file(): raise FileNotFoundError(P/f)
    h=sha(P/'embedding_model.ckpt'); print('CommonAccent encoder SHA256:',h)
    assert h!=sha(Path('models/ecapa/embedding_model.ckpt')), 'Original encoder mistakenly reused'
    labels={}
    for line in (P/'accent_encoder.txt').read_text(encoding='utf-8-sig').splitlines():
        if line.startswith('==='): break
        if '=>' in line:
            a,b=line.split('=>',1); labels[int(b.strip())]=ast.literal_eval(a.strip())
    assert set(labels)==set(range(16))
    idx=[next(i for i,v in labels.items() if v==s) for s in ['us','australia','england']]
    print('Label mapping:',labels,flush=True)
    enc=ECAPA_TDNN(input_size=80,activation=torch.nn.LeakyReLU,channels=[1024,1024,1024,1024,3072],kernel_sizes=[5,3,3,3,1],dilations=[1,2,3,4,1],attention_channels=128,lin_neurons=192).eval()
    clf=Classifier(input_size=192,out_neurons=16).eval()
    enc.load_state_dict(torch.load(P/'embedding_model.ckpt',map_location='cpu',weights_only=True),strict=True)
    clf.load_state_dict(torch.load(P/'classifier.ckpt',map_location='cpu',weights_only=True),strict=True)
    fb=Fbank(n_mels=80).eval(); norm=InputNormalization(norm_type='sentence',std_norm=False).eval()
    m=pd.read_csv(D/'verified_metadata.csv'); assert len(m)==600 and m.accent.value_counts().to_dict()==dict.fromkeys(C,200)
    O.mkdir(parents=True,exist_ok=True); start=time.perf_counter(); scores=[]; embeddings=[]
    with torch.inference_mode():
        for j,r in enumerate(m.itertuples(index=False),1):
            x,sr=sf.read(D/r.path,dtype='float32'); assert sr==16000 and x.ndim==1 and np.isfinite(x).all()
            lens=torch.ones(1); e=enc(norm(fb(torch.from_numpy(x)[None,:]),lens),lens)
            s=clf(e).reshape(16).cpu().numpy(); assert np.isfinite(s).all()
            scores.append(s); embeddings.append(e.reshape(192).cpu().numpy())
            if j==1 or j%25==0: print(f'Processed {j}/600 | {time.perf_counter()-start:.1f}s',flush=True)
    s=np.stack(scores); np.save(O/'embeddings.npy',np.stack(embeddings)); np.save(O/'raw_scores_16.npy',s)
    m['prediction_16']=[labels[i] for i in s.argmax(1)]
    m['prediction_3']=[C[i] for i in s[:,idx].argmax(1)]
    for i,v in labels.items(): m['score_'+v]=s[:,i]
    m['correct_16']=m.prediction_16.eq(m.accent.map(dict(zip(C,['us','australia','england']))))
    m['correct_3']=m.prediction_3.eq(m.accent)
    m.to_csv(O/'predictions.csv',index=False)
    report={'encoder_sha256':h,'classifier_sha256':sha(P/'classifier.ckpt'),'exploratory_only':True,'pretraining_overlap_not_verified':True,'elapsed_seconds':time.perf_counter()-start}
    for mode in ['16','3']:
        correct=m['correct_'+mode]; recall={c:float(correct[m.accent.eq(c)].mean()) for c in C}
        report[mode]={'accuracy':float(correct.mean()),'recall':recall,'minimum_recall':min(recall.values()),'all_accents_ge80':min(recall.values())>=.8}
    cm=confusion_matrix(m.accent,m.prediction_3,labels=C); report['3']['macro_f1']=float(f1_score(m.accent,m.prediction_3,labels=C,average='macro')); report['3']['confusion_matrix']=cm.tolist()
    pd.DataFrame(cm,index=C,columns=C).to_csv(O/'confusion_matrix_3.csv')
    (O/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); print(json.dumps(report,indent=2)); print('Results:',O.resolve()); print('Status: PASS')
if __name__=='__main__': main()
