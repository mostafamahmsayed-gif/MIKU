import os
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import sys, json, time, hashlib
from pathlib import Path
import torch
import soundfile as sf
from safetensors.torch import load_file
from transformers import WhisperConfig, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoder
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
DIR=ROOT/'models/whisper_accent_selective'
CKPT=DIR/'encoder_accent.safetensors'
EXPECTED='b8b88e132d46eb23a6df40b024f8f64d16f2f9837cc79affe7bd7184a72a7f76'

# Exact inference operations from the supplied official encoder.py and module.py.
class MultiHeadAttentionPooling(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.seeds=nn.Parameter(torch.empty(1,dim))
        self.mha=nn.MultiheadAttention(dim,heads,batch_first=True)
    def forward(self,x):
        q=self.seeds.unsqueeze(0).expand(x.shape[0],-1,-1)
        return self.mha(q,x,x,need_weights=False,is_causal=False)[0].squeeze(1)

class AccentClassifier(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.layer_weights=nn.Parameter(torch.ones(c.encoder_layers+1)/(c.encoder_layers+1))
        self.projector=nn.Linear(c.d_model,c.accent_proj_size)
        self.mhap=MultiHeadAttentionPooling(c.accent_proj_size,c.accent_attention_heads)
        self.classifier=nn.Linear(c.accent_proj_size,c.num_accents)
    def forward(self,states):
        assert len(states)==len(self.layer_weights)
        x=(torch.stack(states,dim=1)*F.softmax(self.layer_weights,dim=-1).view(-1,1,1)).sum(dim=1)
        return self.classifier(self.mhap(self.projector(x)))

class EncoderOnly(WhisperEncoder):
    def __init__(self,c):
        super().__init__(c)
        self.accent_classifier=AccentClassifier(c)
    def forward(self,features):
        out=super().forward(features,output_hidden_states=True,return_dict=True)
        return self.accent_classifier(out.hidden_states)

def main():
    torch.set_num_threads(2)
    with CKPT.open('rb') as f:
        h=hashlib.file_digest(f,'sha256').hexdigest()
    assert h==EXPECTED, f'Checkpoint SHA mismatch: {h}'
    cfg=json.loads((DIR/'config.json').read_text())
    labels={v:k for k,v in cfg['accent_to_id'].items()}
    assert [labels[i] for i in (0,1,2)]==['english','american','scottish']
    cfg.pop('model_type',None)
    c=WhisperConfig(**cfg)
    # Explicitly attach custom fields even if config library handles extras differently.
    for k in ('accent_proj_size','accent_attention_heads','num_accents'):
        setattr(c,k,cfg[k])
    model=EncoderOnly(c)
    raw=load_file(str(CKPT),device='cpu')
    assert len(raw)==197 and all(k.startswith('model.encoder.') for k in raw)
    state={k.removeprefix('model.encoder.'):v for k,v in raw.items()}
    model.load_state_dict(state,strict=True)
    del raw,state
    model.eval()
    print('Checkpoint SHA256: PASS\nStrict weight loading: PASS',flush=True)
    print('Parameters:',sum(p.numel() for p in model.parameters()),flush=True)
    fe=WhisperFeatureExtractor(**json.loads((DIR/'processor_config.json').read_text())['feature_extractor'])
    paths=[Path(p) for p in sys.argv[1:]]
    if not paths:
        import csv
        base=ROOT/'dataset_independent_test_600'
        with (base/'verified_metadata.csv').open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.DictReader(f))
        for accent in ('american','british'):
            row=next(r for r in rows if r['accent']==accent and r.get('quality_status')=='CLEAR')
            p=base/row['path']
            print('Smoke-test reference label:',accent,p.name)
            paths.append(p)
    for path in paths:
        audio,sr=sf.read(path,dtype='float32')
        if sr!=16000 or audio.ndim!=1:
            raise ValueError(f'{path}: expected 16 kHz mono WAV')
        if not len(audio) or len(audio)>480000:
            raise ValueError(f'{path}: expected nonempty audio <=30 seconds')
        start=time.perf_counter()
        features=fe(audio,sampling_rate=sr,return_tensors='pt').input_features
        with torch.inference_mode():
            logits=model(features)
            assert logits.shape==(1,23) and torch.isfinite(logits).all()
            full=logits.softmax(-1)[0]
            restricted=logits[0,[1,0,2]].softmax(-1)
        print('\nRecording:',path.name,'| seconds:',round(len(audio)/sr,2))
        print('23-class top 5:',[(labels[int(i)],round(float(v)*100,2)) for v,i in zip(*full.topk(5))])
        print('3-class probabilities (%):',dict(zip(('american','english','scottish'),[round(float(x)*100,2) for x in restricted])))
        print('3-class prediction:',('american','english','scottish')[int(restricted.argmax())])
        print('Inference seconds:',round(time.perf_counter()-start,3),flush=True)
    print('\nStatus: INFERENCE SMOKE TEST PASS (not an accuracy evaluation)')

if __name__=='__main__': main()
