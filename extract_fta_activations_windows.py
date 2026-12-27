"""MIKU FT-A CPU cache, using only the verified local train/validation ZIP."""
from pathlib import Path
import hashlib
import io
import json
import os
import time
import zipfile

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio
if not hasattr(torchaudio, 'list_audio_backends'):
    torchaudio.list_audio_backends = lambda: ['soundfile']
import speechbrain
from speechbrain.lobes.features import Fbank
from speechbrain.processing.features import InputNormalization
from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN

ROOT = Path.cwd()
TRANSFER = ROOT / 'finetuning_transfer_4047_701515'
ZIP = TRANSFER / 'MIKU_4047_701515_Fine_Tuning_Transfer.zip'
EXPECTED_SHA = '3f99e3104a1134def112a7211bb649daec74ea41205a7db8bb77034f502c4eee'
CACHE = ROOT / 'activation_cache' / 'ft_a_cpu_4047_701515'
CHUNKS = CACHE / 'chunks'
REPORT = ROOT / 'results' / 'ft_a_cpu_windows_activation_extraction.json'
TOTAL, CHUNK_SIZE, DIM = 3440, 25, 6144
MAPPING = {'american': 0, 'australian': 1, 'british': 2}
COS_MIN, ERR_MAX = 0.99999, 0.001
THREADS = 2


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(p, data):
    temp = p.with_name(p.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, p)


def atomic_array(p, data):
    temp = p.with_name(p.name + '.tmp')
    with temp.open('wb') as f:
        np.save(f, data, allow_pickle=False)
    os.replace(temp, p)


def metrics(actual, expected):
    a = np.asarray(actual, dtype=np.float64).reshape(-1)
    b = np.asarray(expected, dtype=np.float64).reshape(-1)
    assert a.shape == b.shape == (192,)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    an, bn = np.linalg.norm(a), np.linalg.norm(b)
    assert an > 0 and bn > 0
    return float(np.clip(np.dot(a, b) / (an * bn), -1, 1)), float(np.linalg.norm(a-b)/bn)


def check_metrics(c, e, context):
    assert c >= COS_MIN and e <= ERR_MAX, (context, c, e)


def save_chunk(path, **arrays):
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)
    sidecar = path.with_suffix('.sha256')
    tmp = sidecar.with_name(sidecar.name + '.tmp')
    tmp.write_text(sha_file(path) + '\n', encoding='ascii')
    os.replace(tmp, sidecar)


def main():
    start = time.perf_counter()
    torch.set_num_threads(THREADS)
    torch.manual_seed(42)
    print('='*65+'\nMIKU - FT-A WINDOWS CPU ACTIVATION EXTRACTION\n'+'='*65, flush=True)
    print('PyTorch:', torch.__version__, '| SpeechBrain:', speechbrain.__version__)
    print('Device: CPU | Threads:', torch.get_num_threads())
    assert ZIP.is_file(), ZIP
    sidecar = ZIP.with_suffix('.zip.sha256')
    transfer_report = json.loads((TRANSFER/'transfer_report.json').read_text(encoding='utf-8'))
    assert transfer_report['status'] == 'PASS'
    assert transfer_report['archive_sha256'] == EXPECTED_SHA
    assert sidecar.read_text().split()[0] == EXPECTED_SHA
    assert sha_file(ZIP) == EXPECTED_SHA, 'ZIP integrity failed'
    print('Transfer archive SHA256: PASS', flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    CHUNKS.mkdir(exist_ok=True)
    REPORT.parent.mkdir(exist_ok=True)

    with zipfile.ZipFile(ZIP) as z:
        transfer = json.loads(z.read('transfer_manifest.json'))
        assert transfer['status'] == 'PASS'
        assert transfer['training_recordings'] == 2833
        assert transfer['validation_recordings'] == 607
        assert transfer['excluded_test_recordings'] == 607
        assert transfer['test_audio_included'] is False
        assert transfer['test_embeddings_included'] is False
        assert transfer['encoder_fine_tuned'] is False
        assert transfer['embedding_normalization'] is False
        entries = {e['archive_path']: e for e in transfer['files']}
        assert len(entries) == len(transfer['files'])
        assert set(z.namelist()) == set(entries) | {'transfer_manifest.json'}
        assert len(z.namelist()) == len(entries)+1

        def read_verified(name):
            b = z.read(name)
            assert len(b) == entries[name]['size_bytes'], name
            assert sha_bytes(b) == entries[name]['sha256'], name
            return b

        meta_name = 'metadata/train_validation_metadata.csv'
        emb_name = 'metadata/original_embeddings.npy'
        m = pd.read_csv(io.BytesIO(read_verified(meta_name)), dtype=str, keep_default_na=False)
        def arr(name):
            return np.load(io.BytesIO(read_verified('metadata/'+name)), allow_pickle=False)
        original = arr('original_embeddings.npy')
        labels = arr('labels.npy')
        speakers = arr('speaker_ids.npy').astype(str)
        splits = arr('splits.npy').astype(str)
        assert json.loads(read_verified('metadata/label_mapping.json')) == MAPPING
        assert len(m) == TOTAL and m.embedding_index.astype(int).tolist() == list(range(TOTAL))
        assert original.shape == (TOTAL, 192) and original.dtype == np.float32
        assert np.isfinite(original).all() and (np.linalg.norm(original, axis=1)>0).all()
        assert np.array_equal(labels, m.accent.map(MAPPING).to_numpy())
        assert np.array_equal(speakers, m.source_client_id.to_numpy(dtype=str))
        assert np.array_equal(splits, m.split.to_numpy(dtype=str))
        assert m.split.value_counts().to_dict() == {'train':2833, 'validation':607}
        assert m.groupby('split').source_client_id.nunique().to_dict() == {'train':1370,'validation':330}
        assert m.groupby('source_client_id').split.nunique().max() == 1
        assert m.groupby('source_client_id').accent.nunique().max() == 1
        assert m.source_clip.is_unique and m.wav_sha256.is_unique and m.package_audio_path.is_unique
        assert set(m.package_audio_path) == {n for n in entries if n.startswith('audio/')}
        assert all(entries[r.package_audio_path]['sha256'] == r.wav_sha256 for r in m.itertuples())
        print('Training/validation identity and speaker independence: PASS')
        print('Training: 2833 | Validation: 607 | Test included: 0')
        checkpoint_name = 'pretrained_model/embedding_model.ckpt'
        checkpoint = read_verified(checkpoint_name)
        assert sha_bytes(checkpoint) == transfer['checkpoint_sha256']
        state = torch.load(io.BytesIO(checkpoint), map_location='cpu', weights_only=True)
        del checkpoint
        fbank = Fbank(n_mels=80)
        norm = InputNormalization(norm_type='sentence', std_norm=False)
        ecapa = ECAPA_TDNN(input_size=80, channels=[1024,1024,1024,1024,3072],
                          kernel_sizes=[5,3,3,3,1], dilations=[1,2,3,4,1],
                          attention_channels=128, lin_neurons=192)
        ecapa.load_state_dict(state, strict=True)
        for module in (fbank, norm, ecapa):
            module.eval()
            for p in module.parameters():
                p.requires_grad_(False)
        assert sum(p.numel() for p in ecapa.parameters()) == 20767552
        assert sum(p.numel() for p in ecapa.fc.parameters()) == 1179840
        print('Original ECAPA strict loading: PASS', flush=True)
        settings = {'dataset':'MIKU_4047_701515','stage':'ft_a_windows_cpu_activation_extraction',
                    'recordings':TOTAL,'training_recordings':2833,'validation_recordings':607,'test_recordings':0,
                    'activation_shape':[TOTAL,DIM,1],'activation_dtype':'float32','activation_location':'input_to_ecapa_fc',
                    'checkpoint_sha256':transfer['checkpoint_sha256'],'metadata_sha256':entries[meta_name]['sha256'],
                    'original_embeddings_sha256':entries[emb_name]['sha256'],'archive_sha256':EXPECTED_SHA,
                    'torch_version':str(torch.__version__),'speechbrain_version':str(speechbrain.__version__),
                    'cpu_threads':THREADS,'chunk_size':CHUNK_SIZE,'embedding_normalization':False,'audio_augmentation':False}
        settings_path = CACHE/'cache_settings.json'
        if settings_path.exists():
            assert json.loads(settings_path.read_text()) == settings, 'Cache configuration differs; use the same environment.'
        else:
            assert not list(CHUNKS.glob('*.npz'))
            atomic_json(settings_path, settings)

        # Capture exactly the tensor entering the final trainable projection.
        def extract(i):
            row = m.iloc[i]
            b = read_verified(row.package_audio_path)
            info = sf.info(io.BytesIO(b))
            assert info.samplerate == 16000 and info.channels == 1 and info.subtype == 'PCM_16' and info.frames > 0
            audio, rate = sf.read(io.BytesIO(b), dtype='float32')
            assert rate == 16000 and audio.ndim == 1 and np.isfinite(audio).all()
            captured = []
            def hook(module, args):
                captured.append(args[0].detach().cpu().numpy().copy())
            handle = ecapa.fc.register_forward_pre_hook(hook)
            try:
                with torch.inference_mode():
                    w = torch.from_numpy(audio).unsqueeze(0)
                    lengths = torch.ones(1)
                    embedding = ecapa(norm(fbank(w), lengths), lengths).reshape(-1).cpu().numpy()
            finally:
                handle.remove()
            assert len(captured) == 1
            a = captured[0]
            assert a.shape == (1,DIM,1) and a.dtype == np.float32 and np.isfinite(a).all()
            c,e = metrics(embedding, original[i])
            check_metrics(c,e,row.source_clip)
            with torch.inference_mode():
                reconstructed = ecapa.fc(torch.from_numpy(a)).reshape(-1).cpu().numpy()
            pc,pe = metrics(reconstructed,embedding)
            check_metrics(pc,pe,row.source_clip)
            return a[0],c,e,pe

        refs = json.loads(read_verified('metadata/reference_indices.json'))['indices']
        assert len(refs)==len(set(refs))==6
        assert all(splits[i]=='train' for i in refs)
        assert m.iloc[refs].accent.value_counts().to_dict()==dict.fromkeys(MAPPING,2)
        print('\nREFERENCE VERIFICATION')
        for i in refs:
            _,c,e,_=extract(i)
            print(f'{m.iloc[i].accent} | {m.iloc[i].source_clip} | cosine {c:.10f} | error {e:.10f} | PASS',flush=True)
        print('Reference reproduction: PASS\n',flush=True)
        acts=np.empty((TOTAL,DIM,1),dtype=np.float32)
        cos=np.empty(TOTAL,dtype=np.float64)
        errs=np.empty(TOTAL,dtype=np.float64)
        proj=np.empty(TOTAL,dtype=np.float64)
        done=np.zeros(TOTAL,dtype=bool)
        new=cached=0
        extraction_start=time.perf_counter()
        for first in range(0,TOTAL,CHUNK_SIZE):
            last=min(first+CHUNK_SIZE,TOTAL)
            idx=np.arange(first,last,dtype=np.int64)
            path=CHUNKS/f'chunk_{first:04d}_{last:04d}.npz'
            hash_path=path.with_suffix('.sha256')
            wav_hashes=m.iloc[idx].wav_sha256.to_numpy(dtype=str)
            if path.exists() and hash_path.exists() and sha_file(path)==hash_path.read_text().strip():
                with np.load(path,allow_pickle=False) as data:
                    assert np.array_equal(data['indices'],idx)
                    assert np.array_equal(data['wav_hashes'],wav_hashes)
                    a=data['activations']; c=data['cosines']; e=data['relative_errors']; p=data['projection_errors']
                assert a.shape==(len(idx),DIM,1) and a.dtype==np.float32 and np.isfinite(a).all()
                for v in (c,e,p):
                    assert v.shape==(len(idx),) and np.isfinite(v).all()
                assert (c>=COS_MIN).all() and ((e>=0)&(e<=ERR_MAX)).all() and ((p>=0)&(p<=ERR_MAX)).all()
                with torch.inference_mode():
                    rebuilt=ecapa.fc(torch.from_numpy(a)).reshape(len(idx),192).cpu().numpy()
                for j,i in enumerate(idx):
                    check_metrics(*metrics(rebuilt[j],original[i]),int(i))
                acts[first:last],cos[first:last],errs[first:last],proj[first:last]=a,c,e,p
                cached+=len(idx)
            else:
                # Interrupted or damaged writes are recomputed, never silently trusted.
                for i in idx:
                    acts[i],cos[i],errs[i],proj[i]=extract(int(i))
                    new+=1
                save_chunk(path, indices=idx, activations=acts[first:last], cosines=cos[first:last],
                           relative_errors=errs[first:last],projection_errors=proj[first:last],wav_hashes=wav_hashes)
            done[first:last]=True
            elapsed=time.perf_counter()-extraction_start
            print(f'Processed {last}/{TOTAL} | {100*last/TOTAL:.2f}% | New: {new} | Cached: {cached} | Elapsed: {elapsed:.1f}s | Saved: PASS',flush=True)
        assert done.all() and new+cached==TOTAL
        assert np.isfinite(acts).all() and np.isfinite(cos).all() and np.isfinite(errs).all() and np.isfinite(proj).all()
        assert cos.min()>=COS_MIN and errs.max()<=ERR_MAX and proj.max()<=ERR_MAX
        for name,tensor in ecapa.state_dict().items():
            assert torch.equal(tensor.cpu(),state[name]),name
        assert set(ecapa.state_dict())==set(state)
        for name,data in {'activations.npy':acts,'original_embeddings.npy':original,'labels.npy':labels,
                          'speaker_ids.npy':speakers,'splits.npy':splits,'projection_errors.npy':proj}.items():
            atomic_array(CACHE/name,data)
            assert np.array_equal(np.load(CACHE/name,allow_pickle=False),data)
        manifest=m.copy()
        manifest['activation_index']=np.arange(TOTAL)
        manifest['activation_dimensions']=DIM
        manifest['reference_cosine']=cos
        manifest['reference_relative_l2_error']=errs
        manifest['projection_reconstruction_error']=proj
        manifest['activation_verified']=True
        tmp=CACHE/'activation_manifest.csv.tmp'
        manifest.to_csv(tmp,index=False)
        os.replace(tmp,CACHE/'activation_manifest.csv')
        atomic_json(CACHE/'label_mapping.json',MAPPING)
        # Retain a local verified original checkpoint for the next training stage.
        checkpoint_path=CACHE/'embedding_model.ckpt'
        if not checkpoint_path.exists() or sha_file(checkpoint_path)!=transfer['checkpoint_sha256']:
            tmp=checkpoint_path.with_suffix('.ckpt.tmp')
            tmp.write_bytes(read_verified(checkpoint_name))
            os.replace(tmp,checkpoint_path)
        assert sha_file(checkpoint_path)==transfer['checkpoint_sha256']
        hashes={name:sha_file(CACHE/name) for name in ['activations.npy','original_embeddings.npy','labels.npy','speaker_ids.npy','splits.npy','projection_errors.npy','activation_manifest.csv','label_mapping.json','cache_settings.json','embedding_model.ckpt']}
        assert sha_file(ZIP)==EXPECTED_SHA
        report={'status':'PASS','stage':'ft_a_windows_cpu_activation_extraction','dataset':'MIKU_4047_701515',
                'execution_device':'cpu','cpu_threads':THREADS,'total_activations':TOTAL,'training_activations':2833,
                'validation_activations':607,'test_activations':0,'training_speaker_ids':1370,'validation_speaker_ids':330,
                'speaker_id_leakage':0,'activation_shape':list(acts.shape),'activation_dtype':str(acts.dtype),
                'activation_bytes':int(acts.nbytes),'activation_size_mb':acts.nbytes/1e6,'newly_extracted':new,'recovered_from_cache':cached,
                'minimum_cosine_similarity':float(cos.min()),'maximum_relative_l2_error':float(errs.max()),
                'maximum_projection_reconstruction_error':float(proj.max()),'checkpoint_sha256':transfer['checkpoint_sha256'],
                'activation_sha256':hashes['activations.npy'],'original_embedding_sha256':hashes['original_embeddings.npy'],
                'activation_manifest_sha256':hashes['activation_manifest.csv'],'metadata_sha256':settings['metadata_sha256'],
                'cache_settings_sha256':hashes['cache_settings.json'],'output_file_hashes':hashes,'transfer_archive_sha256':EXPECTED_SHA,
                'encoder_weights_modified':False,'encoder_buffers_modified':False,'embedding_normalization':False,
                'audio_augmentation':False,'gpu_required':False,'training_completed':False,'test_evaluated':False,
                'additional_test_audio_hash_check':'PENDING','processing_seconds':time.perf_counter()-start}
        atomic_json(REPORT,report)
        print('\n'+'='*65+'\nMIKU - WINDOWS FT-A ACTIVATION REPORT\n'+'='*65)
        print('Total activations:',TOTAL,'| Train: 2833 | Validation: 607 | Test: 0')
        print('Activation shape:',acts.shape,'| Size (MB):',round(acts.nbytes/1e6,4))
        print('Newly extracted:',new,'| Recovered from cache:',cached)
        print('Minimum cosine similarity:',f'{cos.min():.10f}')
        print('Maximum reference relative L2 error:',f'{errs.max():.10f}')
        print('Maximum projection reconstruction error:',f'{proj.max():.10f}')
        print('Original encoder weights and buffers preserved: PASS')
        print('Original ZIP preserved: PASS\nTest evaluated: NO\nTraining completed: NO')
        print('Processing seconds:',round(report['processing_seconds'],2))
        print('Cache:',CACHE,'\nReport:',REPORT,'\nStatus: PASS')


if __name__=='__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('\nInterrupted. Completed chunks remain saved. Rerun the same command to resume.',flush=True)
        raise SystemExit(130)
