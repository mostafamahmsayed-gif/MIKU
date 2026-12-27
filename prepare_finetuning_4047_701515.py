"""Build a train/validation-only ECAPA fine-tuning transfer package."""
from pathlib import Path
import hashlib
import json
import time
import zipfile

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path.cwd()
FEATURES = ROOT / 'features_4047_701515'
REPORT = ROOT / 'results/split_4047_701515_report.json'
EXTRACTION = ROOT / 'results/cv26_1959_embedding_extraction.json'
MODEL = ROOT / 'models/ecapa'
OUT = ROOT / 'finetuning_transfer_4047_701515'
MAPPING = {'american': 0, 'australian': 1, 'british': 2}
COUNTS = {'american': {'train':595,'validation':202}, 'australian': {'train':1644,'validation':202}, 'british': {'train':594,'validation':203}}

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''):
            h.update(b)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')

def find_audio(row):
    candidates = [Path(row['audio_path']), Path(row['path'])]
    if row.get('dataset_root'):
        candidates.append(Path(row['dataset_root']) / row['path'])
    for p in candidates:
        if not p.is_absolute():
            p = ROOT / p
        if p.is_file() and sha(p) == row['wav_sha256']:
            return p
    raise RuntimeError(f"No WAV with matching SHA256 for {row['source_clip']}: {candidates}")

def main():
    t = time.perf_counter()
    print('='*65+'\nMIKU - 4047 70/15/15 FINE-TUNING TRANSFER\n'+'='*65)
    report = read_json(REPORT)
    extraction = read_json(EXTRACTION)
    assert report['status'] == extraction['status'] == 'PASS'
    assert report['test_evaluated'] is False
    assert report['encoder_fine_tuned'] is False
    assert report['embedding_normalization'] is False
    assert extraction['reference_reproduction_passed'] is True
    for name, expected in report['output_file_hashes'].items():
        assert sha(FEATURES/name) == expected, name
    m = pd.read_csv(FEATURES/'embedding_manifest.csv', dtype=str, keep_default_na=False)
    X = np.load(FEATURES/'embeddings.npy', allow_pickle=False)
    y = np.load(FEATURES/'labels.npy', allow_pickle=False)
    speakers = np.load(FEATURES/'speaker_ids.npy', allow_pickle=False).astype(str)
    splits = np.load(FEATURES/'splits.npy', allow_pickle=False).astype(str)
    assert X.shape == (4047,192) and X.dtype == np.float32 and np.isfinite(X).all()
    assert len(m) == 4047 and m.embedding_index.astype(int).tolist() == list(range(4047))
    assert np.array_equal(y, m.accent.map(MAPPING).to_numpy())
    assert np.array_equal(speakers, m.source_client_id.to_numpy(dtype=str))
    assert np.array_equal(splits, m.split.to_numpy(dtype=str))
    assert m.source_clip.is_unique and m.wav_sha256.is_unique
    assert m.groupby('source_client_id').split.nunique().max() == 1
    assert m.groupby('source_client_id').accent.nunique().max() == 1
    assert m.split.value_counts().to_dict() == {'train':2833,'validation':607,'test':607}
    keep = np.flatnonzero(np.isin(splits, ['train','validation']))
    d = m.iloc[keep].copy().reset_index(drop=True)
    assert len(d) == 3440
    assert set(d.source_client_id).isdisjoint(speakers[splits=='test'])
    assert set(d.source_clip).isdisjoint(m.loc[m.split=='test','source_clip'])
    assert set(d.wav_sha256).isdisjoint(m.loc[m.split=='test','wav_sha256'])
    assert d.groupby('split').source_client_id.nunique().to_dict() == {'train':1370,'validation':330}
    for accent, counts in COUNTS.items():
        assert d[d.accent==accent].split.value_counts().to_dict() == counts
    print('Input integrity and speaker independence: PASS')
    print('Training: 2833 | Validation: 607 | Test excluded: 607')
    # Use the original frozen checkpoint, never an earlier accent-fine-tuned checkpoint.
    model_hashes = extraction['model_file_hashes']
    model_files = {}
    for name in ['embedding_model.ckpt','hyperparams.yaml']:
        p = MODEL/name
        assert p.is_file(), p
        expected = model_hashes.get(name)
        if expected is None:
            matching = [v for k,v in model_hashes.items() if str(k).replace('\\','/').split('/')[-1] == name]
            assert len(matching)==1, f'Cannot identify recorded hash for {name}'
            expected = matching[0]
        assert sha(p) == expected, f'Original model hash mismatch: {name}'
        model_files[name] = p
    print('Original pretrained encoder integrity: PASS')
    OUT.mkdir(exist_ok=True)
    stage = OUT/'metadata_staging'
    stage.mkdir(exist_ok=True)
    d['previous_embedding_index'] = d.embedding_index.astype(int)
    d['embedding_index'] = np.arange(len(d))
    d['package_audio_path'] = [f'audio/recording_{i:05d}.wav' for i in range(len(d))]
    # Windows-only paths not required on Colab.
    package_meta = d.drop(columns=['audio_path','local_audio_path','colab_audio_path'], errors='ignore')
    package_meta.to_csv(stage/'train_validation_metadata.csv', index=False)
    np.save(stage/'original_embeddings.npy', X[keep], allow_pickle=False)
    np.save(stage/'labels.npy', y[keep], allow_pickle=False)
    np.save(stage/'speaker_ids.npy', speakers[keep], allow_pickle=False)
    np.save(stage/'splits.npy', splits[keep], allow_pickle=False)
    write_json(stage/'label_mapping.json', MAPPING)
    refs = []
    for accent in MAPPING:
        rows = d[(d.accent==accent)&(d.split=='train')].sort_values('source_clip').head(2)
        refs.extend(rows.embedding_index.astype(int).tolist())
    assert len(refs)==6
    write_json(stage/'reference_indices.json', {'indices':refs,'split':'train','embedding_normalization':False})
    # Fast lossless ZIP compression; archive entries are independently verified.
    archive = OUT/'MIKU_4047_701515_Fine_Tuning_Transfer.zip'
    temp = archive.with_suffix('.zip.partial')
    entries = []
    def add(z, path, arc, digest=None):
        digest = digest or sha(path)
        z.write(path, arc)
        entries.append({'archive_path':arc,'sha256':digest,'size_bytes':path.stat().st_size})
    with zipfile.ZipFile(temp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for i,row in d.iterrows():
            p = find_audio(row)
            info = sf.info(str(p))
            assert info.samplerate==16000 and info.channels==1 and info.subtype=='PCM_16' and info.frames>0, p
            add(z,p,row.package_audio_path,row.wav_sha256)
            if (i+1)%250==0 or i+1==len(d):
                print(f'Verified and packed {i+1}/{len(d)} WAVs',flush=True)
        for name,p in model_files.items():
            add(z,p,'pretrained_model/'+name)
        for name in ['train_validation_metadata.csv','original_embeddings.npy','labels.npy','speaker_ids.npy','splits.npy','label_mapping.json','reference_indices.json']:
            add(z,stage/name,'metadata/'+name)
        add(z,REPORT,'reports/split_4047_701515_report.json')
        summary = {'status':'PASS','dataset':'MIKU_4047_701515','training_recordings':2833,'validation_recordings':607,'packaged_recordings':3440,'excluded_test_recordings':607,'test_audio_included':False,'test_embeddings_included':False,'training_speaker_ids':1370,'validation_speaker_ids':330,'speaker_id_leakage':0,'encoder_fine_tuned':False,'embedding_normalization':False,'checkpoint_sha256':sha(model_files['embedding_model.ckpt']),'source_embedding_manifest_sha256':sha(FEATURES/'embedding_manifest.csv'),'test_is_retrospective':True,'additional_test_audio_hash_check':'PENDING','files':entries}
        z.writestr('transfer_manifest.json',json.dumps(summary,indent=2,allow_nan=False))
    print('Verifying ZIP contents and SHA256 hashes...',flush=True)
    with zipfile.ZipFile(temp) as z:
        assert len(z.namelist())==len(entries)+1
        assert len(set(z.namelist()))==len(z.namelist())
        for entry in entries:
            h=hashlib.sha256()
            with z.open(entry['archive_path']) as f:
                for b in iter(lambda:f.read(1024*1024),b''):
                    h.update(b)
            assert h.hexdigest()==entry['sha256'],entry['archive_path']
        assert len([n for n in z.namelist() if n.startswith('audio/')])==3440
    for name, expected in report['output_file_hashes'].items():
        assert sha(FEATURES/name)==expected
    temp.replace(archive)
    digest = sha(archive)
    sidecar=archive.with_suffix('.zip.sha256')
    sidecar.write_text(f'{digest}  {archive.name}\n',encoding='utf-8')
    summary.pop('files')
    summary.update({'archive_sha256':digest,'archive_bytes':archive.stat().st_size,'archive_path':str(archive),'processing_seconds':time.perf_counter()-t})
    write_json(OUT/'transfer_report.json',summary)
    print('\nPACKAGING REPORT')
    print('Training WAVs: 2833\nValidation WAVs: 607\nTest WAVs: 0\nTest embeddings: 0')
    print('Verified packaged WAVs: 3440\nArchive entry hash verification: PASS\nOriginal feature preservation: PASS')
    print('Archive size (MB):',round(archive.stat().st_size/1e6,2))
    print('Archive SHA256:',digest)
    print('ZIP:',archive,'\nSHA256 file:',sidecar,'\nReport:',OUT/'transfer_report.json')
    print('Status: PASS')

if __name__=='__main__':
    main()
