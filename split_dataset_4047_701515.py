from pathlib import Path
from collections import Counter
import hashlib
import json
import time
import numpy as np
import pandas as pd

ROOT = Path.cwd()
SOURCE = ROOT / 'features_4047'
DATASET = ROOT / 'dataset_4047'
REPORTS = ROOT / 'results'
OUT = ROOT / 'features_4047_701515'
DATA_OUT = ROOT / 'dataset_4047_701515'
SEED = 42
MAPPING = {'american': 0, 'australian': 1, 'british': 2}
TARGETS = {'american': {'train':595,'validation':202,'test':202},
           'australian': {'train':1644,'validation':202,'test':202},
           'british': {'train':594,'validation':203,'test':203}}

def sha(path):
    with Path(path).open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def write_json(path, obj):
    temp = path.with_suffix('.tmp.json')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)

def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)

def choose_exact(sizes, target, rng):
    # Randomized whole-speaker subset sum. No recording scores are used.
    if target == 0:
        return set()
    if target < 0 or sum(sizes.values()) < target:
        return None
    parents = {0: None}
    for speaker in rng.permutation(sorted(sizes)).tolist():
        n = sizes[speaker]
        for total in list(parents):
            nxt = total+n
            if nxt <= target and nxt not in parents:
                parents[nxt] = (total, speaker)
        if target in parents:
            result = set()
            total = target
            while total:
                total, speaker_used = parents[total]
                result.add(speaker_used)
            assert sum(sizes[s] for s in result) == target
            return result
    return None

def allocate(sizes, ntest, nval, accent_index):
    # Fixed deterministic retries if the first exact test subset leaves
    # no exact validation subset. No model predictions are consulted.
    for attempt in range(64):
        rng = np.random.default_rng(SEED + 1000*accent_index + attempt)
        test = choose_exact(sizes, ntest, rng)
        if test is None:
            continue
        remaining = {s:n for s,n in sizes.items() if s not in test}
        val = choose_exact(remaining, nval, rng)
        if val is not None:
            return test, val, attempt
    raise RuntimeError('Exact speaker-grouped targets not found; no split was saved.')

def main():
    start = time.perf_counter()
    print('='*65)
    print('MIKU - DATASET 4047 SPEAKER-GROUPED 70/15/15 SPLIT')
    print('='*65)
    report_path = REPORTS / 'combined_embedding_4047_report.json'
    dataset_report_path = REPORTS / 'dataset_4047_verification.json'
    data_path = DATASET / 'metadata_4047.csv'
    test600_path = ROOT / 'dataset_independent_test_600/selected_metadata.csv'
    test600_report = test600_path.parent / 'selection_report.json'
    report = read_json(report_path)
    data_report = read_json(dataset_report_path)
    reserved_report = read_json(test600_report)
    assert report['status'] == data_report['status'] == reserved_report['status'] == 'PASS'
    assert report['test_evaluated'] is False
    assert report['embedding_shape'] == [4047,192]
    assert report['embedding_normalization'] is False
    assert report['encoder_fine_tuned'] is False
    protected = {SOURCE / name: digest for name,digest in report['output_file_hashes'].items()}
    protected.update({data_path:data_report['combined_manifest_sha256'],
                      test600_path:reserved_report['selected_manifest_sha256']})
    for path,digest in protected.items():
        assert sha(path) == digest, f'Input hash mismatch: {path}'
    # Do not overwrite any old dataset or feature files.
    print('Input SHA256 integrity: PASS')
    m = read_csv(SOURCE / 'embedding_manifest.csv')
    d = read_csv(data_path)
    reserved = read_csv(test600_path)
    X = np.load(SOURCE / 'embeddings.npy', allow_pickle=False)
    y = np.load(SOURCE / 'labels.npy', allow_pickle=False)
    speakers = np.load(SOURCE / 'speaker_ids.npy', allow_pickle=False).astype(str)
    old_splits = np.load(SOURCE / 'splits.npy', allow_pickle=False).astype(str)
    assert read_json(SOURCE / 'label_mapping.json') == MAPPING
    assert X.shape == (4047,192) and X.dtype == np.float32 and np.isfinite(X).all()
    assert y.shape == speakers.shape == old_splits.shape == (4047,)
    assert len(m) == len(d) == 4047
    assert len(reserved) == 600 and reserved.source_client_id.nunique() == 300
    assert reserved.accent.value_counts().to_dict() == dict.fromkeys(MAPPING,200)
    assert m.embedding_index.astype(int).tolist() == list(range(4047))
    assert d.recording_index.astype(int).tolist() == list(range(4047))
    for col in ['source_clip','source_client_id','accent','split','wav_sha256','source_mp3_sha256']:
        assert np.array_equal(m[col].to_numpy(), d[col].to_numpy()), col
    for col in ['source_clip','wav_sha256','source_mp3_sha256']:
        assert m[col].is_unique and (m[col] != '').all(), col
    assert np.array_equal(y, m.accent.map(MAPPING).to_numpy())
    assert np.array_equal(speakers, m.source_client_id.to_numpy(dtype=str))
    assert np.array_equal(old_splits, m.split.to_numpy(dtype=str))
    assert m.source_client_id.nunique() == 2069
    assert m.groupby('source_client_id').accent.nunique().max() == 1
    assert m.groupby('source_client_id').split.nunique().max() == 1
    assert m.split.value_counts().to_dict() == {'train':3780,'validation':133,'test':134}
    assert set(m.source_client_id).isdisjoint(reserved.source_client_id)
    assert set(m.source_clip).isdisjoint(reserved.source_clip)
    print('Feature/label/speaker alignment: PASS')
    print('Reserved 600 test speaker and filename overlap: 0')
    new_splits = old_splits.copy()
    attempts = {}
    for ai,(accent,target) in enumerate(TARGETS.items()):
        part = m[m.accent == accent]
        train = part[part.split == 'train']
        sizes = train.groupby('source_client_id').size().to_dict()
        ntest = target['test'] - int((part.split == 'test').sum())
        nval = target['validation'] - int((part.split == 'validation').sum())
        test_ids,val_ids,attempt = allocate(sizes,ntest,nval,ai)
        assert test_ids.isdisjoint(val_ids)
        new_splits[np.isin(speakers,list(test_ids))] = 'test'
        new_splits[np.isin(speakers,list(val_ids))] = 'validation'
        attempts[accent] = attempt
        print(f'{accent}: moved {ntest} training recordings to test, {nval} to validation')
    assert np.array_equal(new_splits[old_splits != 'train'], old_splits[old_splits != 'train'])
    moved = (old_splits == 'train') & (new_splits != 'train')
    assert int(moved.sum()) == 947
    for df in [m,d]:
        df['previous_split'] = old_splits
        df['split'] = new_splits
        df['previous_training_exposure'] = (old_splits == 'train')
        df['retrospective_test_recording'] = (new_splits == 'test') & (old_splits == 'train')
        assert df.groupby('source_client_id').split.nunique().max() == 1
    counts = {a:{s:int(((m.accent == a)&(m.split == s)).sum()) for s in ['train','validation','test']} for a in MAPPING}
    assert counts == TARGETS, counts
    split_totals = m.split.value_counts().to_dict()
    assert split_totals == {'train':2833,'validation':607,'test':607}
    group_sets = {s:set(m.loc[m.split == s,'source_client_id']) for s in split_totals}
    assert sum(map(len,group_sets.values())) == 2069
    assert group_sets['train'].isdisjoint(group_sets['validation'])
    assert group_sets['train'].isdisjoint(group_sets['test'])
    assert group_sets['validation'].isdisjoint(group_sets['test'])
    print('\nRECORDING COUNTS')
    print(pd.crosstab(m.accent,m.split).to_string())
    print('\nSPEAKER COUNTS')
    print(m.groupby(['accent','split']).source_client_id.nunique().unstack().to_string())
    print('\nSpeaker ID leakage: 0')
    print('Original validation and test partitions preserved: YES')
    print('Previously trained-on recordings moved to validation:',int(((old_splits=='train')&(new_splits=='validation')).sum()))
    print('Previously trained-on recordings moved to test:',int(((old_splits=='train')&(new_splits=='test')).sum()))
    OUT.mkdir(parents=True,exist_ok=True)
    DATA_OUT.mkdir(parents=True,exist_ok=True)
    # Save the same vectors and labels, changing only the split assignment.
    for name,arr in [('embeddings.npy',X),('labels.npy',y),('speaker_ids.npy',speakers),('splits.npy',new_splits)]:
        np.save(OUT / name,arr,allow_pickle=False)
        assert np.array_equal(np.load(OUT / name,allow_pickle=False),arr)
    m.to_csv(OUT / 'embedding_manifest.csv',index=False)
    write_json(OUT / 'label_mapping.json',MAPPING)
    d.to_csv(DATA_OUT / 'metadata_4047_701515.csv',index=False)
    m[['source_clip','source_client_id','accent','previous_split','split','previous_training_exposure','retrospective_test_recording']].to_csv(DATA_OUT / 'split_assignment.csv',index=False)
    for path,digest in protected.items():
        assert sha(path) == digest, f'Original file changed: {path}'
    hashes = {name:sha(OUT/name) for name in ['embeddings.npy','labels.npy','speaker_ids.npy','splits.npy','embedding_manifest.csv','label_mapping.json']}
    output_report = {
        'status':'PASS','stage':'speaker_grouped_70_15_15_split','dataset_name':'MIKU_4047_701515',
        'seed':SEED,'allocation_attempts':attempts,'total_embeddings':4047,'embedding_shape':[4047,192],
        'embedding_dtype':'float32','encoder':report['encoder'],'encoder_fine_tuned':False,'embedding_normalization':False,
        'training_embeddings':2833,'validation_embeddings':607,'test_embeddings':607,
        'total_speaker_ids':2069,'training_speaker_ids':len(group_sets['train']),
        'validation_speaker_ids':len(group_sets['validation']),'test_speaker_ids':len(group_sets['test']),
        'recordings_per_accent_and_split':counts,
        'speaker_ids_per_accent_and_split':{a:{s:int(m.loc[(m.accent==a)&(m.split==s),'source_client_id'].nunique()) for s in split_totals} for a in MAPPING},
        'speaker_id_leakage':0,'original_validation_preserved':True,'original_test_preserved':True,
        'original_validation_recordings':133,'original_test_recordings':134,
        'previous_training_recordings_moved_to_validation':474,'previous_training_recordings_moved_to_test':473,
        'test_is_retrospective':True,'fresh_independent_test_available':False,
        'additional_reserved_test_recordings':600,'additional_test_speaker_overlap':0,'additional_test_source_clip_overlap':0,
        'additional_test_audio_hash_check':'PENDING','near_duplicate_audio_screening_completed':False,
        'training_completed':False,'test_predictions_generated':False,'test_evaluated':False,
        'original_features_modified':False,'original_dataset_modified':False,'output_file_hashes':hashes,
        'embedding_sha256':hashes['embeddings.npy'],'embedding_manifest_sha256':hashes['embedding_manifest.csv'],
        'source_manifest_sha256':sha(data_path),'new_dataset_manifest_sha256':sha(DATA_OUT/'metadata_4047_701515.csv'),
        'processing_seconds':time.perf_counter()-start}
    write_json(REPORTS/'split_4047_701515_report.json',output_report)
    print('\n'+'='*65+'\nMIKU - FINAL 70/15/15 SPLIT REPORT\n'+'='*65)
    for s,n in [('train',2833),('validation',607),('test',607)]:
        print(f'{s.capitalize()}: {n} recordings | {len(group_sets[s])} speaker IDs | {100*n/4047:.2f}%')
    print('Total embeddings: 4047')
    print('Speaker ID leakage: 0')
    print('Original features modified: NO')
    print('New feature extraction required: NO')
    print('Test is retrospective: YES')
    print('Additional 600 test audio hash check: PENDING')
    print('Training completed: NO')
    print('Test evaluated: NO')
    print('Feature directory:',OUT)
    print('Scientific report:',REPORTS/'split_4047_701515_report.json')
    print('Status: PASS')

if __name__ == '__main__':
    main()
