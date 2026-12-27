"""MIKU CV21 metadata-only audit. No audio, inference, or selection.
Run from accent_evaluation in the existing venv_whisper_accent.
Uses an existing HF token/cache, the pinned revision and all seven manifests.
"""
import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

REPO = 'mteb/common_voice_21_0'
REV = 'a6f490798cf4d9b03de3b7f5af83277e03c4d64b'
ROOT = Path(__file__).resolve().parent
HISTORY = {
    'dataset_888/metadata_with_splits.csv': 888,
    'dataset_2999/metadata_2999.csv': 2999,
    'dataset_4047/metadata_4047.csv': 4047,
    'dataset_4047_701515/metadata_4047_701515.csv': 4047,
    'dataset_independent_test_600/verified_metadata.csv': 600,
    'dataset_scottish_1000/selected_metadata.csv': 1000,
    'dataset_whisper_2999/metadata.csv': 2999,
}
LABELS = {'united states english': 'american', 'american english': 'american',
          'england english': 'english', 'scottish english': 'scottish'}
CLASSES = ('american', 'english', 'scottish')

def norm(s):
    return ' '.join((s or '').casefold().split())

def basename(s):
    return (s or '').strip().replace('\\', '/').rsplit('/', 1)[-1].casefold()

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()

def historical():
    ids, clips, report = set(), set(), {}
    for rel, expected in HISTORY.items():
        p = ROOT / rel
        if not p.is_file():
            raise SystemExit(f'Missing historical manifest: {p}. No audit performed.')
        with p.open(encoding='utf-8-sig', newline='') as f:
            reader = csv.DictReader(f)
            if not {'source_client_id', 'source_clip'} <= set(reader.fieldnames or []):
                raise SystemExit(f'Unexpected historical columns: {rel}: {reader.fieldnames}')
            n = 0
            for r in reader:
                cid, clip = norm(r['source_client_id']), basename(r['source_clip'])
                if not cid or not clip:
                    raise SystemExit(f'Missing historical ID or clip: {rel}, row {n+2}')
                ids.add(cid); clips.add(clip); n += 1
        if n != expected:
            raise SystemExit(f'Unexpected historical count: {rel}: {n}, expected {expected}')
        report[rel] = {'rows': n, 'sha256': sha(p)}
    return ids, clips, report

def fetch():
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    files = api.list_repo_files(REPO, repo_type='dataset', revision=REV, token=True)
    matches = [f for f in files if f.casefold().endswith('/en/validated.tsv') or f.casefold() == 'en/validated.tsv']
    if len(matches) == 1:
        remote = matches[0]
    elif set(matches) == {'transcript/en/validated.tsv', 'transcripts/en/validated.tsv'}:
        # Compare pinned Git/LFS object identities without downloading either TSV.
        entries = api.get_paths_info(REPO, paths=matches, repo_type='dataset', revision=REV, token=True)
        identities = {}
        for e in entries:
            lfs = getattr(e, 'lfs', None)
            digest = (lfs.get('sha256') if isinstance(lfs, dict) else getattr(lfs, 'sha256', None)) if lfs else None
            blob = getattr(e, 'blob_id', None)
            kind, fingerprint = ('lfs-sha256', digest) if digest else ('git-blob', blob)
            size = getattr(e, 'size', None)
            identities[e.path] = (kind, fingerprint, size)
            print(f'Metadata candidate: {e.path} | size={size} | {kind}={fingerprint}', flush=True)
        if set(identities) != set(matches) or any(not x[1] or x[2] is None for x in identities.values()) or len(set(identities.values())) != 1:
            raise SystemExit('Metadata identities differ or are unavailable. No metadata/audio downloaded; send the candidate lines for review.')
        remote = 'transcripts/en/validated.tsv'
        print('Duplicate metadata identity: PASS (same pinned object); using one path only.', flush=True)
    else:
        raise SystemExit(f'Unexpected English validated.tsv candidates: {matches}')
    print('Metadata file:', remote, flush=True)
    print('Downloading metadata only (HF cache reused if available)...', flush=True)
    p = Path(hf_hub_download(REPO, remote, repo_type='dataset', revision=REV, token=True))
    return p, remote

def scan(p, blocked_ids, blocked_clips):
    # Two streaming passes: first check speaker label consistency and filenames;
    # second count eligible clips per speaker. Never retain audio or full rows.
    raw = Counter(); speaker_labels = defaultdict(set); path_counts = Counter()
    exact = {c: Counter() for c in CLASSES}
    eligible = {c: Counter() for c in CLASSES}
    rejected = Counter(); total = 0
    with p.open(encoding='utf-8-sig', newline='') as f:
        r = csv.DictReader(f, delimiter='\t'); fields = r.fieldnames or []
        accent_col = 'accents' if 'accents' in fields else 'accent' if 'accent' in fields else None
        if not accent_col or not {'client_id', 'path', 'up_votes', 'down_votes'} <= set(fields):
            raise SystemExit(f'Unexpected TSV columns: {fields}')
        print('Columns:', fields, flush=True)
        for row in r:
            total += 1
            if None in row or any(v is None for v in row.values()):
                raise SystemExit(f'Malformed TSV row {total+1}')
            label = norm(row[accent_col]); raw[label] += 1
            cid, name = norm(row['client_id']), basename(row['path'])
            c = LABELS.get(label)
            if cid and label and cid not in blocked_ids:
                speaker_labels[cid].add(c or 'OTHER:' + label)
            if name and c: path_counts[name] += 1
            if c and cid: exact[c][cid] += 1
            if total % 500000 == 0: print('Metadata rows inspected:', total, flush=True)
    with p.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            c = LABELS.get(norm(row[accent_col]))
            if not c: continue
            cid, name = norm(row['client_id']), basename(row['path'])
            if not cid or not name or not name.endswith('.mp3') or not norm(row.get('sentence')):
                rejected['missing_metadata'] += 1; continue
            if cid in blocked_ids or name in blocked_clips:
                rejected['known_history_overlap'] += 1; continue
            if path_counts[name] != 1 or speaker_labels[cid] != {c}:
                rejected['duplicate_target_filename_or_conflicting_speaker_labels'] += 1; continue
            try: up, down = int(row['up_votes']), int(row['down_votes'])
            except ValueError:
                rejected['invalid_votes'] += 1; continue
            if up < 2 or down != 0:
                rejected['conservative_vote_filter'] += 1; continue
            eligible[c][cid] += 1
    def summary(counts):
        return {'recordings': sum(counts.values()), 'speaker_ids': len(counts),
                'speakers_with_at_least_two': sum(n >= 2 for n in counts.values()),
                'capacity_at_two_per_speaker': sum(min(n, 2) for n in counts.values()),
                'capacity_at_five_per_speaker': sum(min(n, 5) for n in counts.values()),
                'up_to_1500_candidates': min(1500, sum(counts.values())),
                'target_200_from_100_speakers_two_each_feasible': sum(n >= 2 for n in counts.values()) >= 100}
    return {'rows': total, 'columns': fields, 'label_mapping': LABELS,
            'raw_accent_counts': dict(raw.most_common()),
            'exact_label_counts': {c: summary(exact[c]) for c in CLASSES},
            'eligible_metadata_counts': {c: summary(eligible[c]) for c in CLASSES},
            'exclusions': dict(rejected)}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--metadata', type=Path, help='Existing verified CV21 English validated.tsv, if already downloaded')
    args = ap.parse_args()
    ids, clips, manifests = historical()
    print(f'Historical manifests: PASS ({len(manifests)}); {len(ids)} distinct IDs; {len(clips)} clip names', flush=True)
    p, remote = (args.metadata.resolve(), None) if args.metadata else fetch()
    result = scan(p, ids, clips)
    result.update(repository=REPO, revision=REV, remote_metadata_file=remote,
                  local_metadata_override=bool(args.metadata), metadata_sha256=sha(p), historical_manifests=manifests,
                  status='METADATA AUDIT COMPLETE', duration_verified=False, audio_hash_overlap_verified=False,
                  pretraining_overlap_verified=False, audio_downloaded=0, model_evaluated=False,
                  vote_filter='up_votes >= 2 and down_votes == 0')
    out = ROOT / 'results' / 'cv21_fresh_metadata_audit'; out.mkdir(parents=True, exist_ok=True)
    dest = out / ('audit_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.json')
    with dest.open('x', encoding='utf-8') as f: json.dump(result, f, indent=2)
    print('Total validated rows:', result['rows'])
    print('Most common raw accent labels:', json.dumps(dict(list(result['raw_accent_counts'].items())[:25]), ensure_ascii=False))
    print('Eligible metadata counts:', json.dumps(result['eligible_metadata_counts'], indent=2))
    print('Report:', dest)
    print('Status: METADATA AUDIT COMPLETE (no audio or model evaluation)')

if __name__ == '__main__':
    main()
