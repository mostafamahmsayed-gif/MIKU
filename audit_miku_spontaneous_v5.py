"""Metadata-only audit. No audio extraction, model loading or prediction.
Run from accent_evaluation; optional argument is archive, extracted folder or TSV.
Uses only Python standard library. Reports aggregate pseudonymous-ID overlap;
never attempts to identify speakers. No existing files are modified.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
import tarfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAIN = 'ss-corpus-en.tsv'
REPORTED = 'ss-reported-audios-en.tsv'
MAP = {'us':'american', 'united states english':'american',
       'england':'english', 'england english':'english',
       'scotland':'scottish', 'scottish english':'scottish'}
CLASSES = ('american','english','scottish')
HISTORY = {
    'dataset_888/metadata_with_splits.csv':888,
    'dataset_2999/metadata_2999.csv':2999,
    'dataset_4047/metadata_4047.csv':4047,
    'dataset_4047_701515/metadata_4047_701515.csv':4047,
    'dataset_independent_test_600/verified_metadata.csv':600,
    'dataset_scottish_1000/selected_metadata.csv':1000,
    'dataset_whisper_2999/metadata.csv':2999,
}

def norm(s): return ' '.join((s or '').strip().casefold().split())
def basename(s): return (s or '').strip().replace('\\','/').rsplit('/',1)[-1].casefold()
def sha(b): return hashlib.sha256(b).hexdigest()
def parse(b, delim):
    reader = csv.DictReader(io.StringIO(b.decode('utf-8-sig'),newline=''),delimiter=delim)
    fields = reader.fieldnames or []
    if len(fields)!=len(set(fields)): raise ValueError('Duplicate columns')
    rows=list(reader)
    if any(None in r or any(v is None for v in r.values()) for r in rows):
        raise ValueError('Malformed row: column count mismatch')
    return fields,rows

def source_path(arg):
    if arg: return Path(arg).expanduser().resolve()
    dl=Path.home()/'Downloads'
    files=[p for p in dl.glob('*.tar.gz') if ('spontaneous-speech-5-0-engl' in p.name.lower() or 'sps-corpus-5.0-2026-09-11-en' in p.name.lower())]
    if len(files)==1: return files[0]
    raise SystemExit('Specify archive path: python audit_miku_spontaneous_v5.py "C:\\path\\file.tar.gz"')

def metadata(p):
    found={}
    if p.is_dir() or p.suffix.lower()=='.tsv':
        base=p if p.is_dir() else p.parent
        for name in (MAIN,REPORTED):
            matches=list(base.rglob(name))
            if len(matches)>1: raise ValueError(f'Multiple {name} files; use exact extracted corpus folder')
            if matches: found[name]=matches[0].read_bytes()
    else:
        # Sequential gzip stream: skip audio bytes, never write or decode audio.
        with tarfile.open(p,'r|*') as archive:
            for member in archive:
                name=basename(member.name)
                if name not in (MAIN,REPORTED) or not member.isfile(): continue
                if name in found: raise ValueError(f'Duplicate metadata member {name}')
                if member.size>100_000_000: raise ValueError('Unexpected metadata size')
                with archive.extractfile(member) as f: found[name]=f.read()
    if MAIN not in found: raise ValueError(f'{MAIN} missing')
    return found

def history(root):
    ids=set(); clips=set(); manifest={}; missing=[]
    for rel,n in HISTORY.items():
        p=root/rel
        if not p.is_file(): missing.append(rel); continue
        data=p.read_bytes(); fields,rows=parse(data,',')
        if len(rows)!=n or not {'source_client_id','source_clip'}<=set(fields):
            raise ValueError(f'Unexpected historical metadata schema/count: {rel}')
        if any(not norm(r['source_client_id']) or not basename(r['source_clip']) for r in rows):
            raise ValueError(f'Missing historical ID or clip: {rel}')
        ids.update(norm(r['source_client_id']) for r in rows)
        clips.update(basename(r['source_clip']) for r in rows)
        manifest[rel]={'rows':len(rows),'sha256':sha(data)}
    return ids,clips,manifest,missing

def counts(rows):
    by=Counter(norm(r['client_id']) for r in rows if norm(r['client_id']))
    return {'clips':len(rows),'speaker_ids':len(by),'max_clips_per_speaker':max(by.values(),default=0),
            'capacity_at_two_clips_per_speaker':sum(min(n,2) for n in by.values())}

def audit(found, ids, clips, missing):
    fields,rows=parse(found[MAIN],'\t')
    required={'client_id','audio_id','audio_file','duration_ms','accents','quality_tags','split'}
    if not required<=set(fields):
        return {'status':'SCHEMA_REVIEW_REQUIRED','columns':fields,'missing_columns':sorted(required-set(fields)), 'total_rows':len(rows)}
    report_ids=set(); report_names=set()
    if REPORTED in found:
        rf,rr=parse(found[REPORTED],'\t')
        if not {'audio_id','audio_file'}<=set(rf): raise ValueError('Reported-audio metadata schema mismatch')
        report_ids={norm(r['audio_id']) for r in rr if norm(r['audio_id'])}
        report_names={basename(r['audio_file']) for r in rr if basename(r['audio_file'])}
    dupnames=Counter(basename(r['audio_file']) for r in rows)
    dupids=Counter(norm(r['audio_id']) for r in rows)
    speaker_labels=defaultdict(set)
    for r in rows:
        cid=norm(r['client_id']); raw=norm(r['accents'])
        if cid and raw: speaker_labels[cid].add(MAP.get(raw,'OTHER:'+raw))
    stages={c:defaultdict(list) for c in CLASSES}; rejected=Counter(); raw_counts=defaultdict(list)
    for r in rows:
        raw=norm(r['accents']); raw_counts[raw].append(r); label=MAP.get(raw)
        if not label: rejected['blank_or_non_allowlisted_accent']+=1; continue
        group=stages[label]; group['exact_label'].append(r)
        cid=norm(r['client_id']); name=basename(r['audio_file']); aid=norm(r['audio_id'])
        if not cid or not name or not aid or dupnames[name]!=1 or dupids[aid]!=1 or len(speaker_labels[cid])!=1:
            rejected['missing_duplicate_or_conflicting_metadata']+=1; continue
        group['unambiguous_unique_metadata'].append(r)
        if cid in ids or name in clips: rejected['historical_id_or_filename_overlap']+=1; continue
        group['no_known_metadata_overlap'].append(r)
        try: duration=float(r['duration_ms'])
        except ValueError: duration=math.nan
        if not math.isfinite(duration) or not 0<duration<=30000:
            rejected['invalid_or_over_30s_duration']+=1; continue
        group['duration_eligible'].append(r)
        if norm(r['quality_tags']) or aid in report_ids or name in report_names:
            rejected['quality_flag_or_reported_audio']+=1; continue
        group['no_quality_flags_or_reports'].append(r)
        if norm(r['split']) not in ('train','dev','test'):
            rejected['not_transcription_validated']+=1; continue
        group['validated_transcription'].append(r)
    stage_names=('exact_label','unambiguous_unique_metadata','no_known_metadata_overlap','duration_eligible','no_quality_flags_or_reports','validated_transcription')
    totals={c:{s:counts(stages[c][s]) for s in stage_names} for c in CLASSES}
    enough=all(totals[c]['validated_transcription']['speaker_ids']>=100 and totals[c]['validated_transcription']['capacity_at_two_clips_per_speaker']>=200 for c in CLASSES)
    enough_exact=all(totals[c]['validated_transcription']['speaker_ids']>=100 and sum(n>=2 for n in Counter(norm(r['client_id']) for r in stages[c]['validated_transcription']).values())>=100 for c in CLASSES)
    status='METADATA_CANDIDATE_ONLY' if enough and enough_exact and not missing and REPORTED in found else 'INSUFFICIENT_OR_INCOMPLETE_METADATA'
    return {'status':status,'columns':fields,'total_rows':len(rows),
            'distinct_nonblank_client_ids':counts(rows)['speaker_ids'], 'raw_accent_distribution':{k:counts(v) for k,v in sorted(raw_counts.items())},
            'per_accent':totals,'exclusions':dict(rejected),'reported_tsv_present':REPORTED in found,
            'target_clips_per_accent':200,'target_speaker_ids_per_accent':100,
            'target_two_clips_each_feasible':enough_exact,'historical_metadata_complete':not missing,
            'audio_hash_checks_completed':False,'pretraining_overlap_verified':False,
            'model_evaluated':False,'selected_recordings':0}

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('source',nargs='?'); a=ap.parse_args()
    p=source_path(a.source); print('Metadata source:',p,flush=True)
    found=metadata(p); ids,clips,manifest,missing=history(ROOT)
    result=audit(found,ids,clips,missing)
    result.update(source=str(p),metadata_sha256={k:sha(v) for k,v in found.items()},historical_files=manifest,missing_historical_files=missing,historical_distinct_ids=len(ids),historical_distinct_clip_names=len(clips),label_mapping=MAP)
    out=ROOT/'results'/'spontaneous_v5_metadata_audit'; out.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'); report=out/f'audit_{stamp}.json'
    with report.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2)
    print('Columns:',result['columns']); print('Rows:',result['total_rows']); print('Historical metadata missing:',missing)
    print(json.dumps(result.get('per_accent',{}),indent=2)); print('Raw labels:')
    print(json.dumps(result.get('raw_accent_distribution',{}),indent=2))
    print('Exclusions:',result.get('exclusions',{})); print('Report:',report); print('Status:',result['status']); print('Audio processed: NO | model evaluated: NO')

if __name__=='__main__': main()
