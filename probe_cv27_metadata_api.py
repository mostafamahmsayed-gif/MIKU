"""Extract CV metadata from an authorized archive URL with a strict read budget."""
import argparse
import getpass
import json
import urllib.error
import pathlib
import shutil
import tarfile
import urllib.request
import urllib.parse

TARGETS = {'validated.tsv', 'clip_durations.tsv'}

class BudgetExceeded(Exception):
    pass

class LimitedReader:
    def __init__(self, source, limit):
        self.source, self.limit, self.count = source, limit, 0
        self.next_report = 64 * 1024**2
    def read(self, n=-1):
        remaining = self.limit - self.count
        if remaining <= 0:
            raise BudgetExceeded
        n = remaining if n < 0 else min(n, remaining)
        data = self.source.read(n)
        self.count += len(data)
        if self.count >= self.next_report:
            print(f'Compressed data read: {self.count / 1024**2:.1f} MiB', flush=True)
            self.next_report = self.count + 64 * 1024**2
        return data

def extract(source, out, cap):
    reader = LimitedReader(source, cap)
    found = set()
    try:
        with tarfile.open(fileobj=reader, mode='r|gz', bufsize=1024**2) as archive:
            for member in archive:
                path = pathlib.PurePosixPath(member.name)
                if not member.isfile() or path.name not in TARGETS or path.parent.name != 'en':
                    continue
                dst = out / path.name
                if dst.exists():
                    raise FileExistsError(f'{dst} already exists; use a new output folder')
                tmp = dst.with_suffix('.tsv.partial')
                try:
                    with archive.extractfile(member) as src, tmp.open('xb') as dest:
                        shutil.copyfileobj(src, dest, 1024**2)
                    if tmp.stat().st_size != member.size:
                        raise OSError('Incomplete TSV')
                    tmp.rename(dst)
                finally:
                    if tmp.exists():
                        tmp.unlink()
                found.add(path.name)
                print(f'Saved {dst.name}: {member.size:,} bytes', flush=True)
                if found == TARGETS:
                    break
    except BudgetExceeded:
        print('Stopped at configured compressed-byte budget.', flush=True)
    print(f'Compressed bytes read: {reader.count:,}')
    print('Missing:', ', '.join(sorted(TARGETS-found)) or 'none')
    return found

DATASET_ID = 'cmu5jplf300nwmh07iqvk9leo'
API = 'https://mozilladatacollective.com/api/datasets/' + DATASET_ID + '/download'

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def main():
    p = argparse.ArgumentParser(description='Limited CV27 metadata probe via official API')
    p.add_argument('--max-mib', type=int, default=512)
    p.add_argument('--output', default='cv27_metadata_probe_api')
    p.add_argument('--archive', type=pathlib.Path)
    a = p.parse_args()
    if a.max_mib <= 0 or a.max_mib > 512:
        p.error('Budget must be between 1 and 512 MiB')
    out = pathlib.Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / x).exists() or (out / (x+'.partial')).exists() for x in TARGETS):
        p.error('Output contains previous files. Choose a new --output folder.')
    stage = 'local archive'
    try:
        if a.archive:
            with a.archive.open('rb') as source:
                found = extract(source, out, a.max_mib*1024**2)
        else:
            stage = 'Mozilla API authorization'
            key = getpass.getpass('Paste Mozilla Data Collective API key (hidden): ').strip()
            if not key:
                print('No API key supplied.'); return 2
            request = urllib.request.Request(API, method='POST', data=b'', headers={
                'Authorization': 'Bearer ' + key, 'Accept': 'application/json'})
            opener = urllib.request.build_opener(NoRedirect())
            with opener.open(request, timeout=60) as response:
                payload = json.loads(response.read(1024*1024))
            del key, request
            url = payload['downloadUrl']
            if urllib.parse.urlparse(url).scheme != 'https':
                print('Unexpected non-HTTPS download URL.'); return 2
            print('API authorization: PASS')
            print('Archive expiry:', payload.get('expiresAt', 'not provided'))
            print('Archive size (bytes):', payload.get('sizeBytes', 'not provided'))
            stage = 'archive download / extraction'
            # Never send the Mozilla API key to the storage endpoint.
            request = urllib.request.Request(url, headers={'Accept-Encoding':'identity'})
            with urllib.request.urlopen(request, timeout=60) as source:
                print('Archive HTTP status:', source.status)
                found = extract(source, out, a.max_mib*1024**2)
    except urllib.error.HTTPError as exc:
        print(f'Stopped at {stage}: HTTP {exc.code}')
        if exc.code == 429:
            print('Rate limited. Do not repeatedly retry.')
        return 2
    except (OSError, tarfile.TarError, ValueError, KeyError, TypeError) as exc:
        print(f'Stopped at {stage}: {type(exc).__name__}. No private URL or API key printed.')
        return 2
    print('Status:', 'METADATA EXTRACTED (not eligibility verified)' if found == TARGETS else 'INCOMPLETE')
    return 0 if found == TARGETS else 1

if __name__ == '__main__':
    raise SystemExit(main())
