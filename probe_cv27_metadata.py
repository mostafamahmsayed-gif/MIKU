"""Extract CV metadata from an authorized archive URL with a strict read budget."""
import argparse
import getpass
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

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--max-mib', type=int, default=512)
    p.add_argument('--output', default='cv27_metadata_probe')
    p.add_argument('--archive', type=pathlib.Path, help='Optional local archive instead of URL')
    a = p.parse_args()
    if a.max_mib <= 0:
        p.error('--max-mib must be positive')
    out = pathlib.Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / x).exists() or (out / (x+'.partial')).exists() for x in TARGETS):
        p.error('Output contains prior files; use a different --output folder')
    try:
        if a.archive:
            with a.archive.open('rb') as source:
                found = extract(source, out, a.max_mib*1024**2)
        else:
            url = getpass.getpass('Paste authorized direct archive download URL (hidden): ').strip()
            if urllib.parse.urlparse(url).scheme != 'https':
                p.error('An HTTPS download URL is required')
            request = urllib.request.Request(url, headers={'Accept-Encoding':'identity'})
            with urllib.request.urlopen(request, timeout=60) as source:
                found = extract(source, out, a.max_mib*1024**2)
    except (OSError, tarfile.TarError, ValueError) as exc:
        # Do not print the exception text: it could include the private signed URL.
        print(f'Stopped: {type(exc).__name__}. Check archive/link validity and connection.')
        return 2
    print('Status:', 'METADATA EXTRACTED (not eligibility verified)' if found == TARGETS else 'INCOMPLETE')
    return 0 if found == TARGETS else 1

if __name__ == '__main__':
    raise SystemExit(main())
