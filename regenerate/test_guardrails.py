"""Local fail-closed checks. No Internet, model inference or query archive required."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse

from reconstruct import PIN, sha, check, HERE, PILOT


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('source', 'raw', 'pilot', 'parent'):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    for n, expected in PIN.items():
        check(sha(HERE/n) == expected, n)
    check(sha(a.pilot) == PILOT, 'Need an unmodified pilot to test corruption')

    def reject(expected, path, pilot):
        result = subprocess.run([sys.executable, '-B', str(HERE/'reconstruct.py'),
                                 str(a.source), str(a.raw), str(path), '--pilot', str(pilot)],
                                capture_output=True, text=True, errors='replace')
        check(result.returncode != 0 and expected in result.stderr, 'Unexpected outcome for '+expected)
        print('Rejected', expected)
    with TemporaryDirectory(dir=a.parent) as tmp:
        tmp = Path(tmp)
        bad = tmp/'bad.bin'
        original = a.pilot.read_bytes()
        bad.write_bytes(bytes([original[0]^1]) + original[1:])
        new = tmp/'new'
        reject('IRCoT pilot digest', new, bad)
        check(not new.exists(), 'Partial outputs')
        reject('Overlapping source', a.raw, a.pilot)
        block = tmp/'existing'
        (block/'job').mkdir(parents=True)
        sentinel = block/'job'/'selection.json'
        sentinel.write_bytes(b'preserve')
        reject('Use a clean public CPU job', block, a.pilot)
        check(sentinel.read_bytes() == b'preserve', 'Modified sentinel')
        (block/'preparation.json').write_bytes(b'preserve')
        reject('Use a new workspace', block, a.pilot)
        check((block/'preparation.json').read_bytes() == b'preserve', 'Modified sentinel')
    print('PASS four negative tests')


if __name__ == '__main__':
    main()
