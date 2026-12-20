"""Reconstruct the study design from public sources in a new private workspace."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.request import urlopen

from cohorts import derive, serialize

HERE = Path(__file__).resolve().parent
URL = 'https://raw.githubusercontent.com/StonyBrookNLP/ircot/3c1820f698eea5eeddb4fba3c56b64c961e063e4/prompts/hotpotqa/gold_with_3_distractors_context_direct_qa_codex.txt'
PILOT = '54063a91a5b98687532ff034edf558a180ba3a11eee8394cc516957c243157f3'
PIN = {
    'pins.json': '0a507a99eedd7573696ca21ca003cec3e6c414c9a1ad6f62291b7ab037730013',
    'comparison.json': '054afd04dc01642d1adecd321e461c8635ddea0b2d0ffa71ecfaa24748eb7c62',
    'history_pins.json': '2bec9b8fe08b7711f20f8a3823135a078bc9454aa1fced664682a0d9c006b2c8',
    'extension_pins.json': 'c67abc9a81997a3ad62f645fe0bc59866b5d5652607db23b3166e4a1b580be55'
}
DESIGN = 'ca0c92c80c4b8ebd33412acb9f2c2e1df24457eb046cade6cd4fabc52cfcb2cb'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(script, *args, isolated=False):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    flags = ['-I', '-S'] if isolated else []
    subprocess.run([sys.executable, *flags, '-B', '-u', str(script), *map(str, args)],
                   cwd=script.parent, env=env, check=True)


def separate(*dirs):
    for i, p in enumerate(dirs):
        for q in dirs[:i]:
            check(not p.is_relative_to(q) and not q.is_relative_to(p), 'Overlapping source, work or input')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ('source', 'raw', 'work'):
        parser.add_argument(k, type=Path)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--pilot', type=Path)
    choice.add_argument('--fetch-pilot', action='store_true')
    a = parser.parse_args()
    src, raw, work = (p.resolve() for p in (a.source, a.raw, a.work))
    separate(src, raw, work, HERE)
    job, driver = work/'job', work/'driver'
    check(not work.exists() or (not work.is_symlink() and {p.name for p in work.iterdir()} <= {'job'}),
          'Use a new workspace or one containing only a public CPU job')
    if job.exists():
        check(job.resolve() == job and job.is_dir(), 'Unexpected job path')
        allowed = {'public-build.txt', 'graph.json', 'corpus.json', 'passages.jsonl.gz',
                   'external2', 'tokens', 'offsets.npy', 'neighbors.i32'}
        check({p.name for p in job.iterdir()} <= allowed, 'Use a clean public CPU job')
        check(not any(p.is_symlink() or p.resolve() != p for p in job.rglob('*')), 'Unexpected link')
    for name, value in PIN.items():
        check(sha(HERE/name) == value, 'Reference integrity ' + name)
    check(sha(src/'SOURCE.sha256') == '7a1d4b16333d9fcab954192420c04a1ae9ae64758754d7d0c5610d9f0a11ad56', 'Source manifest')
    check(sha(src/'verify_release.py') == 'e21f29ad04b64504cf4922516e193617e9a7a30a11780b3614d615989de5a122', 'Release checker')
    if a.fetch_pilot:
        with urlopen(URL, timeout=60) as response:
            pilot = response.read(100000)
    else:
        pilot = a.pilot.read_bytes()
    check(digest(pilot) == PILOT, 'IRCoT pilot digest')
    run(src/'verify_release.py', isolated=True)
    run(src/'get_inputs.py', raw)
    work.mkdir(mode=0o700, exist_ok=True)
    run(src/'build_public.py', raw, job, *(['--check-only'] if job.exists() else []))
    # Only raw inputs, the checked public corpus and the IRCoT pilot enter selection.
    design = derive(raw, job, pilot)
    pins = json.loads((HERE/'pins.json').read_bytes())
    check(digest(design['development.json']) == pins['development.json'], 'Development digest')
    check(digest(design['exclusions.json']) == DESIGN, 'Reconstructed intake digest')
    pins['exclusions.json'] = DESIGN
    driver.mkdir(mode=0o700)
    for p in (src/'rebuild').glob('*.py'):
        shutil.copyfile(p, driver/p.name)
    shutil.copytree(src/'tools', work/'tools')
    for name in set(PIN) - {'pins.json'}:
        shutil.copyfile(HERE/name, driver/name)
    (driver/'pins.json').write_bytes(serialize(pins))
    for name, data in design.items():
        (driver/name).write_bytes(data)
    run(driver/'run.py', '--raw', raw, '--out', job, '--resume', '--prepare-only')
    report = dict(pilot=PILOT, development=pins['development.json'], intake=DESIGN,
                  selection=pins['selection'], splits=pins['splits'], inputs=pins['inputs'],
                  documents=pins['logical_sha'], stage='verified CPU preparation')
    (work/'preparation.json').write_bytes(serialize(report))
    print('PASS 3558 questions and targets. Keep all generated files private.')


if __name__ == '__main__':
    main()
