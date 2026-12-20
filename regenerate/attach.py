"""Attach the frozen aggregate checks for readers, transfer inputs and SCNet to a local driver."""
import argparse
from pathlib import Path
from reconstruct import HERE, check, sha, separate, run

FILES = {
    'driver/scnet_records/build.json': 'bcccd3b079eaafa99fb88d1664008429449a65f9fcf861348fc8003adcb28fb1',
    'driver/scnet_records/config.json': 'fa818ac4f53a755930b8622d840c8e5e542e3547e4ee47871f815be0210eeea5',
    'upstream/scnet8/manifest.json': 'f387299a5dfabf4eb88e4d90b151088c65c58a879e8e17fef0c9c509c7c2e41f',
    'protocols/scnet8/transfer.json': '4a83d68dc72a7bc648dcde7bc192c963d354580d83a5cdfb44f833aac98df4f7',
    'protocols/sources.json': '3e46a6ca186e3d9cd8441729afb7990b78f71319fc456a5539e75bd805f761a5',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('work', type=Path)
    a = parser.parse_args()
    src, work = a.source.resolve(), a.work.resolve()
    separate(src, work, HERE)
    check((work/'preparation.json').is_file(), 'Complete the CPU preparation first')
    check(sha(src/'SOURCE.sha256') == '7a1d4b16333d9fcab954192420c04a1ae9ae64758754d7d0c5610d9f0a11ad56', 'Source manifest')
    check(sha(src/'verify_release.py') == 'e21f29ad04b64504cf4922516e193617e9a7a30a11780b3614d615989de5a122', 'Release checker')
    run(src/'verify_release.py', isolated=True)
    items = {}
    for name, pin in FILES.items():
        check(sha(HERE/name) == pin, name)
        items[name] = HERE/name
    for file in (src/'checks').rglob('*'):
        if file.is_file():
            items[str(file.relative_to(src))] = file
    for name, source in items.items():
        dest = work/name
        check(dest.resolve() == dest, 'Unexpected link')
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            check(sha(dest) == sha(source), 'Existing file differs ' + name)
        else:
            with dest.open('xb') as f:
                f.write(source.read_bytes())
    print('PASS aggregate references', len(items))


if __name__ == '__main__':
    main()
