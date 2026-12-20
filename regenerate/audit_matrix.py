"""Verify all blocks of an existing public FP32 matrix. This does not encode any documents."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import numpy as np

from reconstruct import sha, check, PIN, HERE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    a = parser.parse_args()
    job = a.job.resolve()
    check(sha(HERE/'pins.json') == PIN['pins.json'], 'Reference file')
    pins = json.loads((HERE/'pins.json').read_bytes())
    matrix = job/'fp32.npy'
    check(sha(matrix) == pins['db'], 'Matrix digest')
    check(not (job/'fp32.partial.npy').exists(), 'An incomplete encoding exists')
    docs = np.load(matrix, mmap_mode='r', allow_pickle=False)
    check(docs.shape == (1000000, 384) and docs.dtype == np.float32, 'Matrix shape or dtype')
    blocks = {}
    for offset in range(0, len(docs), 10000):
        name = str(offset)+'.npy'
        ref = pins['blocks'][name]
        check(sha(job/'tokens'/name) == ref['input'], 'Token block '+name)
        buf = io.BytesIO()
        np.save(buf, docs[offset:offset+10000], allow_pickle=False)
        h = hashlib.sha256(buf.getbuffer()).hexdigest()
        check(h == ref['output'], 'Matrix block '+name)
        blocks[name] = {'sha256': h}
    path = job/'progress.json'
    if path.exists():
        old = json.loads(path.read_bytes())['blocks']
        check(old.keys() == blocks.keys() and all(old[k]['sha256']==v['sha256'] for k,v in blocks.items()),
              'Existing block receipt differs')
    else:
        receipt = dict(origin='revalidated cached matrix', documents_encoded_in_this_step=0,
                       matrix_sha256=pins['db'], blocks=blocks)
        with path.open('xb') as f:
            f.write((json.dumps(receipt, indent=2)+'\n').encode())
    print('PASS 100 token blocks and 100 cached document-vector blocks. No encoding performed.')


if __name__ == '__main__':
    main()
