"""Local tests for the unsubmitted SCNet counter job and optional returned results."""
import ast,hashlib,struct,json,sys,statistics
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[1]
script=(R/'tools/scnet8_ll.sh').read_text()
src=script.split("<<'PYTHON'\n")[1].split('\nPYTHON\n')[0]
compile(src,'scnet8_ll','exec')
scope=dict(struct=struct)
for node in ast.parse(src).body:
    if (isinstance(node,ast.Assign) and getattr(node.targets[0],'id',None)=='expected') or (isinstance(node,ast.FunctionDef) and node.name=='decode'):
        exec(compile(ast.Module([node],type_ignores=[]),'subset','exec'),scope)
ids=np.load(R/'checks/boundaries/scnet_ids.npz')
expected=scope['expected']
for k in expected:
    for i,n in enumerate([5,20]):
        assert expected[k][i]==hashlib.sha256(ids[k][358:,:n].astype('<i4').tobytes()).hexdigest()
decode=scope['decode']
assert decode(struct.pack('=5Q',2,100,100,500,50))==[100,100,500,50]
for bad in [(1,5,5,2,1),(2,100,70,10,1),(2,100,100,0,0),(2,100,100,10,11)]:
    try:decode(struct.pack('=5Q',*bad))
    except RuntimeError:continue
    raise AssertionError('accepted a bad counter group')
print('PASS job syntax (Python), four archived ID digests, counter parser and rejection tests')
if len(sys.argv)>1:
    p=Path(sys.argv[1]); data=json.loads(p.read_text());rows=data['rows']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sys.argv[2]
    assert data['placement']['node']==0 and data['placement']['affinity']==list(range(8))
    keys={(n,m,w,r) for n in expected for m in ('search','full') for w in (1,8) for r in range(4)}
    assert len(rows)==len(keys)
    for z in rows:
        n,m,w,r=(z[x] for x in ('name','mode','workers','rep'))
        keys.remove((n,m,w,r))
        assert z['ids']==expected[n][int(m=='full')] and z['n']==2000
        assert len(z['counters'])==w
        for a in z['counters']:assert a==decode(struct.pack('=5Q',2,*a))
        assert [sum(c[i] for c in z['counters']) for i in [2,3]]==[z['access'],z['miss']]
        assert z['per_request']==z['miss']/2000 and z['rate']==z['miss']/z['access']
    assert not keys
    for n in expected:
        for m in ('search','full'):
            for w in (1,8):
                s=[z for z in rows if (z['name'],z['mode'],z['workers'])==(n,m,w)]
                print(n,m,w,'median misses per query and miss fraction',*[statistics.median(z[x] for z in s) for x in ('per_request','rate')])
    print('PASS 32 counter windows, 64000 queries')
