"""Offline checks for the exact Slurm file. No Linux calls or benchmark measurements."""
import ast,hashlib,collections,itertools,tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
script=HERE/'scnet8_l3.sh'
def subset():
    code=script.read_text('utf8').split("<<'PYTHON'\n")[1].split('\nPYTHON\n')[0]
    compile(code,'scnet8_l3','exec')
    import numpy as np
    env={'np':np}
    for n in ast.parse(code).body:
        if (isinstance(n,ast.FunctionDef) and n.name in ('schedule','topology','discover','cpulist','layouts','stats','issues')) or (isinstance(n,ast.Assign) and getattr(n.targets[0],'id',None) in ('expected','arms')):
            exec(compile(ast.Module([n],type_ignores=[]),'subset','exec'),env)
    return env
def check():
    import numpy as np
    a=subset()
    seq=list(a['schedule']())
    assert len(set(seq))==len(seq)==64
    assert sorted(seq)==list(itertools.product(range(4),repeat=3))
    for arm in range(4):
        ls=[[k for r,h,k in seq if h==arm and r==rep] for rep in range(4)]
        assert all(sorted(row)==list(range(4)) for row in ls+list(zip(*ls)))
        assert len({(l[i],l[i+1]) for l in ls for i in range(3)})==12
    for masks in [False,True]:
        with tempfile.TemporaryDirectory() as tmp:
            for cpu in range(8):
                p=Path(tmp)/f'cpu{cpu}/cache/index3';p.mkdir(parents=True)
                for key,v in {'type':'Unified','level':'3','size':'8192K','shared_cpu_map':'00000000,0000000f' if cpu<4 else '000000f0'}.items():
                    (p/key).write_text(v)
                if not masks:(p/'shared_cpu_list').write_text('0-3' if cpu<4 else '4-7')
            good=a['discover'](Path(tmp))
            assert a['topology'](good)==[(0,1,2,3),(4,5,6,7)]
            (p/'shared_cpu_map').write_text('0f')
            try:a['topology'](a['discover'](Path(tmp)))
            except ValueError:pass
            else:raise AssertionError('accepted bad cache topology')
    ids=np.load(HERE.parent/'boundaries/scnet_ids.npz')
    for rep in range(4):
        order=np.random.default_rng(17122027+rep).permutation(2000)+358
        layouts=a['layouts']([(0,1,2,3),(4,5,6,7)],rep)
        inv=np.argsort(order.reshape(500,4).T.flatten()-358)
        assert all(sorted([layouts[s][l] for s in (0,1)])==sorted([layouts[s][l] for s in (2,3)]) for l in range(4))
        for name,full in a['arms']:
            arr=ids[name]
            y=np.stack([arr[order[l::4],:20] for l in range(4)]).astype('<i4')
            assert hashlib.sha256(y.reshape(2000,20)[inv,:20 if full else 5].tobytes()).hexdigest()==a['expected'][name][int(full)]
    info=[[c,100+c,2100+c,0,[2,2000,2000,1024,500]] for c in range(4)]
    assert a['stats'](info,np.arange(1,2001))==[4096,2000,8000,2001000,1900,2003]
    info[0][-1][2]=700
    try:a['stats'](info,np.arange(1,2001))
    except RuntimeError:pass
    else:raise AssertionError('accepted bad PMU')
    print('PASS balanced schedule, topology, ID reordering, counters and P95')
    print('SCRIPT',hashlib.sha256(script.read_bytes()).hexdigest(),script.stat().st_size)
if __name__=='__main__':check()
