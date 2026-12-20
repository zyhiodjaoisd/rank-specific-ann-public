"""Validate the separate hardware diagnostic and replay its aggregate counts."""
import ast, csv, hashlib, io, json, statistics, sys
from pathlib import Path

R=Path(__file__).resolve().parents[1]
D=R/'checks/scaling'
S=R/'tools'
if not __debug__:raise RuntimeError('Assertions are required')
def verify(p,digest):
    raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==digest,p
    return raw

def definitions(raw):
    code=raw.decode().split("<<'PYTHON'\n")[1].split('\nPYTHON\n')[0]
    compile(code,'counter','exec')
    env={}
    for node in ast.parse(code).body:
        if (isinstance(node,ast.Assign) and getattr(node.targets[0],'id',None)=='expected') or (isinstance(node,ast.FunctionDef) and node.name=='issues'):
            exec(compile(ast.Module([node],type_ignores=[]),'subset','exec'),env)
    return env

def check(data):
    old=definitions(verify(S/'scnet8_ll.sh','d6b31a24befe9f4f82b927ce836157e5b8107f5e0ebb929b9c4173fad01164e4'))
    env=definitions(verify(S/'scnet8_validate.sh','7513aee2a0017f0c17e8d5903581436f78140bd4fed1b4824f9004b8d6a88379'))
    expected,issues=env['expected'],env['issues']
    assert expected==old['expected']
    assert issues('LL',[2,200,200,0,10])==['zero_access','miss_gt_access']
    assert issues('CORE',[2,100,99,100,200])==[]
    assert issues('LL',[2,100,98,1,2])==['scheduling','miss_gt_access']
    assert issues('LL',[2,100,99,2,1])==[]
    p=data['placement']
    assert p['job']=='192745' and p['node']==0 and p['affinity']==list(range(8))
    assert all(term in p['allocation'].split() for term in ['Partition=cdhctest','NumNodes=1','NumCPUs=32','TimeLimit=00:15:00'])
    assert any(term in p['allocation'].split() for term in ['OverSubscribe=NO','OverSubscribe=EXCLUSIVE'])
    assert data['kernel']=='3.10.0-957.el7.x86_64'
    usable=[]
    for kind in ['LL','CORE']:
        z=data['diagnosis'][kind]
        if 'error' in z:
            assert not z['valid'] and 'probes' not in z
            continue
        probes=z['probes']
        assert [r[0] for r in probes]==[32768,33554432]*2
        for size,vals,bad in probes:
            problems=issues(kind,vals)
            if size==32768 and 'zero_miss' in problems:problems.remove('zero_miss')
            assert problems==bad
        valid=not any(r[2] for r in probes)
        if kind=='LL':
            valid=valid and all(probes[i+1][1][-1]>probes[i][1][-1] for i in [0,2])
        assert valid==z['valid']
        print(kind,'valid',valid,'diagnostic flags',[r[2] for r in probes])
        if valid:usable.append(kind)
    event=data['event']
    assert event==(usable[0] if usable else None)
    if event is None:
        assert data['rows']==[]
        return b''
    vals={}
    keys={(n,m,w,r) for n in expected for m in ('search','full') for w in (1,8) for r in range(4)}
    for name,mode,w,rep,h,counts in data['rows']:
        keys.remove((name,mode,w,rep))
        assert h==expected[name][int(mode=='full')] and len(counts)==w
        for c in counts:
            assert all(type(x) is int and x>=0 for x in c)
            assert not issues(event,c)
        a,b=[sum(c[j] for c in counts) for j in [3,4]]
        vals.setdefault((name,mode,w),[]).append([a/2000,b/2000,a/b if event=='CORE' else b/a])
    assert not keys
    labels=['cycles_per_query','instructions_per_query','cycles_per_instruction'] if event=='CORE' else ['accesses_per_query','misses_per_query','miss_fraction']
    out=io.StringIO(newline='')
    w=csv.writer(out,lineterminator='\n')
    w.writerow(['setting','mode','workers','repetitions','queries_per_rep',*labels,'ratio_min','ratio_max'])
    for key,values in sorted(vals.items()):
        ratios=[v[-1] for v in values]
        m=[statistics.median(v) for v in zip(*values)]
        w.writerow([*key,len(ratios),2000,*[format(x,'.8f') for x in m+[min(ratios),max(ratios)]]])
    print('PASS',event,'32 windows, 144 groups, 64000 requests, all ID digests')
    return out.getvalue().encode('ascii')

if __name__=='__main__':
    scratch=R/'work/scaling'
    create='--write-scratch' in sys.argv
    folder=scratch if create else D
    if not create:
        for key,digest in json.loads((D/'manifest.json').read_bytes()).items():
            assert (R/key).resolve().is_relative_to(R)
            verify(R/key,digest)
    verify(folder/'rq3-ll-192508.txt','8cfaceb191309838540455ba1213c5140e21970c9d487939a13d0653c8d44934')
    raw=verify(folder/'scnet8-validate-192745.txt','02055c9fc623710fc32d360dc36a0861a507c604ecb92ec02afc78cfccf7c999')
    result=check(json.loads(raw))
    target=folder/'counters.csv'
    if result:
        if create:target.write_bytes(result)
        else:assert target.read_bytes()==result
    else:assert not target.exists()
    print('PASS counters and failure record')
