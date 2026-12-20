from core import *
import subprocess
d=p/'paired'
check()
assert __debug__
lock=d/'frozen.json'
if not lock.exists():
    files=list(p.glob('paired_*.py'))+[d/'protocol.md',p/'protocol.md',p/'inputs.lock.json',p/'analysis.lock.json',p/'fp32_ready.json',p/'gold.npy',p/'rows.json',kit/'live/titles.py',kit/'live/path_expand.py']
    files+=[out/f'{k}_exact.{suffix}' for k in ('mixed','fp32') for suffix in ('npz','json')]
    files+=[kit/f'sensitivity/main_{s}.npz' for s in (23,37)]
    files+=[f for f in out.iterdir() if f.suffix in ['.json','.npz']]
    commit(lock,{os.path.relpath(f,p):sha(f) for f in files})
for n,digest in read(lock).items():assert sha(p/n)==digest,n
log('FROZEN',sha(lock))
def job(name,*args):
    key='_'.join([name,*args])
    done=dest/(key+'.done.json')
    if done.exists():
        assert read(done)['lock']==sha(lock)
        log('resume',s,key)
        return
    log('START',s,key)
    t=time.monotonic()
    subprocess.run([sys.executable,'-B','-u',str(p/f'paired_{name}.py'),*args],check=True,cwd=p)
    commit(done,dict(lock=sha(lock),seed=s,job=key,wall=time.monotonic()-t,finish=time.strftime('%Y-%m-%d %H:%M:%S')))
    log('FINISH',s,key)
for s in [11,23,37]:
    dest=d/f's{s}';dest.mkdir(exist_ok=True)
    os.environ['PAIRSEED']=str(s)
    for kind in ('mixed','fp32'):
        for ext in ('npz','json'):
            f=out/f'{kind}_exact.{ext}'
            shutil.copyfile(f,dest/f.name)
        assert sha(dest/f'{kind}_exact.npz')==read(dest/f'{kind}_exact.json')['sha']
    if s!=11:
        for kind in ('mixed','fp32'):job('reference',kind,'pq')
        for letter in 'ABCDE':
            job('build',letter)
            job('structure',letter)
        job('expand','mixed','pq','A')
        job('expand','fp32','pq','B','C','D','E')
    job('low')
    job('expand','fp32','E_low')
    if s!=11:
        job('check','ABCDE')
        info=[read(dest/f'{a}.json') for a in 'ABCDE']
        assert len({x['level_sha'] for x in info[:4]})==1
        assert len({x['order_sha'] for x in info[2:]})==1 and len({x['order_sha'] for x in info})==2
        assert len({read(dest/f'{k}_pq.json')['train_sha'] for k in ('mixed','fp32')})==1
    log('PASS SEED',s)
log('ALL BUILDS COMPLETE')
