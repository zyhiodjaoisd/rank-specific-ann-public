"""Second-host fixed configurations. The original bench.Service and processes.measure are unchanged."""
import os,sys,platform,json,time,random,subprocess,csv,statistics,itertools,hashlib
from pathlib import Path
import bench
from bench import np, faiss, Service, read, save,digest,file,measure
from placement import sample
data=Path((Path(__file__).resolve().parent/'data-path.txt').read_text(encoding='utf8'))
bench.file=lambda k:data/k
file=bench.file
root=Path(__file__).resolve().parent
os.chdir(root)
if not __debug__:raise RuntimeError("Assertions required")
settings=('E128','P64x200','E256','P48x200')
workers=(1,2,4,8)
def text(p):
    try:return Path(p).read_text().strip()
    except OSError:return 'unavailable'
def need(condition,msg):
    if not condition:raise RuntimeError(msg)
def check_inputs():
    for key,expected in read(root/'manifest.json').items():
        need(digest(file(key))==expected, 'Unexpected input '+key)
    need(faiss.__version__=='1.16.0' and np.__version__=='2.4.6','runtime')
    need('AVX2' in faiss.get_compile_options(),'Faiss AVX2 required')
    need(all(p['num_threads']==1 for p in bench.threadpool_info()),'native pool')
def topology():
    info={}
    allowed=sorted(os.sched_getaffinity(0))
    for cpu in allowed:
        base=Path(f'/sys/devices/system/cpu/cpu{cpu}')
        nodes=list(base.glob('node[0-9]*'))
        node=int(nodes[0].name[4:]) if len(nodes)==1 else -1
        pack=text(base/'topology/physical_package_id')
        core=text(base/'topology/core_id')
        if not core.isdigit() or not pack.isdigit():continue
        info.setdefault(node,{}).setdefault((pack,core),cpu)
    return {n:sorted(t.values()) for n,t in info.items()}
def select_cpus(local):
    groups=topology()
    valid=sorted(n for n,cpus in groups.items() if len(cpus)>=8 and (n>=0 or local))
    need(valid,f'No single NUMA domain with 8 physical cores: {groups}')
    n=valid[0]
    return n,groups[n][:8]
def check_platform():
    cpu=text('/proc/cpuinfo').split('\n\n')[0].lower()
    need(not bench.paths,'server cannot use local paths')
    need(platform.machine()=='x86_64' and int(platform.release().split('.')[0])>=5,'Modern x86-64 Linux required')
    need(not any(v in platform.release().lower() for v in ['microsoft','wsl']) and 'hypervisor' not in cpu,'WSL/VM cannot be the independent node')
    need(not Path('/.dockerenv').exists() and not Path('/run/.containerenv').exists(),'Use a native host')
    need('hygon' not in cpu and 'avx2' in cpu,'Use an independent AVX2 platform')
def node_state(cpus):
    def values(c):
        d=Path(f'/sys/devices/system/cpu/cpu{c}')
        return {k:text(d/k) for k in ['topology/thread_siblings_list','cache/index3/shared_cpu_list','cpufreq/scaling_driver','cpufreq/scaling_governor','cpufreq/scaling_min_freq','cpufreq/scaling_max_freq','cpufreq/cpuinfo_max_freq','cpufreq/energy_performance_preference']}
    return {str(c):values(c) for c in cpus}
def allocation():
    if os.getenv('SLURM_JOB_ID'):
        job=os.environ['SLURM_JOB_ID']
        raw=subprocess.check_output(['scontrol','show','job','-o',job],text=True)
        fields=dict(i.split('=',1) for i in raw.split() if '=' in i)
        need(fields.get('NumNodes')=='1' and fields.get('OverSubscribe') in ['NO','EXCLUSIVE'],'verify allocation')
        return {k:fields.get(k) for k in ('JobId','NumNodes','NumCPUs','OverSubscribe','Partition','TimeLimit','AllocTRES')}
    return {'source':'operator attestation of physical exclusivity'}
def describe(data,ref):
    ids=data[:,0]
    assert data.shape==(2358,25) and np.array_equal(np.sort(ids[:358]),np.arange(358))
    assert np.array_equal(np.sort(ids[358:]),np.arange(358,2358))
    assert np.all(np.diff(data[:,1:4],axis=1)>0)
    ordered=np.ascontiguousarray(data[np.argsort(ids),5:],dtype='<i4')
    need(hashlib.sha256(ordered).hexdigest()==ref,'Ordered result mismatch')
    u=data[358:]
    return dict(mismatches=0,p95_ms=float(np.percentile(u[:,3]-u[:,1],95,method='linear')/1e6),
        qps=float(len(u)*1e9/(u[:,3].max()-u[:,1].min())),search_p50_ms=float(np.median(u[:,2]-u[:,1])/1e6))
def grid(local):
    if not local:
        check_platform()
        need(os.getenv('P0_EXCLUSIVE')=='yes','Confirm an exclusive allocation first')
    node,cpus=select_cpus(local)
    out=root/('local-preflight' if local else 'observations')
    check_inputs()
    out.mkdir(exist_ok=False)
    if not local:
        need(any('bind:'+str(node) in line.split() for line in text('/proc/self/numa_maps').splitlines()),'NUMA binding not observed')
    os.sched_setaffinity(0,set(cpus))
    faiss.omp_set_num_threads(1)
    cfg=node_state(cpus)
    host=bench.host()
    host.update(profile='local-only' if local else 'independent',node=node,cores=cpus,state=cfg,allocation=None if local else allocation(),
                manifest=digest(root/'manifest.json'),source=digest(Path(__file__)),observed_start=time.time(),freq=sample(cpus))
    save(out/'host.json',host)
    refs=read(root/'reference.json')
    reps=1 if local else 5
    order=random.Random(17122027)
    todo=[]
    for rep in range(reps):
        work=list(itertools.product(settings,workers))
        order.shuffle(work)
        todo.extend((name,w,rep) for name,w in work)
    save(out/'schedule.json',todo)
    # Both services stay resident. The same single-index retrieval path runs at any moment.
    services={k:Service(11,k) for k in ('E','P')}
    save(out/'storage.json',{k:s.proof for k,s in services.items()})
    for name,w,rep in todo:
        rng=np.random.default_rng(bench.menu['schedule']+rep)
        cal=rng.permutation(358);ev=rng.permutation(2000)+358
        stamp=f'{name}_{w}_{rep}'
        freq0=sample(cpus)
        arr,stats=measure(services[name[0]],cpus[:w],'serial',name,cal,ev)
        freq1=sample(cpus)
        info=describe(arr,refs[name])
        f=out/(stamp+'.npy')
        np.save(f,arr,allow_pickle=False)
        save(out/(stamp+'.json'),dict(setting=name,workers=w,rep=rep,sha=digest(f),start=freq0,end=freq1,**info,**stats))
        print(stamp,'ID mismatches',info['mismatches'],'major faults',stats['major'],flush=True)
    save(out/'finish.json',dict(end=time.time(),state=node_state(cpus),freq=sample(cpus)))
    verify(out,local)
def verify(out,local):
    h=read(out/'host.json')
    assert h['profile']==('local-only' if local else 'independent') and h['source']==digest(Path(__file__))
    assert h['manifest']==digest(root/'manifest.json')
    if not local:
        assert h['allocation'] and 'microsoft' not in h['kernel'].lower()
    refs=read(root/'reference.json')
    rows=[];errs=0;major=0
    reps=1 if local else 5
    expected=set(itertools.product(settings,workers,range(reps)))
    todo=read(out/'schedule.json')
    assert len(todo)==len(expected) and {tuple(x) for x in todo}==expected
    stable=h['state']==read(out/'finish.json')['state']
    for name,w,rep in todo:
        label=f'{name}_{w}_{rep}'
        row=read(out/(label+'.json'));a=out/(label+'.npy')
        assert row['sha']==digest(a) and row['processes']==row['lanes']==w
        data=np.load(a,allow_pickle=False)
        rng=np.random.default_rng(bench.menu['schedule']+rep)
        assert np.array_equal(data[:,0],np.r_[rng.permutation(358),rng.permutation(2000)+358])
        assert np.array_equal(data[:358,4],np.arange(358)%w) and np.array_equal(data[358:,4],np.arange(2000)%w)
        for k,v in describe(data,refs[name]).items():assert v==row[k]
        errs+=row['mismatches'];major+=row['major'];rows.append(row)
        stable=stable and row['start']['governors']==row['end']['governors']==h['freq']['governors']
    record=dict(profile=h['profile'],rounds=len(rows),requests=len(rows)*2358,ordered_id_mismatch_requests=errs,major_faults=major,stable_policy=stable,
                eligible_for_host_review=not local and errs==0 and major==0 and stable)
    save(out/'audit.json',record)
    print(record,flush=True)
    if errs or major or not stable:raise RuntimeError('See raw diagnostics before use')
    if not local:
        with open(out/'summary.csv','w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow(['setting','workers','median_p95_ms','min_p95_ms','max_p95_ms','median_qps','median_search_p50_ms'])
            for name,w in itertools.product(settings,workers):
                a=[r for r in rows if r['setting']==name and r['workers']==w]
                times=[r['p95_ms'] for r in a]
                writer.writerow([name,w,statistics.median(times),min(times),max(times),statistics.median(r['qps'] for r in a),statistics.median(r['search_p50_ms'] for r in a)])
if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('check','local','test','probe','run','verify'))
    cmd=cli.parse_args().command
    if cmd=='check':
        check_inputs()
        print('PASS libraries, CPU thread counts and seven data hashes')
    elif cmd=='local':grid(True)
    elif cmd=='test':verify(root/'local-preflight',True)
    elif cmd=='probe':
        check_platform()
        print(select_cpus(False))
    elif cmd=='run':grid(False)
    elif cmd=='verify':verify(root/'observations',False)
