"""Batch-one Linux runner. Merge CPU budgets are total, not per branch."""
import os,sys,time
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[name]='1'
os.environ['OMP_DYNAMIC']='FALSE'
from pathlib import Path
import json,hashlib,subprocess,platform,resource,random,collections
from processes import measure, single_store
from time import perf_counter_ns as now
import numpy as np,faiss
from threadpoolctl import threadpool_info
from path_expand import expand
r=Path(__file__).resolve().parent
def read(f):return json.loads(f.read_text(encoding='utf-8-sig'))
def save(f,x):
    tmp=f.with_suffix('.work')
    tmp.write_text(json.dumps(x,indent=2,sort_keys=True),encoding='utf8')
    tmp.replace(f)
def digest(f):
    with f.open('rb') as a:return hashlib.file_digest(a,'sha256').hexdigest()
def log(*xs):print(time.strftime('%F %T'),*xs,flush=True)
menu=read(r/'menu.json')
paths=read(r/'local_paths.json') if (r/'local_paths.json').exists() else {}
def file(k):return r/paths[k] if k in paths else r/'data'/k
def arr(k):return np.load(file(k+'.npy'),allow_pickle=False)
def get(path):
    try:return Path(path).read_text().strip()
    except OSError:return 'unavailable'
def topology():
    cpus={}
    for c in sorted(os.sched_getaffinity(0)):
        t=f'/sys/devices/system/cpu/cpu{c}/topology/'
        core=(get(t+'physical_package_id'),get(t+'core_id'))
        cpus.setdefault(core,c)
    return list(cpus.values())
def host():
    cpu=topology()
    gov={c:get(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_governor') for c in cpu}
    def cmd(*args):
        try:return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT)
        except Exception:return 'unavailable'
    return dict(kernel=platform.release(),platform=platform.platform(),python=platform.python_version(),faiss=faiss.__version__,numpy=np.__version__,faiss_options=faiss.get_compile_options(),pools=threadpool_info(),cpu=cpu,governors=gov,lscpu=cmd('lscpu'),numa=cmd('numactl','--show'),affinity=sorted(os.sched_getaffinity(0)),cpu_max=get('/sys/fs/cgroup/cpu.max'),memory_max=get('/sys/fs/cgroup/memory.max'),meminfo=get('/proc/meminfo'),swap=get('/proc/swaps'),clock=time.get_clock_info('perf_counter').implementation)
def groups(s):
    d={arm:[arm+str(n) for n in menu['ef']] for arm in menu['arms']}
    d['P']=[f'P{i}x{j}' for i,j in menu['pq']]
    for a,b in menu['pairs']:d[a[0]+'P']=[f'{m}_{a}_{b}' for m in 'MS']
    d['flat']=['Flat']
    if s!=11:d={k:[x for x in v if x in menu['repeat']] for k,v in d.items()}
    return {k:v for k,v in d.items() if v}
class CSR:
    def __init__(self):
        self.off=arr('offsets')
        self.ids=np.fromfile(file('neighbors.i32'),dtype='<i4')
        assert self.off[-1]==len(self.ids) and len(self.off)==1000001
    def __getitem__(self,i):return self.ids[self.off[i]:self.off[i+1]]
class Service:
    def __init__(self,s,group):
        self.g=CSR()
        self.queries=arr('fp32_q')[np.r_[0:358,1558:3558]]
        self.order=arr(str(s)+'_order') if group[0] in 'CDE' else None
        self.ix={}
        if group=='flat':
            self.ix['F']=faiss.IndexFlatIP(384)
            mapped=np.load(file('docs.npy'),mmap_mode='r')
            self.ix['F'].add(mapped)
            del mapped
        else:
            for k in group:self.ix[k]=faiss.read_index(str(file(f'{s}_{k}.index')))
        assert all(m.ntotal==1000000 and m.d==384 for m in self.ix.values())
        self.docs,self.proof=single_store(self.ix,self.order,file('docs.npy'),read(r/'manifest.json')['docs.npy'])
        vectors=1536000000
        self.bytes=dict(vector=vectors if group=='P' else 0,embedded=0 if group=='P' else vectors,csr=self.g.ids.nbytes+self.g.off.nbytes,
            order=0 if self.order is None else 2*self.order.nbytes,
            index=sum(file(f'{s}_{k}.index').stat().st_size if k!='F' else vectors for k in self.ix))
    def configure(self,name,partner):
        db=self.docs
        def native(k):
            model=self.ix[k[0]]
            if k=='Flat':return lambda v:model.search(v[None,:],5)[1][0]
            if k[0]=='P':
                n,k0=map(int,k[1:].split('x'));model.nprobe=n
                def pq(v):
                    a=model.search(v[None,:],k0)[1][0]
                    if a[-1]<0:raise ValueError('short PQ result')
                    return a[np.argsort(-(db[a]@v))[:5]]
                return pq
            model.hnsw.efSearch=int(k[1:])
            def h(v):
                a=model.search(v[None,:],5)[1][0]
                if a[-1]<0:raise ValueError('short H result')
                return self.order[a]
            return h
        if '_' not in name:return native(name)
        mode,left,right=name.split('_');h=native(left);pq=native(right)
        def dual(v):
            if partner is not None:partner.send_bytes(v)
            x=h(v);y=np.frombuffer(partner.recv_bytes(),dtype='<i8') if partner is not None else pq(v)
            if mode=='S':return y if (db[y]@v).max()>(db[x]@v).max() else x
            ids=np.union1d(x,y)
            return ids[np.lexsort((ids,-(db[ids]@v)))[:5]]
        return dual
def work(out,profile,s,group):
    dest=out/f'{s}_{group}'
    dest.mkdir(exist_ok=True)
    faiss.omp_set_num_threads(1)
    cpu=topology()[:16]
    assert len(cpu)==16
    os.sched_setaffinity(0,set(cpu))
    pref=menu['profiles'][profile]
    before=now();svc=Service(s,group);loaded=now()
    log('loaded',s,group,round((loaded-before)/1e9,2))
    details=dict(proof=svc.proof,footprint=svc.bytes,loading_s=(loaded-before)/1e9,workers=cpu)
    rows=[];actions=[]
    for w in menu['workers'] if s==11 and group!='flat' else [1]:
        for mode in (['serial','split'] if len(group)==2 and w>1 else ['serial']):
            rounds=(1 if group=='flat' else pref['anchors'] if s!=11 else pref['rounds'] if w==1 else pref['throughput'])
            jobs=groups(s)[group]
            for rep in range(rounds):actions.append((rep,w,mode,jobs))
    order_rng=random.Random(menu['schedule']+s+sum(map(ord,group)))
    order_rng.shuffle(actions);actions.sort(key=lambda x:x[0])
    for rep,w,mode,jobs in actions:
        todo=list(jobs);order_rng.shuffle(todo)
        for setting in todo:
            lab=f'{setting}_{w}_{mode}_{rep}'
            destfile=dest/(lab+'.npy');meta=dest/(lab+'.json')
            if destfile.exists() and meta.exists() and read(meta)['sha']==digest(destfile):
                rows.append(read(meta));continue
            qid=np.random.default_rng(menu['schedule']+rep)
            cal=qid.permutation(358);test=qid.permutation(2000)+358
            start=now()
            data,stats=measure(svc,cpu[:w],mode,setting,cal,test)
            np.save(destfile,data,allow_pickle=False)
            record=dict(seed=s,group=group,setting=setting,workers=w,mode=mode,rep=rep,start_ns=start,sha=digest(destfile),trace=destfile.name,**stats)
            save(meta,record);rows.append(record)
            log('done',s,lab,'seconds',round((now()-start)/1e9,2),'group PSS MiB',round(stats['pss_kib']/1024))
    details.update(rows=rows,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(dest/'done.json',details)
def controller(profile,out):
    assert profile in ('local','server') and __debug__
    assert faiss.__version__=='1.16.0' and np.__version__=='2.4.6'
    out.mkdir(parents=True,exist_ok=True)
    env=host()
    log('preflight',env['kernel'],len(env['cpu']),env['faiss_options'])
    assert len(env['cpu'])>=16
    assert all(x['num_threads']==1 for x in env['pools'])
    if profile=='server':
        assert os.environ.get('RQ3_EXCLUSIVE')=='yes' and not any(w in env['kernel'].lower() for w in ('wsl','microsoft'))
        assert int(env['meminfo'].split()[1])>=60000000
        assert env['memory_max'] in ('max','unavailable') or int(env['memory_max'])>=60*10**9
        assert all(env['governors'][c]=='performance' for c in env['cpu'][:16])
        assert 'policy: bind' in env['numa'] and 'membind:' in env['numa']
        if env['cpu_max'].split()[0] not in ('max','unavailable'):
            q,p=map(int,env['cpu_max'].split());assert q>=16*p
    stamp={name:digest(r/name) for name in ('bench.py','processes.py','build_once.py','path_expand.py','protocol_rq3.md','menu.json','manifest.json')}
    stamp.update(profile=profile,affinity=env['affinity'],kernel=env['kernel'],isa=env['faiss_options'])
    if (out/'stamp.json').exists():assert stamp==read(out/'stamp.json'),'Do not mix runs'
    else:save(out/'stamp.json',stamp)
    save(out/'host.json',env)
    for k,h in read(r/'manifest.json').items():
        assert digest(file(k))==h,k
    log('verified inputs')
    for s in menu['seeds']:
        tasks=list(groups(s))
        random.Random(menu['schedule']+s).shuffle(tasks)
        if s==11:tasks=['P']+[t for t in tasks if t not in ('P','flat')]+['flat']
        for group in tasks:
            if (out/f'{s}_{group}/done.json').exists():continue
            log('START',s,group)
            subprocess.run([sys.executable,'-B','-u',str(r/'bench.py'),profile,str(out),str(s),group],cwd=r,check=True)
    for arm in ['P','C','D','E']:
        if not (out/('build_'+arm+'.json')).exists():
            log('BUILD TIMER',arm)
            subprocess.run([sys.executable,'-B','-u',str(r/'build_once.py'),str(out),arm],check=True,cwd=r)
    save(out/'complete.json',stamp)
    log('COMPLETE',profile)
if __name__=='__main__':
    profile=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if len(sys.argv)==3:controller(profile,out)
    else:work(out,profile,int(sys.argv[3]),sys.argv[4])

