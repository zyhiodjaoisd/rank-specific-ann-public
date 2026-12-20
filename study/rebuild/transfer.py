"""Staged, independent transfer runs. Only fetch --download contacts remote sources."""
from pathlib import Path
import argparse, os, subprocess, sys, tempfile
os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from shared import HERE, separate, check, read, verify, put, sha, PINS
from transfer_inputs import PIN, TOOLS, prepare
import numpy as np
REPS=('bge','e5')
E5='https://huggingface.co/intfloat/e5-base-v2/resolve/f52bf8ec8c7124536f0efb74aca902b2995e5bcd/model.safetensors?download=true'

def fetch(raw,model,online):
    from fetch import download
    src=read(HERE.parent/'protocols/sources.json')
    targets=[(model/'model.safetensors',E5,PIN['e5_model'])]
    for name in ('validation.parquet','train-00000.parquet'):
        targets.append((raw/'external2'/name,src['external2/'+name]['url'],PIN['external2'][name]))
    for dest,url,h in targets:
        if not dest.exists() and online:
            dest.parent.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory(dir=dest.parent) as td:
                f=Path(td)/dest.name
                download(url,f)
                verify(f,h)
                check(not dest.exists(),'input appeared')
                f.rename(dest)
        verify(dest,h)
        print('PASS',dest.name)

def encode(a,studies):
    env=os.environ.copy()
    env.pop('PYTHONPATH',None)
    env.update(ANN_TRANSFER_DIR=str(a.out),ANN_E5_DIR=str(a.model),CUDA_CACHE_PATH=str(a.job/'cuda_cache'),
               NVIDIA_TF32_OVERRIDE='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    for s in studies:
        folder=a.out if s=='enriched' else a.out/'wiki'
        for rep in REPS:
            dst=folder/(rep+'.npy')
            if not dst.exists():
                check(a.cuda_python,'--cuda-python required to encode')
                if rep=='bge':
                    check(s=='wiki','prepare enriched BGE first')
                    cmd=[HERE/'wiki_bge.py',a.job,a.out]
                else:
                    verify(a.model/'model.safetensors',PIN['e5_model'])
                    verify(folder/'tokens.npy',PIN[s]['tokens.npy'])
                    cmd=[TOOLS/'encode_transfer.py']+(['--wiki'] if s=='wiki' else [])
                subprocess.run([a.cuda_python,'-B','-u',*cmd],check=True,env=env)
            verify(dst,PIN[s][dst.name])
            print('PASS',s,rep,flush=True)

def exact(root):
    import run_transfer as rt
    rt.W=root
    for rep in REPS:
        path=root/(rep+'.npy')
        v=np.load(path,mmap_mode='r')
        z=np.load(root/'slice.npz')
        ids,scores=rt.exact(v[3558:],v[:3558])
        np.savez_compressed(root/(rep+'_exact.npz'),ids=ids,scores=scores,mu=z['mu'],gold=z['gold'],source=z['ids'],vectors=sha(path))
    rt.wiki_reference(root/'external2')

def run(a):
    root=a.out
    if a.stage=='fetch':return fetch(a.raw,a.model,a.download)
    studies=['enriched','wiki'] if a.study=='all' else [a.study]
    if a.stage=='prepare':
        for s in studies:prepare(a.raw,a.job,root,s)
        return
    if a.stage=='encode':return encode(a,studies)
    check(a.study=='all' or a.stage=='search','joint stage requires --study all')
    for s in studies:
        for name,h in PIN[s].items():
            verify((root if s=='enriched' else root/'wiki')/name,h)
    if a.stage=='search':
        import run_transfer as rt
        rt.W=root
        if a.seed:rt.SEEDS=(a.seed,)
        for s in studies:
            for rep in ([a.encoder] if a.encoder else REPS):
                folder=root if s=='enriched' else root/'wiki'
                prefix='wiki/' if s=='wiki' else ''
                verify(folder/(rep+'_exact.npz'),PIN['exact'][prefix+rep+'_exact.npz'])
                if not a.check_only:
                    check(not (root/'imported.json').exists(),'keep imports separate from fresh results')
                    check(not any((folder/f'{rep}_{k}.npz').exists() for k in rt.SEEDS),'use a fresh run or specify a missing seed')
                with tempfile.TemporaryDirectory(dir=root) as td:
                    stage=Path(td)
                    rt.run(rep,s=='wiki',destination=stage)
                    if s=='enriched':verify(stage/(rep+'_exact.npz'),PIN['exact'][rep+'_exact.npz'])
                    for k in rt.SEEDS:
                        name=f'{rep}_{k}.npz'
                        stamp=verify(stage/name,PIN['traces'][prefix+name])
                        if not a.check_only:(stage/name).rename(folder/name)
                        mode='checked' if a.check_only else 'fresh'
                        put(folder/f'{rep}_{k}_{mode}.json',dict(seed=k,study=s,encoder=rep,trace=stamp,check_only=a.check_only))
                        print('PASS fresh search',s,rep,k,flush=True)
        return
    summary=root/'summary'
    summary.mkdir(exist_ok=True)
    if a.stage=='exact':
        verify(root/'external2/tokens.npy',PIN['external2']['tokens.npy'])
        exact(root)
        for name,h in PIN['exact'].items():verify(root/name,h)
        import tied_inputs
        tied_inputs.W=root
        tied_inputs.run(root/'external2',a.raw/'tokenizer.json')
        tied_inputs.replay(root,summary)
        verify(summary/'collisions.csv',PIN['tables']['collisions.csv'])
        print('PASS four exact references and collision checks')
        return
    if a.stage=='replay':
        check((root/'imported.json').exists() or not any((root/k).exists() for k in PIN['traces']),
              'use a separate output directory for replay')
        # Import only native memberships and paths. Regenerate repairs using the new vectors.
        check(a.traces,'--traces is required for replay')
        import shutil
        for name,h in PIN['traces'].items():verify(a.traces/name,h)
        put(root/'imported.json',PIN['traces'])
        for name,h in PIN['traces'].items():
            src=a.traces/name
            verify(src,h)
            dst=root/name
            if dst.exists():verify(dst,h)
            else:shutil.copyfile(src,dst)
    if not (root/'imported.json').exists():
        for name,h in PIN['traces'].items():
            receipt=read(root/(name[:-4]+'_fresh.json'))
            check(receipt['trace']==h and not receipt['check_only'],'missing fresh search receipt')
    else:
        check(read(root/'imported.json')==PIN['traces'],'replay receipt mismatch')
    for name,h in PIN['exact'].items():verify(root/name,h)
    for name,h in PIN['traces'].items():verify(root/name,h)
    import transfer_repair as repair, score_transfer
    for wiki in [False,True]:
        for rep in REPS:
            repair.generate(root/'wiki' if wiki else root,rep,wiki)
    score_transfer.evaluate(root,summary)
    repair.report(root,summary)
    for name,h in PIN['tables'].items():verify(summary/name,h)
    put(summary/'verification.json',dict(imported=(root/'imported.json').exists(),tables=PIN['tables'],
         exact=PIN['exact'],traces=PIN['traces']))
    print('PASS 12 paired builds and 7 tables, imported traces:',(root/'imported.json').exists())

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['fetch','prepare','encode','exact','search','score','replay'])
    for k in ['raw','job','out']:p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--study',choices=['enriched','wiki','all'],default='all')
    p.add_argument('--model',type=Path)
    p.add_argument('--traces',type=Path)
    p.add_argument('--download',action='store_true')
    p.add_argument('--cuda-python',type=Path)
    p.add_argument('--encoder',choices=REPS)
    p.add_argument('--check-only',action='store_true',help='fresh search into temporary storage, retain only its receipt')
    p.add_argument('--seed',type=int,choices=[11,23,37])
    a=p.parse_args()
    a.out=a.out.resolve()
    a.model=(a.model or a.raw/'e5').resolve()
    check(a.stage=='search' or not (a.encoder or a.seed or a.check_only),'--encoder/--seed are search options')
    check(a.stage=='fetch' or not a.download,'--download is a fetch option')
    separate(a.out,a.raw,a.job,a.model)
    if a.traces:separate(a.out,a.traces)
    run(a)
if __name__=='__main__':main()
