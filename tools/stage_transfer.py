"""Stage the two exploratory comparisons with numeric identities and sufficient score statistics."""
import shutil,json,hashlib
from transfer_common import *
from score_transfer import evaluate
from score_actual import records,score
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
source=['prepare_transfer','encode_transfer','validate_e5','run_transfer','transfer_common','prepare_wiki_transfer','score_transfer','score_actual','actual_reader','check_transfer','stage_transfer','transfer_repair','plot_transfer','tied_inputs','run_boundaries','check_ll']
def vectorcheck():
    z=np.load(W/'independent.npz',allow_pickle=False)
    ref=z['ref'];v=np.load(W/'e5.npy',mmap_mode='r')[z['rows']]
    assert ref.shape==v.shape==(32,768) and len(set(z['rows']))==32
    m=float(abs(ref-v).max());c=float((ref*v).sum(1).min())
    assert m<1e-4 and c>.99999
    lengths=np.load(W/'length.npy')
    return dict(samples=len(v),rows=z['rows'].tolist(),max_error=m,min_cosine=c,torch=str(z['torch']),transformers=str(z['transformers']),
                e5_encoding_torch='2.4.1+cu121',model=sha(W/'model/model.safetensors'),revision='f52bf8ec8c7124536f0efb74aca902b2995e5bcd',
                enriched_inputs=len(lengths),over256=int((lengths>256).sum()),over512=int((lengths>512).sum()),
                inputs={p.relative_to(W).as_posix():sha(p) for p in [W/'tokens.npy',W/'wiki/tokens.npy',W/'slice.npz',W/'wiki/off.npy',W/'wiki/nb.i32',W/'model/tokenizer.json']})
def stage():
    t=W/'release'
    t.mkdir(exist_ok=True,parents=True)
    files=[]
    for sub in ['','wiki']:
        (t/sub).mkdir(exist_ok=True)
        for rep in ['bge','e5']:
            for suffix in ['exact','repair',*SEEDS]:
                src=W/sub/f'{rep}_{suffix}.npz'
                if suffix=='exact':
                    assert str(np.load(src)['vectors'])==sha(W/sub/f'{rep}.npy')
                dest=t/sub/src.name;shutil.copyfile(src,dest)
                files.append(dest)
    (t/'vectors.json').write_text(json.dumps(vectorcheck(),indent=2))
    from tied_inputs import replay as tiecheck
    shutil.copyfile(W/'wiki/collisions.csv',t/'wiki/collisions.csv')
    files.append(t/'wiki/collisions.csv')
    from transfer_repair import report
    evaluate(t,t);records(t);score(t,t);tiecheck(t,t);report(t,t)
    files.extend(t/k for k in ['vectors.json','summary.csv','matching.csv','by_seed.csv','ties.csv','reader_rows.csv','reader.csv','collisions.csv','repairs.csv','starts.csv'])
    assert all((t/f.relative_to(t)).exists() for f in files)
    D.mkdir(exist_ok=True,parents=True)
    manifest={}
    for f in files:
        dest=D/f.relative_to(t)
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(f,dest)
        manifest[dest.relative_to(R).as_posix()]=sha(dest)
    for k in ['tools/'+n+'.py' for n in source]+['tools/scnet8_ll.sh','protocols/transfer.md']+['paper/fig/transfer'+ext for ext in ['.svg','.pdf','.png','_preview.png']]:
        manifest[k]=sha(R/k)
    (D/'manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
if __name__=='__main__':stage()
