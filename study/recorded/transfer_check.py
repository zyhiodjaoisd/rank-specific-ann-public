"""Verify fresh transfer outputs, paired designs, calibration choices and coverage from IDs."""
from pathlib import Path
import argparse,csv,json,hashlib,zipfile
import numpy as np

SEEDS=(11,23,37)
GRAPH=(8,12,16,24,32,48,64,96,128,192,256)
PQ=[(n,k) for n in (4,8,12,16,24,32,48,64,96,128) for k in (100,200,400)]
MENU=[f'H{x}' for x in GRAPH]+[f'P{a}x{b}' for a,b in PQ]

def require(ok,message):
    if not ok:raise ValueError(message)
def read(path):return json.loads(path.read_bytes())
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def rows(d,name):
    with (d/'summary'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def exactly(records,**filters):
    selected=[r for r in records if all(r[k]==str(v) for k,v in filters.items())]
    require(len(selected)==1,filters)
    return selected[0]
def mask(top,wanted):
    return (top[:,None,:]==wanted[:,:,None]).any(2)
def complete(top,gold):
    return (mask(top,gold)|(gold<0)).all(1)
def choose(counts):
    result={'fixed':('H256','P128x400')}
    for band,l,u in [('low',900,930),('middle',940,960),('high',965,985)]:
        options=[]
        for x in GRAPH:
            for n,k in PQ:
                a,b=counts[f'H{x}'],counts[f'P{n}x{k}']
                if l*1790<=min(a,b)*1000 and max(a,b)*1000<=u*1790 and abs(a-b)*100<=1790:
                    options.append((abs(a-b),abs((a+b)*1000-(l+u)*1790),x,n,k))
        if options:
            _,_,x,n,k=min(options)
            result[band]=(f'H{x}',f'P{n}x{k}')
        else:result[band]=('NA','NA')
    return result

def verify(root,archive):
    with zipfile.ZipFile(archive) as z:pin=json.loads(z.read('rebuild/extension_pins.json'))
    report=read(root/'summary/verification.json')
    require(report['imported'] is False and not (root/'imported.json').exists(),'fresh run required')
    for category,folder in [('tables',root/'summary'),('exact',root),('traces',root)]:
        require(report[category]==pin[category],category)
        for n,h in pin[category].items():require(sha(folder/n)==h,n)
    matching=rows(root,'matching')
    byseed=rows(root,'by_seed')
    repairs=rows(root,'repairs')
    result=dict(imported=False,exact=pin['exact'],tables=pin['tables'],cells=[],repair_files={},missing=[],scored_rows=0)
    require(len(matching)==48 and len(repairs)==32,'reference size')
    for study,num in [('enriched',65536),('wiki',100000)]:
        d=root if study=='enriched' else root/'wiki'
        refs={}
        for enc in ('bge','e5'):
            with np.load(d/(enc+'_exact.npz'),allow_pickle=False) as z:
                refs[enc]={k:z[k] for k in ['gold','ids','scores','mu','vectors']}
            require(str(refs[enc]['vectors'])==pin[study][enc+'.npy'],'vector fingerprint')
        common=np.logical_and.reduce([(-np.diff(x['scores'],axis=1)>1e-12).all(1) for x in refs.values()])
        allq=np.arange(len(common)-2000,len(common))
        strict=allq[common[allq]]
        require(len(strict)==(1990 if study=='enriched' else 1036),'strict denominator')
        require(np.array_equal(refs['bge']['gold'],refs['e5']['gold']),'shared labels')
        for enc,ref in refs.items():
            g=ref['gold']
            e=ref['ids'][:,:5]
            pools={'all':allq,'strict':strict}
            if study=='enriched':pools['musique']=ref['mu']
            rp=d/f'{enc}_repair.npz'
            with np.load(rp,allow_pickle=False) as ar:fix={k:ar[k] for k in ar.files}
            result['repair_files'][rp.relative_to(root).as_posix()]={'arrays':len(fix),'sha256':sha(rp)}
            require(np.array_equal(fix['sel'],strict),'repair pool')
            for si,seed in enumerate(SEEDS):
                key=dict(study=study,encoder=enc,seed=seed)
                trace=d/f'{enc}_{seed}.npz'
                receipt=read(d/f'{enc}_{seed}_fresh.json')
                require(receipt==dict(**key,trace=sha(trace),check_only=False),'fresh cell '+str(key))
                with np.load(trace,allow_pickle=False) as ar:cell={k:ar[k] for k in ar.files}
                require(cell['cal'].shape==(41,358,5),key)
                expected=np.random.default_rng(17120000+seed).permutation(num)
                train=np.sort(np.random.default_rng(seed).choice(num,32768,replace=False))
                require(np.array_equal(cell['order'],expected) and np.array_equal(cell['train'],train),'pairing')
                counts={k:int(mask(a,e[:358]).sum()) for k,a in zip(MENU,cell['cal'],strict=True)}
                pairs=choose(counts)
                record=dict(**key,trace=receipt['trace'],arrays=len(cell),calibration_settings=len(counts))
                for band,(h,p) in pairs.items():
                    row=exactly(matching,**key,band=band)
                    require((h,p)==(row['H'],row['P']),('choices',key,band))
                    if h=='NA':
                        result['missing'].append(dict(**key,band=band))
                        continue
                    aa,bb=[cell[k] for k in (h,p)]
                    require((counts[h],counts[p])==(int(row['H_hits']),int(row['P_hits'])),('cal',key))
                    hh,ph=[mask(x,e) for x in (aa,bb)]
                    hu,pu=[complete(cell[k+'_paths'],g) for k in (h,p)]
                    for pool,u in pools.items():
                        r=exactly(byseed,**key,band=band,pool=pool)
                        require((r['H'],r['P'])==(h,p),'settings')
                        fields=dict(n=len(u),H_hits=hh[u].sum(),P_hits=ph[u].sum(),H_full=hu[u].sum(),P_full=pu[u].sum(),
                                    H_R1_hits=(aa[u,0]==e[u,0]).sum(),P_R1_hits=(bb[u,0]==e[u,0]).sum(),
                                    H_only=(hu[u]&~pu[u]).sum(),P_only=(pu[u]&~hu[u]).sum(),gap=hu[u].sum()-pu[u].sum())
                        for j,v in enumerate(hh[u].sum(0)-ph[u].sum(0),1):fields['d'+str(j)]=v
                        require(all(int(v)==int(r[k]) for k,v in fields.items()),('per-seed scores',key,band,pool))
                        result['scored_rows']+=1
                        if band=='high' and pool==('all' if study=='enriched' else 'strict'):
                            record.update(H=h,P=p,pool=pool,**{k:int(fields[k]) for k in ('n','H_hits','P_hits','H_full','P_full','gap')})
                    if band in ('fixed','high'):
                        for tag,suffix in [('native',None),('rank1',1),('rank2',2),('both',12)]:
                            if suffix is None:delta=hu[strict].sum()-pu[strict].sum()
                            else:
                                left,right=[complete(fix[f'{seed}_{k}_{suffix}'],g[strict]).sum() for k in (h,p)]
                                delta=left-right
                            rr=exactly(repairs,study=study,encoder=enc,basis=band,repair=tag)
                            require(int(rr['gap'].split()[si])==delta,('repair',key,band,tag))
                require('gap' in record,key)
                result['cells'].append(record)
                print('PASS',study,enc,seed,record['H'],record['P'],record['gap'])
    require(len(result['cells'])==12 and result['scored_rows']==len(byseed),'all cells')
    print('PASS 4 exact references, 12 pairs, 48 selections,',len(byseed),'evaluation rows, 32 repair contrasts and 7 CSVs')
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('--source',type=Path,default=Path(__file__).resolve().with_name('rank-specific-ann-source.zip'))
    ap.add_argument('--report',type=Path)
    a=ap.parse_args()
    result=verify(a.root,a.source)
    if a.report:
        with a.report.open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,indent=2);f.write('\n')
