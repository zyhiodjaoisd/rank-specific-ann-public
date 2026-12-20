"""Replay historical paths on the graph and labels regenerated from upstream data."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from legacy import MODELS, MODES, compute, digest, need, sha
from project import compare, full, make_cases, pool, project

ROOT = Path(__file__).resolve().parents[1]
OBS = ROOT/'measurements'
EV = ROOT/'evidence'


def read(path):
    return json.loads(path.read_bytes())


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k:archive[k] for k in archive.files}


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()


def choices():
    """Re-evaluate the first maximum-F1 reference and every supplied score tuple."""
    a = load(OBS/'reference_counts.npz')
    scores = load(EV/'reader-counts.npz')
    total = 0
    for tag, size in [('gemma',800), ('qwen',800), ('nemo',116)]:
        x, offsets = a[tag], a[tag+'_ptr']
        need(len(offsets)==size+1 and offsets[0]==0 and offsets[-1]==len(x) and
             np.all(np.diff(offsets)>0), 'Reference offsets')
        n, g, h, veto, exact = x.astype(np.int64).T
        need((x>=0).all() and np.all(h<=np.minimum(n,g)) and np.isin(veto,[0,1]).all() and
             np.isin(exact,[0,100]).all() and np.all((exact==0)|((n==g)&(n==h)&(veto==0))),
             'Invalid score components')
        f1 = np.where(exact==100,100.0,np.where(veto==1,0.,200.*h/np.maximum(1,n+g)))
        picks = [i+np.argmax(f1[i:j]) for i,j in zip(offsets[:-1],offsets[1:])]
        need(np.array_equal(x[picks],scores[tag].reshape(-1,5)), 'Best alias '+tag)
        total += len(x)
        print('PASS',tag,size,'completions',len(x),'candidate references',flush=True)
    need(total==1732,'Reference count')


class DotProducts:
    """Read each new dot-product request exactly once, in original execution order."""
    def __init__(self,data,graph):
        self.d = data
        self.offsets, self.neighbors = graph
        self.seen = {}
        self.order = hashlib.sha256()
        need(len(data['row'])+1==len(data['ptr']) and data['ptr'][0]==0 and
             np.all(np.diff(data['ptr'])>0) and data['ptr'][-1]==len(data['ip']), 'Segment layout')

    def graph(self,i):
        a,b = self.offsets[i:i+2]
        return self.neighbors[a:b]

    def at(self,i):
        def ip(ids):
            block = np.asarray(ids,dtype='<i4').tobytes()
            k = int(i),block
            if k not in self.seen:
                j = len(self.seen)
                need(j < len(self.d['row']) and i==self.d['row'][j],'Query order')
                a,b = self.d['ptr'][j:j+2]
                need(b-a==len(ids),'Input width')
                self.order.update(block)
                self.seen[k] = self.d['ip'][a:b]
            return self.seen[k]
        return ip


def graph(path,off,neighbor,pins):
    for n in (off,neighbor):
        need(sha(path/n)==pins[n],n)
    return np.load(path/off,allow_pickle=False), np.memmap(path/neighbor,'<i4','r')


def exclusions(ranks, gold, starts):
    prior=set()
    for enc in MODELS:
        d=starts[enc]
        for seed in MODES[2:]:
            for i,row in enumerate(gold):
                exact=set(d['top5'][i])
                if len(exact.intersection(d['refine'][i]))!=len(exact.intersection(d[seed][i])):
                    continue
                g=set(row)-{-1}
                a,b=([int(k) for k in ranks[enc+arm][i] if k>=0] for arm in (seed,'refine'))
                if len(a)==len(b)==15 and g.issubset(a)!=g.issubset(b):
                    done,partial=(a,b) if g.issubset(a) else (b,a)
                    missing=len(g-set(partial))
                    if missing in (1,2) and len(set(partial)-set(done)-g)>=missing:
                        prior.add(i)
    need(len(prior)==42,'Pilot exclusions')
    return prior


def restore(raw, work, wiki):
    job,driver=work/'job',work/'driver'
    pins=read(ROOT/'regenerate/pins.json')
    ext=read(ROOT/'regenerate/extension_pins.json')
    need(sha(job/'gold.npy')==pins['inputs']['gold.npy'] and
         sha(job/'rows.json')==pins['inputs']['rows.json'],'Study labels')
    need(sha(wiki/'gold.npy')==ext['wiki']['gold.npy'],'2Wiki labels')
    main_graph=graph(job,'offsets.npy','neighbors.i32',pins['graph'])
    wiki_graph=graph(wiki,'off.npy','nb.i32',ext['wiki'])
    labels=np.load(job/'gold.npy',allow_pickle=False).astype('<i4')
    main_labels=labels[358:1558]
    wiki_labels=np.load(wiki/'gold.npy',allow_pickle=False)[1024:].astype('<i4')
    need(len(wiki_labels)==2000,'Calibration offset')
    oracle=read(OBS/'targets.json')
    starts={}
    ranks={}
    panels=[]
    for name in ('main','wiki','bge','mini'):
        data=load(OBS/(name+'.npz'))
        tape=DotProducts(data, wiki_graph if name=='wiki' else main_graph)
        out=compute(data,tape,name)
        need(len(tape.seen)==len(data['row']) and tape.order.hexdigest()==oracle[name]['order'],
             'Ordered document inputs '+name)
        need({k:digest(v) for k,v in out.items()}==oracle[name]['arrays'],'Output '+name)
        if name in MODELS:
            ranks.update(out)
            starts[name]=data
        else:
            data['gold']=main_labels if name=='main' else wiki_labels
            if name=='main':
                data['first_pool']=np.array([d=='hotpot' for d,*_ in read(job/'rows.json')[358:1158]])
            panels.extend((data,out))
        print('PASS',name,len(out),'ordered arrays',len(data['ip']),'inner products',flush=True)
    historic=project(*panels)
    compare(historic,load(EV/'historical.npz'))
    print('PASS 3200 historical rows, 1204 strict 2Wiki rows',flush=True)

    # The workspace is generated by reconstruct.py. Check executable inputs before importing.
    for sub,orig in (('driver','rebuild'),('tools','tools')):
        for p in (work/sub).glob('*.py'):
            need(sha(p)==sha(ROOT/'study'/orig/p.name),p.name)
    sys.path.insert(0,str(driver))
    import readers
    from transfer_inputs import corpus
    rows,_=readers.source(raw,job,slice(358,1158))
    uids=[row[1] for row in rows]
    prior=exclusions(ranks,main_labels[:800],starts)
    roster=[[*pool(ranks,i),i in prior] for i in range(800)]
    candidate=('['+',\n'.join(json.dumps(x,separators=(',',':')) for x in roster)+']\n').encode()
    need(hashlib.sha256(candidate).hexdigest()=='d1a3eb6ccb06ac02aa3197924ebb382a1ef8e97ace88c7e206fc7eb7f09761ee',
         'Candidate lists')
    rank=lambda x:np.argsort(np.argsort(x)).astype('<i4')
    d=load(OBS/'paired_paths.npz')
    d.update(domain=np.array([t[0]=='musique' for t in rows],'u1'),
             excluded=np.array([i in prior for i in range(800)],'u1'),
             priority=rank([key('rep200:'+u) for u in uids]),position=rank(uids),
             N_gold=labels[1558:])
    needed={int(v) for a,b,_ in roster for v in a+b}
    hold={int(v) for side in 'HP' for v in d[side].flat if v>=0}
    wanted=needed|hold
    bodies={i:s for i,s in corpus(job) if i in wanted}
    need(len(bodies)==len(wanted),'Text positions')
    d['doc']=np.array(sorted(needed),'<i4')
    d['length']=np.array([len(bodies[i].split()) for i in d['doc']],'<i4')
    eligible,chosen,arms=make_cases(ranks,main_labels[:800],d)
    ref=oracle['readers']
    need([digest(a) for a in (eligible,chosen,arms)]==[ref[k] for k in ('roster','chosen','arms')],
         'Intervention lists')
    scores=load(EV/'reader-counts.npz')
    need(np.array_equal(d['domain'][chosen],scores['domain']),'Reader strata')
    h,p=[full(d[k],d['N_gold']) for k in 'HP']
    need(np.array_equal(h[h!=p],scores['covers_h']),'NeMo disagreement set')
    rows2,_=readers.source(raw,job,slice(1558,None))
    queries={'t09':[(rows[i][2],paths) for i,block in zip(chosen,arms.reshape(200,4,15),strict=True)
                     for paths in block],
             'nemo':[(rows2[i][2],d[k][i]) for i in np.flatnonzero(h!=p) for k in 'HP']}
    for study,values in queries.items():
        hashes=[]
        ordered=[]
        for question,ids in values:
            valid=[int(i) for i in ids if i>=0]
            ordered.extend([len(valid),*valid])
            hashes.append(key(readers.make_prompt(question,'\n\n'.join(bodies[i] for i in valid))))
        need(key(''.join(sorted(hashes)))==ext['prompt_sets'][study],'Prompt set '+study)
        for tag in (('qwen','gemma') if study=='t09' else ('nemo',)):
            need(digest(ordered)==ref['paths'][tag],'Ordered inputs '+tag)
        print('PASS',study,len(hashes),'reconstructed prompts',flush=True)
    dst=driver/'t09_candidates.json'
    if dst.exists():
        need(dst.read_bytes()==candidate,'Existing candidate file differs')
    else:
        with dst.open('xb') as f:
            f.write(candidate)
    print('PASS 11200 ranked lists, 42 exclusions, 331 eligible, 200 selected, 800 interventions',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',type=Path,nargs='*',metavar='DIRECTORY')
    a=parser.parse_args()
    choices()
    if a.paths:
        need(len(a.paths)==3,'Expected RAW WORK WIKI')
        restore(*(x.resolve() for x in a.paths))


if __name__=='__main__':
    main()
