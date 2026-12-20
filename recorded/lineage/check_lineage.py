"""Regenerate numerical evidence from stored native starts, edge scores and token classes."""
from witnesses import *
import io,zipfile
BASE=Path(__file__).resolve().parent

def read(f):return json.loads(f.read_bytes())
def load(f):
    with np.load(f,allow_pickle=False) as z:
        out=dict(z)
    need(all(x.dtype.kind in 'fiub' and np.isfinite(x).all() for x in out.values()),'non-numeric field')
    return out

def component_ids(a,b):
    parent=list(range(len(a)+len(b)))
    def root(k):
        while k!=parent[k]:
            parent[k]=parent[parent[k]]
            k=parent[k]
        return k
    for base,gold in [(0,a),(len(a),b)]:
        groups={}
        for i,g in enumerate(gold,base):
            for v in g[g>=0]:
                parent[root(i)]=root(groups.setdefault(int(v),i))
    return np.unique([root(i) for i in range(len(parent))],return_inverse=True)[1].astype('<i4')

def project(a,z,b,t):
    ag,bg=a['gold'],b['gold']
    def hits(row,gt):return (row[:,:,None]==gt[:,None,:]).any(1)
    def panel(label,k):
        x=[full(z[label+'_graph'],ag)]+[full(z[label+str(j)],ag) for j in (1,2,3)]
        y=[full(t[k+str(j)],bg) for j in (0,1,2,3)]
        return np.vstack([np.column_stack(x),np.column_stack(y)])
    return dict(components=component_ids(ag,bg),first_pool=a['first_pool'],strict=t['mask'],
                tied=a['gaps'][:800,1]<=1e-12,H=panel('H256','H'),P=panel('P24x100','P'),
                supports=hits(ag,a['exact']),hits=np.stack([hits(z[k+'_ids'],a['exact']) for k in ORDER]),
                coverage=np.stack([full(z[k+'_graph'],ag) for k in ORDER]))
def compare(projected,expected):
    need(projected.keys()==expected.keys(),'keys')
    for k,x in projected.items():
        need(x.dtype==expected[k].dtype and np.array_equal(x,expected[k]),'field '+k)
def verify(folder=BASE,outer=BASE.parent):
    ranks={}
    values={}
    for label in ['main','wiki','bge','mini']:
        meta=read(folder/(label+'.json'))
        f=folder/(label+'.npz')
        need(sha(f)==meta['file'],label)
        data=load(f)
        scores=Scores(data)
        results=compute(data,scores,label)
        need(scores.used==scores.values.keys(),'unused dot products')
        need({k:digest(x) for k,x in results.items()}==meta['arrays'],'ordered result mismatch '+label)
        if label in MODELS:ranks.update(results)
        else:values[label]=(data,results)
        print('PASS native-start replay',label,len(results),'arrays',len(data['ip']),'dot products',flush=True)
    main,z=values['main']
    wiki,t=values['wiki']
    historic=project(main,z,wiki,t)
    compare(historic,load(outer/'historical.npz'))
    need(historic['strict'].sum()==1204 and historic['tied'].sum()==1,'tie masks')
    print('PASS 12 original settings and 3200 question records including 1204 strict 2Wiki rows',flush=True)
    r=read(folder/'readers.json')
    need(r['cases']==sha(folder/'cases.npz') and r['tokens']==sha(folder/'tokens.json'),'reader files')
    d=load(folder/'cases.npz')
    chosen_gold=main['gold'][:800]
    need(d['excluded'].sum()==42 and np.array_equal(1-d['domain'],historic['first_pool']),'domains and exclusions')
    for k in ('position','priority'):need(sorted(d[k])==list(range(800)),k)
    with zipfile.ZipFile(outer/'rank-specific-ann-source.zip') as src:
        inputs=json.loads(src.read('rebuild/t09_candidates.json'))
        pin=json.loads(src.read('rebuild/extension_pins.json'))
    need(len(inputs)==800 and len(ranks)==14,'case roster')
    for i,item in enumerate(inputs):need([*pool(ranks,i),bool(d['excluded'][i])]==item,('candidates',i))
    eligible,chosen,arms=make_cases(ranks,chosen_gold,d)
    need([digest(a) for a in (eligible,chosen,arms)]==[r['roster'],r['chosen'],r['arms']],'case reconstruction')
    print('PASS 11200 ranked lists, 800 candidate pools, 331 eligible, 200 selected and 800 interventions',flush=True)
    witness=read(folder/'tokens.json')
    for tag in ('qwen','gemma','nemo'):
        p=r['logs'][tag]
        w=witness[tag]
        need(p['sha256']==pin['responses'][tag] and p['prompt_set']==pin['prompt_sets']['nemo' if tag=='nemo' else 't09'],'reader anchors')
        need(p['records']==len(w) and p['normalized']==key(json.dumps(w,separators=(',',':'))),'token sequences')
        need(sum(len(x)-2 for x in w)==p['aliases'] and sum(features(x)[2]>0 for x in w)==p['secondary_winners'],'alias selection')
        group=arms if tag!='nemo' else [d[k][i] for i in np.flatnonzero(full(d['H'],d['N_gold'])!=full(d['P'],d['N_gold'])) for k in 'HP']
        paths=[[int(n) for n in a if n>=0] for a in group]
        need(digest([k for item in paths for k in [len(item),*item]])==p['ordered_paths'],'prompt path order')
    scores=score_all(witness,d,chosen)
    compare(scores,load(outer/'reader-counts.npz'))
    print('PASS all 1716 scores from local token classes, all 14 historical and reader fields',flush=True)
    return historic,scores

if __name__=='__main__':verify()
