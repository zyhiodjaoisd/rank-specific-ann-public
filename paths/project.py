from legacy import *
import itertools
MASK=['00','10','01','11']
def pool(ranks,i):
    base=[int(j) for j in ranks['bgerefine'][i] if j>=0]
    other=sorted({int(k) for rows in ranks.values() for k in rows[i] if k>=0}-set(base))
    return base,other
def make_cases(ranks,gold,meta):
    eligible=[]
    for i in range(800):
        base,other=pool(ranks,i)
        g=set(int(k) for k in gold[i] if k>=0)
        if not meta['excluded'][i] and len(base)==15 and len(g)==2 and g<=set(base) and len(other)>=2:
            eligible.append(i)
    need(len(eligible)==331,'eligibility')
    chosen=[]
    for group,size in [(0,187),(1,13)]:
        keep=[i for i in eligible if meta['domain'][i]==group]
        chosen+=sorted(keep,key=lambda i:meta['priority'][i])[:size]
    chosen.sort(key=lambda i:meta['position'][i])
    lengths=dict(zip(meta['doc'],meta['length'],strict=True))
    outcomes=[]
    for i in chosen:
        base,other=pool(ranks,i)
        a,b=sorted([int(k) for k in gold[i] if k>=0],key=base.index)
        j,k=min(itertools.permutations(other,2),key=lambda p:abs(lengths[p[0]]-lengths[a])+abs(lengths[p[1]]-lengths[b]))
        for m in MASK:
            mapping={a:j if m[0]=='0' else a,b:k if m[1]=='0' else b}
            row=[mapping.get(v,v) for v in base]
            need(len(set(row))==15 and len({a,b}&set(row))==m.count('1'),'T09 arm')
            outcomes.append(row)
    return eligible,chosen,np.array(outcomes,'<i4')
def full(a,g):return ((a[:,:,None]==g[:,None,:]).any(1)|(g<0)).all(1)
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
