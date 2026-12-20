"""Optional independent re-query of the two exact original index files."""
import os
for n in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[n]='1'
import argparse
from legacy import *
def main():
    import faiss
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('hnsw','pq','queries','vectors'):
        p.add_argument('--'+k,required=True,type=Path)
    args=p.parse_args()
    d=Path(__file__).resolve().parent
    r=json.loads((d/'main.json').read_bytes())
    for f,h in zip((args.hnsw,args.pq,args.queries,args.vectors),[*r['index_sha256'],r['query_sha256'],r['matrix']],strict=True):
        need(sha(f)==h,'wrong file '+f.name)
    need(faiss.__version__==r['faiss'],'Faiss version')
    faiss.omp_set_num_threads(4)
    q=np.load(args.queries,allow_pickle=False)[358:1558]
    db=np.memmap(args.vectors,'<f4','r').reshape(-1,385)
    need(np.all(db[:,0].view('<i4')==384),'fvecs')
    db=db[:,1:]
    with np.load(d/'main.npz',allow_pickle=False) as a:
        h=faiss.read_index(str(args.hnsw))
        for k in H:
            h.hnsw.efSearch=int(k[1:])
            ids=h.search(q,5)[1]
            need(np.array_equal(ids,a[k]),k)
        del h
        index=faiss.read_index(str(args.pq))
        for k in P:
            n,b=map(int,k[1:].split('x'))
            index.nprobe=n
            ids=index.search(q,b)[1]
            need(np.array_equal(ids,a[k]),k)
            scores=np.array([db[row]@v for row,v in zip(ids,q,strict=True)])
            need(np.array_equal(scores,a[k+'_score']),k+' rerank')
    print('PASS both archived indexes, 12000 native result lists, six full candidate and score matrices')
if __name__=='__main__':main()
