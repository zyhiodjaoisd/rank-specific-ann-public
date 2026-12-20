"""Offline audit of a pinned export. Use only after verifying the outer file."""
from pathlib import Path, PurePosixPath
import csv, hashlib, io, json, math, zipfile
from collections import defaultdict
import timing

root=Path(__file__).resolve().parent
source=root/'rank-specific-ann-source.zip'
def need(x,why):
    if not x: raise ValueError(why)
def verify():
    lines=(root/'SHA256SUMS').read_text().splitlines()
    files=dict()
    for line in lines:
        h,k=line.split('  ',1)
        need(not PurePosixPath(k).is_absolute() and '..' not in PurePosixPath(k).parts and ':' not in k and '\\' not in k and k not in files,k)
        files[k]=h
    actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    need(actual==set(files)|{'SHA256SUMS'},'use the unchanged folder and extract source outside it')
    for k,h in files.items():
        with (root/k).open('rb') as f:
            need(hashlib.file_digest(f,'sha256').hexdigest()==h,'digest mismatch '+k)
    print('PASS manifest',len(files),'pinned files')
def select(rows,**keys):
    return [r for r in rows if all(r[k]==str(v) for k,v in keys.items())]
def only(rows,**keys):
    a=select(rows,**keys)
    need(len(a)==1,keys)
    return a[0]
def total(a,k):
    return sum(int(r[k]) for r in a)
def check():
    verify()
    timing.run(source)
    import sys
    sys.path.insert(0,str(root/'lineage'))
    from check_lineage import verify as trace_check
    trace_check()
    import numeric
    numeric.run()
    controls=json.loads((root/'controls.json').read_bytes())
    need(len(controls)==15 and sum(x['arrays'] for x in controls.values())==69,'69 control arrays')
    with zipfile.ZipFile(source) as inner:
        for k in ('coverage','flat','joint','recurrence','individual_builds'):
            name='checks/boundaries/'+k+'.csv'
            table_raw=inner.read(name) if name in inner.namelist() else (root/'tables/boundaries'/(k+'.csv')).read_bytes()
            need(hashlib.sha256(table_raw).hexdigest()==controls[k+'.csv']['sha256'],k)
        pin=json.loads((root/'tables/scnet8/summary/selection.lock.json').read_bytes())['calibration_sha']
        need(hashlib.sha256(inner.read('checks/scnet8/summary/calibration.csv')).hexdigest()==pin,'selection lock')
    print('PASS control digests for five included tables and calibration lock')
    with zipfile.ZipFile(source) as z:
        def data(name):
            k='checks/'+name+'.csv'
            raw=z.read(k) if k in z.namelist() else (root/'tables'/(name+'.csv')).read_bytes()
            return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
        ext=json.loads(z.read('checks/extensions.json'))
        hist=ext['history']
        idx=hist['new_indexes_and_matched_arrays']
        need(len(idx)==9 and sum(idx.values())==168 and hist['mixed_sample']==20416 and hist['queries_reencoded']==3558,'history')
        for k,n in [('pairs',780),('positions',3900)]:
            report=hist['paired_tables'][k]
            need(report['rows']==len(data(k))==n and report['changed_rows']==0,k)
        tr=ext['transfer']
        need(tr['native_traces_imported']==0 and len(tr['independent_search_checks'])==12 and tr['new_exact_references']==4,'transfer split')
        fresh=tr['fresh_verification']
        pins=json.loads(z.read('rebuild/extension_pins.json'))
        need(fresh['imported'] is False and fresh['tables']==pins['tables'] and fresh['exact']==pins['exact'],'fresh verification')
        expected={(s,r,k) for s in ['enriched','wiki'] for r in ['bge','e5'] for k in (11,23,37)}
        key=lambda x:(x['study'],x['encoder'],int(x['seed']))
        need({key(x) for x in fresh['cells']}==expected and len(fresh['cells'])==12,'fresh coverage')
        need({key(x) for x in tr['independent_search_checks']}==expected and all(not x['check_only'] for x in tr['independent_search_checks']),'fresh receipts')
        for x in fresh['cells']:
            study,enc,seed=key(x)
            n=('wiki/' if study=='wiki' else '')+enc+'_'+str(seed)+'.npz'
            need(x['trace']==pins['traces'][n]==next(c['trace'] for c in tr['independent_search_checks'] if key(c)==key(x)) and x['calibration_settings']==41,n)
            r=only(data('transfer/by_seed'),study=study,encoder=enc,seed=seed,band='high',pool=x['pool'])
            need(all(str(x[k])==r[k] for k in ('H','P','n','H_hits','P_hits','H_full','P_full','gap')),n)
        need(fresh['scored_rows']==len(data('transfer/by_seed'))==112 and len(fresh['missing'])==4,'evaluation count')
        need({key(x) for x in fresh['missing']}=={('wiki',e,s) for e in ('bge','e5') for s in (11,23)} and all(x['band']=='middle' for x in fresh['missing']),'missing cells')
        print('PASS 12 fresh transfer pairs, 0 imported searches, 112 evaluation records and 4 retained unmatched middle bands')
        need(len(tr['regenerated_table_digests'])==7,'transfer tables')
        for name,h in tr['regenerated_table_digests'].items():
            k='checks/transfer/'+name
            raw=z.read(k) if k in z.namelist() else (root/'tables/transfer'/name).read_bytes()
            need(hashlib.sha256(raw).hexdigest()==h,k)
        legacy=json.loads((root/'tables/legacy/diagnostic.json').read_bytes())
        need(legacy==ext['legacy_2wiki'] and legacy['strict']==1204 and legacy['ties']==[796,796,9,9],'legacy')
        need(int(only(data('legacy/summary'),set='all',metric='expanded')['n'])==2000,'legacy total')
        models=ext['readers']
        need([(r['study'],r['mode'],r['prompts']) for r in models]==[('nemo','rescore',116),('t09','rescore',800)] and all(all(r['matches'].values()) for r in models),'rescoring')
        for m,ref in [('qwen',[15.53,10.30,20.85]),('gemma',[17.55,12.76,22.33])]:
            r=only(data('t09/'+m),model=m,contrast='second')
            need(int(r['n'])==200 and [round(float(r[k]),2) for k in ('F1','lo','hi')]==ref,m)
        sc=json.loads((root/'scnet-transport.json').read_bytes())
        raw=z.read('upstream/scnet8/manifest.json')
        transport=json.loads(z.read('protocols/scnet8/transfer.json'))
        need(hashlib.sha256(raw).hexdigest()==transport['manifest_sha'],'SCNet manifest')
        need(len(sc['files'])==28 and {k:r['sha256'] for k,r in sc['files'].items()}==json.loads(raw),'SCNet inputs')
        need(sum(f['bytes'] for f in sc['files'].values())==sc['total_bytes']==transport['raw_bytes']==17477628904,'input size')
        need(len(sc['transfer']['hashes'])==5 and sc['transfer']['hashes']==transport['hashes'] and sc['transfer']['bytes']==transport['transfer_bytes']==2924275085,'parts')
        need(sc['archived_metadata']==['config.json','build.json'] and not any((sc['materialized'],sc['hardware_remeasured'],sc['transfer']['materialized'])),'transport mode')
        print('PASS recorded checks for history, seven transfer tables, legacy 2Wiki, T09, 28 input and five part digests')
        p=json.loads((root/'paired.json').read_bytes())
        main=dict(arm='E',pool='holdout',basis='high')
        a=select(data('pairs'),**main)
        need(len(a)==3,'builds')
        counts=[[int(r['seed']),arm,round(float(r[k+'_R5'])*100),*[int(r[k+'_'+s]) for s in ['first','full','fix']]] for r in a for arm,k in [('E','H'),('P','P')]]
        need(counts==p['counts'],'Table 2')
        pos=select(data('positions'),**main)
        net=[total(select(pos,rank=i),'net') for i in range(1,6)]
        need(net==p['delta_rank']==[-92,9,60,39,63] and sum(net)==79,'Figure 4')
        need([int(only(pos,rank=i,seed=11)['annotated']) for i in range(1,6)]==p['annotated'],'gold counts')
        for k,m in enumerate(['recall5','full','restored']):
            ci=only(data('intervals_pp'),arm='E',basis='high',metric=m)
            need([float(ci[s]) for s in ['question_lo','question_hi']]==[v[k] for v in p['intervals_pp']],m)
        need([total(a,k) for k in ['full_gap','fix_gap']]==[-84,-25],'repair')
        for arm,miss,tail in [('E256',181,141),('P128x400',89,59)]:
            r=only(data('boundaries/joint'),index=arm,seed='pooled',first_hit=0)
            need([int(r[x]) for x in ('n','hits_4')]==[miss,tail],'joint')
        co=select(data('cooccurrence'),arm='E',basis='high')
        need([total(co,k) for k in ['P_only_annotated_first','same_question','head_with_P_only_complete']]==[122,7,91],'cooccurrence')
        for b,want in [('low',[831,392,437,2]),('high',[220,132,88,0])]:
            x=select(data('mechanism'),arm='E',basis=b,rank=45,population='all',group='H_only')
            need([total(x,k) for k in ('n','outside','shortlist_loss','rerank_loss')]==want,'Table 3')
        f=select(data('boundaries/flat'),match=1)
        need(len(f)==3 and all(r['setting']=='F96' for r in f) and [total(f,k) for k in ('eval_H','eval_F')]==[29479,29372],'IVF-Flat')
        widths=[only(data('boundaries/coverage'),pool='holdout',condition=f'k{k}_s{s}') for k in (5,15) for s in (1,2,3,5)]
        need(all(len(r['gaps'].split())==3 and max(map(int,r['gaps'].split()))<0 for r in widths),'widths')
        print('PASS rank contrast, intervals, repair, 24 widths by build, joint misses and IVF controls')
        table=data('scnet8/summary/table4')
        need(len(table)==64 and len([r for r in table if r['choice']!='NA'])==18,'Table 4 count')
        for b,n,c in [('3ms',9,'E128'),('4ms',13,'E256'),('MergeP95',15,'E256')]:
            for rule in ['Recall5','Recall1','FirstInFive','I5','Coverage']:
                t=only(table,budget=b,rule=rule)
                need(int(t['candidates'])==n and t['choice']==c and t['p95_violates']=='0','Table 4 selection')
        stages=data('boundaries/stages')
        s,t=[only(stages,setting='E256',workers=w) for w in [1,8]]
        delta=lambda k: float(t[k])-float(s[k])
        need(round(100*delta('search_ms')/delta('total_ms'),1)==88.5,'search share')
        for name,ndiff in [('calibration',0),('operating_points',96)]:
            rows=[r for r in data('scnet8/summary/'+name) if r['seed']=='11' and r['family'] in ['PQ','HNSW']]
            need(len(rows)==108 and sum(float(r['r1_pct'])!=float(r['first_in_five_pct']) for r in rows)==ndiff,name)
        perf=data('boundaries/performance')
        for w,b,g in [(4,'MergeP95',-39),(8,'MergeP95',50),(8,'4ms',144)]:
            r=only(perf,workers=w,axis='p95_ms',tag=b,rule='Recall1')
            need(int(r['gain'])==g==int(r['wins'])-int(r['losses']) and r['met']=='1',b)
        q=select(perf,axis='p95_ms',tag='break',rule='I5')
        changed=[r for r in q if r['choice']!=r['vs_R5']]
        need(len(q)==108 and len(changed)==15 and len({(r['choice'],r['vs_R5']) for r in changed})==6 and all(int(r['gain'])>0 for r in changed),'I5')
        print('PASS service constraints, first-rank scores, selection reversals and search share')
        for study,pool,expected in [('enriched','all',[-1.58,-1.52]),('wiki','strict',[-2.83,-4.28])]:
            for enc,pp in zip(['bge','e5'],expected):
                cond=dict(study=study,encoder=enc,pool=pool,band='high')
                q=only(data('transfer/summary'),**cond)
                b=select(data('transfer/by_seed'),**cond)
                need(len(b)==3 and round(100*(total(b,'H_full')-total(b,'P_full'))/total(b,'n'),2)==round(float(q['pp']),2)==pp,'Table 5')
            repairs=select(data('transfer/repairs'),study=study,encoder='e5',basis='high')
            need([int(only(repairs,repair=k)['total']) for k in ('native','rank1','rank2')]==([-91,-22,-76] if study=='enriched' else [-133,-105,-54]),'Figure 7')
        bins=data('reader_bins')
        for r in data('transfer/reader'):
            b=bins if r['complete']=='all' else select(bins,complete=r['complete'])
            n=total(b,'count')
            need(n==int(r['n']),'reader n')
            for side in 'HP':
                mean=sum(int(t['count'])*float(t[side+'_'+r['metric']]) for t in b)/n
                need(abs(mean-float(r[side]))<1e-8,'reader mean')
        wins=sum(int(r['count']) for r in bins if float(r[r['complete']+'_F1'])>float(r[('P' if r['complete']=='H' else 'H')+'_F1']))
        ties=sum(int(r['count']) for r in bins if float(r['H_F1'])==float(r['P_F1']))
        need((wins,total(bins,'count')-wins-ties,ties)==(26,1,31),'reader directions')
        print('PASS transfer results and conditional reader comparison')
if __name__=='__main__': check()
