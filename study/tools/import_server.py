"""Admit a verified dedicated run, or test the checks read-only on the local pilot."""
import argparse,csv,hashlib,json,re,shutil,tempfile
from pathlib import Path
R=Path(__file__).resolve().parents[1]
U=R/'upstream/rq3'
rules=['Recall5','Recall1','FirstInFive','I5','Coverage','Merge','HigherScore','FixedMerge']
menu=json.loads((U/'menu.json').read_text())
budgets=[str(x)+'ms' for x in menu['budgets_ms']]+['MergeP95']
def need(ok,msg):
    if not ok:raise ValueError(msg)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open(encoding='utf-8',newline='') as f:return list(csv.DictReader(f))
def validate(d,pilot=False):
    t=d/'summary'
    v=read(t/'verified.json')
    a=read(t/'audit.json')
    stamp=read(d/'complete.json')
    host=read(d/'host.json')
    profile='local' if pilot else 'server'
    need(sha(t/'audit.json')==v['audit'],'audit digest')
    need(a['profile']==stamp['profile']==profile,'profile mismatch. Local measurements cannot enter the paper')
    need(host['kernel']==stamp['kernel'] and host['affinity']==stamp['affinity'],'host stamps')
    if not pilot:
        need(not re.search('wsl|microsoft',host['kernel'],re.I),'native Linux required')
        need(len(set(host['cpu']))>=16 and all(host['governors'][str(c)]=='performance' for c in host['cpu'][:16]),'core policy')
        need(read(d/'governors_before.json')==read(d/'governors_after.json'),'frequency policy restore')
        need(int(re.search(r'MemTotal:\s+(\d+)',host['meminfo'])[1])>=60000000,'memory')
    for n in ['bench.py','build_once.py','path_expand.py','processes.py','manifest.json','menu.json','protocol_rq3.md']:
        need(sha(U/n)==stamp[n],n)
    required={'calibration','table4','archive_comparison','operating_points','linux_builds','memory','budget_decisions','frontier','rounds','pss_samples'}
    need({n+'.csv' for n in required}<=set(a['summary_sha']),'missing summary hashes')
    for n,h in a['summary_sha'].items():
        need(Path(n).name==n and n.endswith('.csv') and sha(t/n)==h,n)
    lock=read(t/'selection.lock.json')
    need(sha(t/'selection.lock.json')==a['choice_sha'] and sha(t/'calibration.csv')==a['calibration_sha']==lock['calibration_sha'],'selection lock')
    need(v['decisions']==64 and v['configuration_seeds']==58 and v['dual_queries']==33012,'verify.py counts')
    comp=rows(t/'archive_comparison.csv')
    need(len(comp)==a['archive_rows']==37 and len({(r['seed'],r['setting']) for r in comp})==37,'archive rows')
    drift={k:sum(abs(int(x[k])) for x in comp) for k in ['ordered_diff','seed_set_diff','path_diff','full_disagreements','net_count']}
    need(not any(drift.values()),'Archive drift requires review before import '+str(drift))
    builds=rows(t/'linux_builds.csv')
    need(sorted(x['arm'] for x in builds)==list('CDEP') and all(x['profile']==profile and x['host']==host['kernel'] and x['ntotal']=='1000000' and x['seed']=='11' and float(x['build_s'])>0 for x in builds),'build timing')
    op=rows(t/'operating_points.csv')
    need(len(op)==a['keys']==175 and len({(x['seed'],x['setting'],x['workers'],x['mode']) for x in op})==175,'operating points')
    cfg=menu['profiles'][profile]
    for x in op:
        count=1 if x['setting']=='Flat' else cfg['anchors'] if x['seed']!='11' else cfg['rounds'] if x['workers']=='1' else cfg['throughput']
        need(int(x['repeats'])==count and x['queries']=='2000','timing repeats')
    need(sum(int(x['repeats']) for x in op)==a['rounds'] and a['queries']==2358*a['rounds'],'request count')
    cells=rows(t/'table4.csv')
    table={(x['budget'],x['rule']):x for x in cells}
    need(len(cells)==len(table)==len(lock['choices'])==64 and set(table)=={(b,r) for b in budgets for r in rules},'8 by 8')
    for x in lock['choices']:
        y=table[x['budget'],x['rule']]
        need(x['choice']==y['choice'] and float(x['limit_ms'])==float(y['limit_ms']),'sealed choices')
        if y['choice']!='NA':
            need(re.fullmatch(r'[A-Z0-9x_]+',y['choice']) and y['full'].isdigit() and int(y['full'])<=2000,'setting')
            z=next(q for q in op if q['seed']=='11' and q['workers']=='1' and q['mode']=='serial' and q['setting']==y['choice'])
            need(all(z[k]==y[k] for k in ['full','p95_ms','qps','sampled_pss_MiB']),'table metrics')
    need((t/'fig5.pdf').read_bytes().startswith(b'%PDF-'),'figure missing')
    print('PASS',profile,a['queries'],'queries, 64 decisions, 37 archive comparisons',drift)
    return table,builds,op
def render(table):
    aliases={k+'_'+h+'_'+p:k+str(i) for i,(h,p) in enumerate(menu['pairs'],1) for k in 'MS'}
    def cell(x):
        n=x['choice']
        if n=='NA':return n
        return r'\shortstack{'+aliases.get(n,n)+r'\\'+x['full']+('*' if x['p95_violates']=='1' else '')+'}'
    def row(z):return ' & '.join(z)+r'\\'
    lines=[r'\begingroup\small\setlength{\tabcolsep}{3pt}',r'\begin{tabular}{@{}lcccccccc@{}}\toprule',
      row(['Rule']+[str(x) for x in menu['budgets_ms']]+['Merge P95']),r'\midrule']
    for r in rules:lines.append(row([{'Recall5':'Recall@5','Recall1':'Recall@1','I5':'$I_5$'}.get(r,r)]+[cell(table[b,r]) for b in budgets])+r'\addlinespace[2pt]')
    return '\n'.join(lines+[r'\bottomrule\end{tabular}\endgroup',r'\par\small Limits in ms. M and S indicate Merge and HigherScore. Pair numbers 1, 2 and 3 follow C, D and E in order.'])
def paragraph(table,builds,op):
    cap=float(table['MergeP95','Recall5']['limit_ms'])
    times={r['arm']:float(r['build_s']) for r in builds}
    s=[r'Figure~\ref{fig:service} and Table~\ref{tab:budget} summarize the dedicated run.',
       'Build times for C, D, E and the refined index were '+', '.join(f'{times[k]:.1f}' for k in 'CDEP')+' seconds, respectively.',
       f'At the merge reference limit of {cap:.3f} ms, the following single-index settings were selected on calibration.']
    seen=set()
    for r in rules[:5]:
        x=table['MergeP95',r]
        n=x['choice']
        if n=='NA' or n in seen:continue
        seen.add(n)
        y=next(z for z in op if z['setting']==n and z['workers']=='16' and z['mode']=='serial' and z['seed']=='11')
        s.append(n+' was selected by '+', '.join(k for k in rules[:5] if table['MergeP95',k]['choice']==n)+
          f". It covered {int(x['full'])} questions with a one-worker P95 of {float(x['p95_ms']):.3f} ms and {float(x['sampled_pss_MiB']):.0f} MiB sampled PSS. At sixteen workers it served {float(y['qps']):.0f} queries per second.")
    if not seen:s[-1]=f'No single index met the merge limit of {cap:.3f} ms on calibration.'
    return ' '.join(s)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--test-pilot',action='store_true',help='Local checks only, never writes paper files')
    modes.add_argument('--install',action='store_true',help='Stage a verified native run in paper/server')
    args=p.parse_args()
    table,builds,op=validate(args.run,args.test_pilot)
    tex=render(table)
    txt=paragraph(table,builds,op)
    if not args.install:return
    dst=R/'paper/server'
    need(not dst.exists(),'A server receipt already exists. Inspect it before replacement.')
    with tempfile.TemporaryDirectory(dir=R/'paper') as tmp:
        stage=Path(tmp)/'server'
        stage.mkdir()
        for name in ['fig5.pdf','table4.csv','archive_comparison.csv','verified.json','audit.json','linux_builds.csv','selection.lock.json','operating_points.csv']:
            shutil.copyfile(args.run/'summary'/name,stage/name)
        for name in ['host.json','complete.json']:shutil.copyfile(args.run/name,stage/name)
        (stage/'table4.tex').write_text(tex,encoding='utf-8')
        (stage/'host.tex').write_text(txt,encoding='utf-8')
        receipt={x.name:sha(x) for x in stage.iterdir()}
        (stage/'receipt.json').write_text(json.dumps(receipt,indent=2))
        stage.rename(dst)
if __name__=='__main__':main()
