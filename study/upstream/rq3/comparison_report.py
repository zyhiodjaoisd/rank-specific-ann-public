"""Local paired review. Uses only validated measurements from both recorded runs."""
import json,csv,sys,statistics
from pathlib import Path
r=Path(__file__).resolve().parent
u=r/'shared';d=u/'summary'
def read(path):
    with path.open(encoding='utf8') as f:return list(csv.DictReader(f))
check=json.loads((d/'verified.json').read_text())
assert check['decisions']==64
a=read(u/'thread_fork.csv');assert len(a)==208
assert sum(int(z['top5_diff'])+int(z['final15_diff']) for z in a)==0
def median(n,w,k):
    return statistics.median(float(z[k]) for z in a if z['seed']=='11' and z['workers']==str(w) and z['mode']=='serial' and z['setting']==n)
L=['# RQ3 运行器改造核验','',
'本次为 Ubuntu WSL2 预演，读入同一份预建索引。对每轮的 358 道校准和 2,000 道留出题，按种子、参数、工作进程总数、执行方式和轮次逐行对齐。208 轮共 490,464 个请求，题序、原生前五、扩展前十五的 ID 和顺序全部一致。脚本见 compare_pilot.py，逐轮记录见 [thread_fork.csv](thread_fork.csv)。','',
'## 吞吐变化','',
'以下为种子 11，按 1、4、8、16 个并发 CPU 槽位排列。串行双索引每个请求使用一个工作进程。最后两列分别比较新旧实现和新实现内部的扩展性。','',
'| 配置 | 原线程 QPS | 新进程 QPS | 新旧 16 槽之比 | 新 16 / 新 1 |',
'|---|---:|---:|---:|---:|']
for nm in ('C256','D128','E64','E256','P24x100','P64x200','P128x400','M_C256_P24x100','M_E256_P128x400'):
    def seq(k):return ' / '.join(str(round(median(nm,w,k))) for w in (1,4,8,16))
    f=median(nm,16,'fork_qps')
    L.append(f"| {nm} | {seq('thread_qps')} | {seq('fork_qps')} | {f/median(nm,16,'thread_qps'):.2f}× | {f/median(nm,1,'fork_qps'):.2f}× |")
L+=['','两次测量的时间不同，执行器、共享方式、进程间通信和热身方式均有变化。改善幅度不能分解成 GIL 单因素效应，虚拟核心也无法代替独享物理核心。','',
'## 单份向量与写时复制','',
'原实现列与新实现列按实际分配的主要组件估算，索引文件包含其内部向量。新 PSS 是同一并发度各点的最大采样值，父进程也在统计范围内。最后一列取相同组所有轮次在完成测量时相对于预热后的私有脏页增量最大值。单位均为 MiB。','',
'| 组 | 原实现组件 | 新实现组件 | 新 PSS，1 槽 | 新 PSS，16 槽 | 最大私有脏页增长 |',
'|---|---:|---:|---:|---:|---:|']
for z in read(d/'memory.csv'):
    if z['seed']!='11' or z['resident_group']=='flat':continue
    name=z['resident_group'];meta=json.loads((u/('11_'+name)/'done.json').read_text())
    def pss(w):return max(x['pss_kib'] for x in meta['rows'] if x['workers']==w)/1024
    L.append(f"| {name} | {int(z['legacy_component_bytes'])/2**20:.1f} | {int(z['shared_component_bytes'])/2**20:.1f} | {pss(1):.1f} | {pss(16):.1f} | {float(z['largest_private_growth_MiB']):.1f} |")
L+=['','每个 HNSW 组都已通过按原序重算百万行向量哈希及底层地址检查。实测私有页增长远小于每进程一份矩阵的开销，不能将其解释为完全没有写时复制。内存快照见 [pss_samples.csv](summary/pss_samples.csv)。','',
'## 延迟上限与选型目标','',
'给定同一校准预算，单元格为选中配置及留出完整覆盖题数。＊表示留出 P95 超标。I₅、R@1、首位入五和 R@5 均在相同单索引菜单上选择，不读取留出标注。最后一个预算按固定 Merge 校准 P95 确定。','',
'| 预算 ms | R@5 | R@1 | 首位入五 | I₅ | 校准完整覆盖 | 固定 Merge |',
'|---|---:|---:|---:|---:|---:|---:|']
dec=read(d/'table4.csv')
for budget in dict.fromkeys(z['budget'] for z in dec):
    opts={x['rule']:x for x in dec if x['budget']==budget}
    def cell(k):
        z=opts[k]
        return 'NA' if z['choice']=='NA' else z['choice']+' · '+z['full']+('＊' if z['p95_violates']=='1' else '')
    L.append('| '+('M ' if budget=='MergeP95' else '')+f"{float(opts['Recall5']['limit_ms']):.3f} | "+' | '.join(cell(k) for k in ['Recall5','Recall1','FirstInFive','I5','Coverage','FixedMerge'])+' |')
L+=['','[完整报告](summary/results.md) · [图 5](summary/fig5.pdf) · [表 4](summary/table4.csv) · [同机建图时间](summary/linux_builds.csv) · [主机指纹](host.json)','']
(u/'comparison.md').write_text('\n'.join(L),encoding='utf8')

# Post-hoc diagnostic on the two 4-ms decisions, without changing either choice.
import numpy as np
choices={z['rule']:z for z in dec if z['budget']=='4ms'}
if choices['I5']['choice']!=choices['Recall1']['choice'] and choices['I5']['full']==choices['Recall1']['full']:
    gold=np.load(r/'data/gold.npy')[1558:] if (r/'data/gold.npy').exists() else None
    if gold is not None:
        def indicator(name):
            x=np.load(next(u.glob('11_*/'+name+'_1_serial_0.npy')))
            y=x[x[:,0].argsort()][358:,10:]
            return ((gold<0)|(gold[:,:,None]==y[:,None,:]).any(2)).all(1)
        h,p0=[choices[k] for k in ('I5','Recall1')]
        hi,pi=indicator(h['choice']),indicator(p0['choice'])
        assert hi.sum()==pi.sum()==int(h['full'])
        L+=['### 4 ms 同分复核（事后描述）','',f"I₅ 选择 {h['choice']}，Recall@1 选择 {p0['choice']}。两者各完整覆盖 {hi.sum()} 题，但各自独胜 {(hi&~pi).sum()} 题。前者 P95 为 {float(h['p95_ms']):.3f} ms，后者为 {float(p0['p95_ms']):.3f} ms。本机观测不能推出某个指标在其他预算或机器上必胜。以上比较没有参与选点。",'']
        (u/'comparison.md').write_text('\n'.join(L),encoding='utf8')

