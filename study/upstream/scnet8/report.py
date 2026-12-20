"""Human-readable companion to the raw tables, using only audited values."""
from pathlib import Path
import csv,sys,json
p=Path(sys.argv[1]).resolve();d=p/'summary'
def read(n):return json.loads((d/n).read_text())
def rows(n):
    with (d/(n+'.csv')).open(encoding='utf8') as f:return list(csv.DictReader(f))
a=read('audit.json');v=read('verified.json')
pilot=a['profile']=='local'
points=rows('operating_points')
lookup={(r['seed'],r['setting'],r['workers'],r['mode']):r for r in points}
def P(n,w=1,s=11,m='serial'):return lookup[str(s),n,str(w),m]
def fmt(x,n=2):return f'{float(x):.{n}f}' if x!='NA' else 'NA'
def ms(q):return fmt(q['p95_ms'],3)
def tab(keys,data):
    L.append('| '+' | '.join(keys)+' |')
    L.append('|---|'+'---:|'*(len(keys)-1))
    for r in data:
        assert len(r)==len(keys)
        L.append('| '+' | '.join(map(str,r))+' |')
    L.append('')
def seq(values):return ' / '.join(map(str,values))
host=json.loads((p/'host.json').read_text())
modes={'Recall5':'R@5','Recall1':'R@1','FirstInFive':'首位入前五','I5':'I₅','Coverage':'完整覆盖','Merge':'Merge','HigherScore':'较高首分','FixedMerge':'固定 Merge'}
L=['# RQ3 检索服务测量','',
   '**本地 WSL2 全网格预演。下表的时延和吞吐不可用作独享服务器测量。**' if pilot else '**SCNet 8 核适配实验。动态调频，独立报告，不与 16 核方案混用。**','',
   f"内核 {host['kernel']}，Faiss {host['faiss']}，NumPy {host['numpy']}。向量检索含精排、双索引选择或合并。端到端计时增加两跳标题图扩展和前 15 项排序，均不含编码和生成。留出集固定为 2,000 道 HotpotQA，所有质量指标均使用实测 ID。",'',
   f"完成 {a['keys']} 种配置与并发度组合、{a['rounds']} 个测量轮次，共 {a['queries']:,} 个请求，含校准、不含额外热身。独立验证程序核过 {v['dual_queries']:,} 次双索引输出和 {v['decisions']} 条预算决策。",'',
   '![质量和代价](fig5_preview.png)','',
   '## 代表工作点','',
   '种子 11。时间单位为 ms。每轮先算分位数，跨轮取中位数。M 合并去重后精排，S 选择最高首项内积所在的整条前五列表。Flat 使用单精度穷举，质量基准为双精度穷举。','']
sample=['C256','D128','D256','E64','E256','P24x100','P48x100','P64x200','P128x400','P256x400','M_C256_P24x100','S_C256_P24x100','M_E256_P128x400','Flat']
tab(['设置','I₅','首位入前五 %','R@1 %','R@5 %','完整题数','ANN P95','总 P95','总 P95 范围'],[[n,fmt(z['i5'],6),fmt(z['first_in_five_pct']),fmt(z['r1_pct']),fmt(z['r5_pct']),z['full'],fmt(z['ann_p95_ms'],3),ms(z),fmt(z['p95_min_ms'],3)+'–'+fmt(z['p95_max_ms'],3)] for n in sample for z in [P(n)]])
L+=['## Table 4｜单工作进程的等预算选型','',
    '仅用 358 道校准题筛选。NA 表示该类没有满足延迟约束的配置。逐请求超限率允许大于零，星号表示留出 P95 本身超过预算。最后一列对照同一延迟预算下按 R@5 选择的单索引。','']
records=[]
for z in rows('budget_decisions'):
    cap=('M ' if z['budget']=='MergeP95' else '')+fmt(z['limit_ms'],3)
    records.append([cap,modes[z['rule']],z['choice'],fmt(z['selected_cal_p95_ms'],3),fmt(z['p95_ms'],3)+('＊' if z['p95_violates']=='1' else ''),fmt(z['over_budget_pct']),z['full'],z['diff_vs_R5']])
tab(['预算 ms','目标','选择','校准 P95','留出 P95','超限 %','完整题数','差值'],records)
L+=['首列 M 为历史组合 M_C256_P24x100 的校准 P95。R@1 要求首位完全正确。R@1、R@5、首位入前五和逆近似比 I₅ 只需穷举近邻与向量，无须标注。I₅ 在计时外计算。完整覆盖率规则使用校准标注，无法预知留出最优点。','',
    '## 并发与重复构建','',
    '下表依次为 1、2、4、8 工作进程的 QPS，批大小为 1。并行双索引按 2、4、8 个总进程分别使用 1、2、4 条请求通道。','']
tab(['设置','串行检索 QPS','分支并行 QPS'],[[n,seq(fmt(P(n,w)['qps'],1) for w in (1,2,4,8)),seq(fmt(P(n,w,11,'split')['qps'],1) for w in (2,4,8)) if '_' in n else '—'] for n in sample if n!='Flat'])
tab(['单进程锚点','种子 11 / 23 / 37 的 P95','同序完整覆盖题数'],[[n,seq(ms(P(n,1,s)) for s in (11,23,37)),seq(P(n,1,s)['full'] for s in (11,23,37))] for n in sorted({r['setting'] for r in points if r['seed']=='23'})])
L+=['## 单份向量与驻留成本','',
    '种子 11，按 MiB 计。HNSW 和 Flat 在索引中存有一份 1,464.8 MiB 的原始向量。PQ 单独使用时需要外部矩阵。组件和另含 CSR 与正反映射。双份列是按原解耦实现推算的组件量，未将其当作新实现的实际内存。','',
    'PSS 列为常驻父进程及全部工作进程在启动、预热后和测量结束三次采样的最大合计值，再跨工作点取最大值。它对共享页按比例分摊。父进程 RSS 和最大单子进程 RSS 分列记录，不能相加估算物理内存。图 5d 只取单工作进程配置的采样 PSS。','']
tab(['组','索引文件','外置 FP32','组件和','原实现组件','父 RSS','单子 RSS','组 PSS','私有脏页增长'],[[x['resident_group'],fmt(float(x['archive_index_file_bytes'])/2**20,1) if x['archive_index_file_bytes']!='NA' else '—',*[fmt(int(x[k])/2**20,1) for k in ['vector','shared_component_bytes','legacy_component_bytes']],*[fmt(x[k],1) for k in ['parent_peak_RSS_MiB','child_max_RSS_MiB','sampled_group_PSS_MiB','largest_private_growth_MiB']]] for x in rows('memory') if x['seed']=='11'])
L+=['## 同机重建计时','',
    '在所有在线测量之后，用种子 11 分别重建一次（HNSW 8 线程、PQ 6 线程），保留原索引用于查询复核。计时不含加载、序列化与检查。PQ 训练含采样和聚类。HNSW 并行插入的图拓扑可能与存档不同。','']
tab(['索引','线程','训练 s','插入 s','合计 s','峰值 RSS MiB'],[[z['arm'],z['threads'],*[fmt(z[k]) for k in ['train_s','add_s','build_s','peak_MiB']]] for z in rows('linux_builds')])
changed=rows('archive_comparison')
bad=sum(int(x['full_disagreements']) for x in changed)
L+=[f"可交叉核验的 {len(changed)} 组单索引输出与 Windows 存档比较，前五集合变化累计 {sum(int(x['seed_set_diff']) for x in changed)} 题次，完整覆盖状态变化累计 {bad} 题次。不同进程数和执行模式均已核对 ID。",'',
    '[所有工作点](operating_points.csv) · [逐轮计时](rounds.csv) · [并发前沿图](throughput.pdf) · [预算表](table4.csv) · [内存快照](pss_samples.csv) · [同机建图](linux_builds.csv) · [内存分账](memory.csv) · [封存选择](selection.lock.json) · [主机信息](../host.json)','']
(d/'results.md').write_text('\n'.join(L),encoding='utf8')
