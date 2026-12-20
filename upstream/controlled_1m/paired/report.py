"""Render descriptive detail tables, keeping blanks distinct from observed zeros."""
from pathlib import Path
import csv
d=Path(__file__).resolve().parent
def read(name):
    with (d/'tables'/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def key(r):return r['arm'],r['basis'],r['seed']
seeds=('11','23','37')
pairs={(*key(r),r['pool']):r for r in read('pairs')}
pos={(*key(r),r['rank']):r for r in read('positions') if r['pool']=='holdout'}
deg={key(r):r for r in read('degree') if r['pool']=='holdout'}
co={key(r):r for r in read('cooccurrence')}
intv={(r['arm'],r['basis'],r['metric']):r for r in read('intervals_pp')}
mech={(*key(r),r['rank'],r['group']):r for r in read('mechanism') if r['population']=='all'}
def gap(x):return f'{int(x):+d}' if int(x) else '0'
def pp(x):return f'{float(x):+.2f}' if x!='NA' else 'NA'
def pct(x):return f'{float(x):.2f}' if x!='NA' else 'NA'
def join(items):return ' / '.join(map(str,items))
def fmt(r,k):return gap(r[k]) if r else 'NA'
def series(a,b,k,pool='holdout'):return join([fmt(pairs.get((a,b,s,pool)),k) for s in seeds])
def dots(r,t):
    return '['+pp(r[t+'_lo'])+', '+pp(r[t+'_hi'])+']' if r[t+'_lo']!='NA' else '—'
def table(head,rows):
    L.append('| '+' | '.join(head)+' |');L.append('|---|'+'---:|'*(len(head)-1))
    for row in rows:
        assert len(row)==len(head)
        L.append('| '+' | '.join(map(str,row))+' |')
    L.append('')
lowmid=[(a,b) for a in 'DE' for b in ('low','mid','high')]
anchors=[('D','anchor93'),('E','anchor96'),('E','anchor98')]
fixed=[(a,'fixed') for a in 'ABCDE']
labels={'low':'90–93','mid':'94–96','high':'96.5–98.5','fixed':'固定','anchor93':'H128 / P48×100','anchor96':'H128 / P64×200','anchor98':'H256 / P128×400'}
def title(a,b):return a+' '+labels[b]
L=['# 百万段落索引重建实验｜三种子结果','',
   '## 主要发现','', '__FINDINGS__','',
   '以下差值均为 HNSW 减精排 IVF-PQ，种子顺序为 11、23、37。主表复用 2,000 道 HotpotQA 留出题，20 题对应 1 个百分点。首位命中要求精确第一名带标注且出现在原生前五。完整覆盖要求两轮标题扩展后前 15 项含全部标注证据。Restore-1 为双方分别补回缺失的精确首位，重新扩展后再作差。','',
   '![各构建的完整证据覆盖差](tables/preview.png)','',
   '## 固定搜索参数下的建图变化','',
   '各图用 H256，对照同一编码下的 P24×100。A 是原编码原序，B 是 FP32 原序，C 起用同一乱序。A、B、C 采用 16/40，D 采用 16/200，E 采用 32/200。相同 efSearch 不保证相同计算量或延迟。','']
table(['图','标注首位差（题）','完整覆盖差（题）','补回后差（题）','完整覆盖均差（百分点）'],
      [[a,*[series(a,b,k) for k in ('first_gap','full_gap','fix_gap')],pp(intv[a,b,'full']['mean_available'])] for a,b in fixed])
L+=['## 只用 358 道校准题选点','',
   '两个方法的校准 Recall@5 均须落在同一闭区间，且差距不超过 1 个百分点。缺测记 NA。表中区间约束校准集，留出集数值在下表另列。原网格中种子 11 的 E 低档仍为 NA，新增 E 低深度扫描单列计入扩展网格。','']
table(['图与区间（%）','标注首位差（题）','完整覆盖差（题）','补回后差（题）','有效种子数'],
      [[title(a,b),*[series(a,b,k) for k in ('first_gap','full_gap','fix_gap')],intv[a,b,'full']['available']] for a,b in lowmid])
R=[]
for a,b in lowmid:
    for s in seeds:
        r=pairs.get((a,b,s,'holdout'))
        if not r:continue
        R.append([title(a,b),s,r['H']+' / '+r['P'].replace('x','×'),join(pct(r[x]) for x in ('H_cal','P_cal')),join(pct(r[x]) for x in ('H_R5','P_R5')),pp(r['R5_gap']),join(r[x] for x in ['H_full','P_full'])])
table(['图与区间（%）','种子','参数','校准 R5（%）','留出 R5（%）','留出差（百分点）','完整覆盖（题）'],R)
L+=['### 固定工作点复验','',
    '以下三对来自对种子 11 的事后检查。即使不符合校准条件也保留，同一对参数若与上表重合，只算一次观测。原讨论中 E H128 的 2,000 题结果与 P64×200 的严格子集混用了分母。统一使用全量后，种子 11 首位差为 −48 题，完整差为 −50 题，校准差为 18/1,790，即 1.0056 个百分点。','']
table(['工作点','完整覆盖差（题）','严格子集差（题）','原 800 题差','追加 400 题差'],
      [[title(a,b),*[series(a,b,'full_gap',pool) for pool in ('holdout','holdout_strict','original','additional')]] for a,b in anchors])
L+=['严格子集剔除精确第 1 至 6 名相邻内积分差不超过 1e−12 的问题，FP32 留出集余 1,996 题。其余题池采用各自分母。','',
    '## 跨构建与跨问题的不确定性','',
    '完整覆盖差以百分点计。构建区间按三次配对差计算 t 区间，自由度 2。问题区间对 2,000 个题号同步重采样一万次，固定这三组索引。两者均为未作多重比较修正的 95% 描述性区间。缺少任何构建的匹配行不计算区间。','']
table(['比较','均差','构建区间','问题区间'],[[title(a,b),pp(r['mean_available']),dots(r,'seed_t'),dots(r,'question')] for a,b in fixed+lowmid for r in [intv[a,b,'full']] if r['available']=='3'])
L+=['## 首位损失与尾部补偿','',
    '各列是每个精确名次在原生前五中的净命中数。五列之和等于 Recall@5 的命中数差，分母为 10,000。未标注不等同于无关。末列是事后同题检查，分母为仅 PQ 命中标注首位的题，分子还要求同一题至少一个未标注第 4 或 5 名仅被 HNSW 命中。','']
R=[]
for a,b in lowmid:
    for s in seeds:
        k=(a,b,s)
        if k not in co:continue
        u=co[k]
        R.append([title(a,b),s,*[gap(pos[*k,str(i)]['net']) for i in range(1,6)],u['same_question']+' / '+u['P_only_annotated_first']])
table(['图与区间','种子','1','2','3','4','5','同题数 / 首位漏检数'],R)
L+=['## 两侧索引诊断','',
    '固定参数下，先限定精确第一名为标注段落，再在各图中分别比较仅 PQ 命中与双方命中的底层入度。单元格为两组中位数及仅 PQ 命中的题数。','']
table(['图','种子 11','种子 23','种子 37'],[[a,*[f"{float(r['median_P_only']):g} / {float(r['median_both']):g}（n={r['P_only']}）" for s in seeds for r in [deg[a,b,s]]]] for a,b in fixed])
L+=['IVF 侧使用索引实际倒排归属，在每题 1,024 个质心中按内积降序排位。下表列出全部首位和全部第 4、5 名的质心排名中位数，以及两种单边命中子集。末列仅分解 HNSW 独自命中的第 4、5 名，依次是未探测列表、列表已探测但未进候选集、精排后未进前五的目标数。','']
R=[]
for a,b in lowmid:
    for s in seeds:
        if (a,b,s) not in co:continue
        def item(r,g):return mech[a,b,s,r,g]
        h=item('45','H_only');q=item('1','P_only')
        def med(x):return f"{float(x['median_centroid_rank']):g}" if x['n']!='0' else 'NA'
        R.append([title(a,b),s,join([med(item('1','all')),med(item('45','all'))]),med(q)+' ('+q['n']+')',med(h)+' ('+h['n']+')',join(h[k] for k in ['outside','shortlist_loss','rerank_loss'])])
table(['图与区间','种子','全部 1 / 4–5','仅 P 命中 1（n）','仅 H 命中 4–5（n）','未探测 / 候选 / 精排'],R)
L+=['__MECHANISM__','',
    '## 适用范围和复核入口','',
    '种子 11 用于发现现象。两个新种子更换建图层级、插入置换和 PQ 训练随机数，所有种子复用同一批题和向量。三次建图不等于 6,000 个独立样本。补充协议在新增实验前本地冻结，未作外部预注册。多线程插入有调度差异。种子 37 首次 A 档写盘后中断，未校验文件封存，正式统计使用续跑新建且通过验证的 A 档。','',
    '当前实验检验检索阶段的证据覆盖。它不估计答案 F1、等延迟、等吞吐或等内存下的优胜者，也无法单凭入度或质心排名确定因果关系。','',
    '[补充协议](protocol.md) · [选点判定](tables/matches.csv) · [逐对结果](tables/pairs.csv) · [区间](tables/intervals_pp.csv) · [位置分解](tables/positions.csv) · [同题检查](tables/cooccurrence.csv) · [入度](tables/degree.csv) · [倒排归因](tables/mechanism.csv) · [建图成本](tables/cost.csv) · [矢量图](tables/contrasts.pdf) · [离线复现说明](offline.md)','']
text='\n'.join(L)
for k in ['FINDINGS','MECHANISM']:
    text=text.replace('__'+k+'__',(d/(k.lower()+'.txt')).read_text(encoding='utf-8-sig').strip())
(d/'results.md').write_text(text,encoding='utf8')

