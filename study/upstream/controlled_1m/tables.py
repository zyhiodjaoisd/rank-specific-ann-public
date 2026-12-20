"""Build presentation tables directly from seed 11 traces and paired CSVs. No selection on held-out outcomes."""
from pathlib import Path
import csv, json, numpy as np,sys
p=Path(__file__).resolve().parent;r=p/'results';tr=p/'seed11'
def load(f):return json.loads(f.read_text(encoding='utf-8'))
def read(name):
    with (r/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def table(head,rows):
    return '\n'.join(['| '+' | '.join(map(str,v))+' |' for v in [head,['---']+['---:']*(len(head)-1),*rows]])
def entry(x):return f"{float(x):.2f}"
def delta(a):return f"{int(a):+d}" if int(a) else "0"
def output(f,rows):
    with (r/(f+'.csv')).open('w',encoding='utf8',newline='') as fh:
        w=csv.DictWriter(fh,list(rows[0]));w.writeheader();w.writerows(rows)
def pair(row,k):return row['H_'+k]+' / '+row['P_'+k]
def recall(row):return ' / '.join(entry(row[x+'_R5']) for x in ('H','P'))
def differences(row):return [delta(row[x]) for x in ['first_gap','full_gap','fix_gap']]
A=[row['arm'] for row in read('holdout')]
labels=dict(A='原编码原序 16/40',B='FP32 原序 16/40',C='FP32 乱序 16/40',D='FP32 乱序 16/200',E='FP32 乱序 32/200')
pairs={(row['arm'],row['basis'],row['pool']):row for row in read('pairs')}
def fixed(k,pool='holdout'):return pairs[k,'fixed',pool]
text=['# 首种子五档重建记录','种子 11。H 为 HNSW，P 为精排 IVF-PQ。所有成对数量按 H / P 排列，差值一律取 H 减 P。正数表示 H 多找回。每道题仅计一次。图参数列按 M / efConstruction 排列。']
if len(A)<5:text+=['当前为中间结果，未完成档位不作推断。']
text+=['## 固定配置，2,000 道 HotpotQA 留出题','H 的 efSearch 为 256，P 探测 24 个列表并对 100 项精排。R5 为前五个 ID 与穷举前五的重合率。首位命中计数限定在精确第一名为标注证据且出现在检索前五的题。完整指两轮标题扩展后前 15 项含全部标注。Restore-1 使用真值近邻补齐缺失首位，移出得分最低的项后重新扩展，不使用证据标签决定动作。']
rows=[]
for k in A:
    u=fixed(k)
    rows.append([k+' '+labels[k],recall(u),u['eligible1'],pair(u,'first'),pair(u,'full'),u['Honly']+' / '+u['Ponly'],delta(u['full_gap']),pair(u,'fix'),delta(u['fix_gap'])])
text.append(table(['图','R5 %','首位有标注','首位命中','完整','各自独胜','完整差','Restore-1','干预后差'],rows))
text+=['## 各池的固定配置差值','每格依次列出首位标注命中差、完整题数差和 Restore-1 后完整题数差。下表的原始组包含 HotpotQA 518 题和 MuSiQue 282 题，分行结果不可再相加至总数。']
text.append(table(['题池',*A],[[name,*[' / '.join(differences(fixed(k,tag))) for k in A]] for tag,name in [('cal','校准 358'),('original','原始 800'),('original_hotpot','其中 HotpotQA'),('original_musique','其中 MuSiQue'),('additional','追加 400'),('holdout','留出 2,000'),('holdout_strict','留出排除前五同分')]]))
text+=['## 只用校准题选择召回率接近的配置','双方校准 R5 均在 90%–93%，相差不超过 1 个百分点。先最小化召回率差，再按两者均值距 91.5% 的距离及较小参数破同分。不使用留出题重新选参。留出题的差距超过 1 个百分点时单独标注，不能据此主张等召回或等时延。']
rows=[]
for k in A:
    if (k,'matched','cal') not in pairs:
        rows.append([k,'无可用组合','—','—','—','—','—','—']);continue
    a=pairs[k,'matched','cal'];u=pairs[k,'matched','holdout']
    rows.append([k,a['H']+' / '+a['P'],recall(a),recall(u),'是' if abs(float(u['H_R5'])-float(u['P_R5']))<=1 else '否',pair(u,'first'),pair(u,'full'),pair(u,'fix')])
text.append(table(['图','选择','校准 R5 %','留出 R5 %','留出差≤1 pp','首位命中','完整','干预后'],rows))
text+=['## 结构诊断与核算','以下入度为底层有向入度的中位数。仅 P 命中与两者命中的分组均只统计标注首位。分组随图和编码改变。建图耗时仅含 add 阶段，峰值为该进程在最后一次 add 后读到的历史峰值工作集，含映射的向量、分配与临时内存。MB 为十进制。A 与 GPU 编码并行，前几档可能与 2Wiki 对照并行。']
d={(x['arm'],x['group']):x for x in read('mechanism') if x['pool']=='holdout' and x['basis']=='fixed'}
rows=[]
for x in read('build_cost'):
    k=x['arm'];f=d.get((k,'P_only'),{});b=d[k,'both']
    rows.append([k,f.get('n','0'),f.get('indegree','—'),b['indegree'],f.get('unreachable','—'),f.get('recovered2048','—'),x['elapsed'],x['peak_MB'],x['size_MB']])
text.append(table(['图','仅 P','仅 P 入度','共同入度','仅 P 不可达','仅 P 加深找回','建图秒','峰值 MB','文件 MB'],rows))
if 'C' in A:
    z=np.load(tr/'fp32_exact.npz');g=np.load(p/'gold.npy')
    t=z['ids'][:,0];s=(np.arange(len(t))>=1558)&(t[:,None]==g).any(1)
    def first(a):return (a==t[:,None]).any(1)
    pc=first(np.load(tr/'fp32_pq_eval.npz')['P24x100_ids'])
    cohort=s & pc & ~first(np.load(tr/'C_eval.npz')['H256_ids'])
    follow=[]
    for k in [v for v in 'BCDE' if v in A]:
        a=np.load(tr/(k+'_eval.npz'));gr=np.load(tr/(k+'_graph.npz'))
        assert np.array_equal(gr['rank1'],t)
        u=dict(arm=k,n=int(cohort.sum()))
        for var in ['indegree','outdegree','level','from_entry','to_entry']:
            vals=gr[var][cohort];vals=vals[vals>=0]
            u[var]=float(np.median(vals)) if len(vals) else 'NA'
        for ef in [128,256,512,1024,2048]:
            u['H'+str(ef)]=int((cohort&first(a['H'+str(ef)+'_ids'])).sum())
        follow.append(u)
    output('same_targets',follow)
    text+=['### 追踪相同的首位段落','事后机制检查固定 C 档中仅 P 找回的留出题标注首位，查看同一批目标在其余 FP32 图的入度及各搜索深度下能重新找回多少。按 C 的失败筛选会偏向其他条件，不能用这一子集估计总体收益。无向量精度切换。',table(['图','目标数','入度中位','128','256','512','1024','2048'],[[x['arm'],x['n'],x['indegree'],*[x['H'+str(a)] for a in [128,256,512,1024,2048]]] for x in follow])]
text+=['## 同分和解释边界','严格子集排除前五任一相邻边界（含第五与第六）间隔不超过 1e−12 的题。']
text.append(table(['向量','题池','n','第 1','第 5','第 15','前五任一'],[[x[k] for k in ['embedding','pool','n','tie1','tie5','tie15','any1to5']] for x in read('ties') if not x['pool'].startswith('original_')]))
if (p/'wiki/report.json').exists():
    z=load(p/'wiki/report.json')
    text.append('2Wiki 独立同分核对。原先 '+str(z['old']['total'])+' / 2,000 题同分，统一 FP32 后 '+str(z['fp32']['total'])+' 题。消失 '+str(z['resolved'])+' 题，新增 '+str(z['newly_tied'])+' 题。原来同分的题中有 '+str(z['old']['same_tokens_any'])+' 题至少有一对同分段落的输入令牌完全相同。此处未重建 2Wiki 的检索索引。')
text+=['本表基于一个配对种子和曾用于其他实验的问题。固定随机种子无法消除并发插入的调度差异。A 到 B 同时改变文档与查询的编码实现、设备和精度。B 到 C 改变插入次序及文档与层级分配的对应关系。C 到 D 改变构建搜索宽度，D 到 E 改变 M 及层级分布。单因素链无法估计全部交互。没有进行跨种子推断，也未测答案 F1、等时延或等内存优势。']
(target:=r/'seed11.md').write_text('\n\n'.join(text)+'\n',encoding='utf8')
print('OK',target,len(A))

