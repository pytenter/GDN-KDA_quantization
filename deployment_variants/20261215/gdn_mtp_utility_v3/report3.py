"""Render from measured inputs only. Offline and formal results cannot be substituted."""
from tables3 import *
from chart3 import plots
from datetime import datetime,timezone
from stat3 import extract,summary
LABEL={'speed8':'8K','speed32':'32K','v3':'Utility-v3','v2':'Utility-v2','svip-opt':'SVIP optimized','dloop-full':'DLoop Full Gate','dloop':'DLoop Gate 3/6','ar':'AR','forced':'V3 强制 b=1','period':'最佳固定间隔','static':'最佳静态位置','single':'单次判断','uncertainty':'不确定性间隔','noearly':'不提前锁定','matched':'同预测器的 V2 收益头','shared':'共享权重','refit':'独立校准','adaptive':'V3 自适应','a1':'V3-A1','a2':'V3-A2','hibana':'Hibana'}
LABEL.update({'sched0':'每 1 枚','sched1':'每 2 枚','sched2':'每 3 枚','sched3':'每 4 枚','sched4':'1,2,4,8,12','sched5':'1,3,6,10,14','sched6':'3,6,9,12','once1':'仅 m=1','once2':'仅 m=2','once3':'仅 m=3'})
COLUMNS={'group':'输入','method':'方法','oracle_bin':'最优深度','k':'平均 k','kmin':'Kmin','k1':'k=1 比例','k2':'k=2 比例','share':'占比','L':'接受/轮','N':'提交/轮','tpr':'提交/轮','ms':'毫秒/轮','checks':'判断/轮','wasted':'白猜/轮','missed':'错失/轮','depth_loss':'深度损失','exec_loss':'执行损失','loss':'收益损失','tok_s':'解码 tok/s','first3':'早期估计 tok/s','lock1':'首次锁定 tok/s','depth_mae':'深度 MAE','mae':'接受 MAE','bce':'BCE','ece':'ECE','brier':'Brier','model':'预测器','kind':'策略','set':'间隔集','depth':'平均 k','overhead_us':'附加 µs/轮','stage':'来源','component':'测量项','n':'样本数','mean':'均值','median':'中位数','p95':'P95','end_tok_s':'端到端 tok/s','ttft':'TTFT 秒','total_s':'请求秒','output':'输出长度','eos_pct':'EOS %','peak_alloc_MiB':'峰值 MiB','delta_pct':'变化 %','lo':'下界 %','hi':'上界 %','wins':'胜题','prompts':'题数','holm':'Holm p','candidate':'V3 tok/s','baseline':'对照 tok/s','wall_ms':'毫秒/轮','accept_rate':'接受率','interval':'平均 b','short':'k≤2','deep':'k>7','waste':'白猜/轮','dimension':'分层','stratum':'类别','mode':'方案','confidence_band':'首枚置信度','gpu_graph_us':'GPU µs','numpy_us':'CPU µs','sync_us':'等待 µs','switch_us':'切图 µs','identical':'输出相同','paired_valid':'有效题','subset':'子集','draft_ms':'草稿 ms','verify_ms':'验证 ms','control_ms':'预测 ms'}
TITLES=['V2 与对照的损失分解','最低深度消融','特征组贡献','连续接受预测器','继续判断的价值模型','可选决策间隔','相同预测器下的间隔对照','系统成本，单位 µs','独立提示上的在线性能','相对对照的配对变化','每轮的提议、接受和判断','任务类型和设备分层']
FIGS=['固定深度曲线','选择深度分布','首枚置信度和深度','连续接受概率校准','继续判断的净价值','决策间隔与锁定','判断次数和在线吞吐','决策价格敏感性','深度和执行成本的损失','配对变化和置信区间']
def fmt(v):
    if pd.isna(v):return '—'
    if isinstance(v,(float,np.floating)):return f'{v:.3f}'
    return LABEL.get(str(v),str(v))
def table(x,cols):
    cols=cols.split()
    rows=['| '+' | '.join(COLUMNS.get(k,k) for k in cols)+' |','|'+'|'.join('---:' if pd.api.types.is_numeric_dtype(x[k]) else '---' for k in cols)+'|']
    return '\n'.join(rows+['| '+' | '.join(fmt(v) for v in item)+' |' for item in x[cols].itertuples(index=False,name=None)])
def append_totals(d,z,src):
    prof=d['08_system']
    p=prof[(prof.stage=='finaldiag1')&prof.component.isin(['predict_us_round','draft_total_us_round','draft_graph_us_round','target_verify_us_round'])].pivot(index=['group','method'],columns='component',values='mean')
    x=z.copy()
    for c,ks in [('draft_ms',['draft_total_us_round','draft_graph_us_round']),('verify_ms',['target_verify_us_round']),('control_ms',['predict_us_round'])]:
        x[c]=[sum(p.at[(g,m),k] for k in ks if k in p.columns and pd.notna(p.at[(g,m),k]))/1000 if (g,m) in p.index else np.nan for g,m in zip(x.group,x.method)]
    d['11_behavior']=x
def main(mode):
    released=mode=='all'
    out=Path('report')/('final' if released else 'development')
    out.mkdir(exist_ok=True,parents=True)
    d=getdata();notes=[]
    if released:
        src=Path('report/extend');status=read(src/'completion.json')
        cfg=read(T/'final-controller.json')
        assert status['valid']==96*3*sum(1+len(v) for v in cfg['methods'].values())
        d['09_online']=pd.read_csv(src/'performance.csv')
        d['10_paired']=pd.read_csv(src/'paired.csv')
        append_totals(d,d['09_online'],src)
        d['12_transfer']=pd.read_csv(src/'strata.csv')
    for k,v in d.items():
        if len(v):v.to_csv(out/(k+'.csv'),index=False)
    plots(d,out/'figures')
    def head(i,key,x,cols):
        notes.extend([f'## 表 {i}　{TITLES[i-1]}',table(x,cols),f'[完整明细]({key}.csv)'])
    notes+=['# Qwen3.5-9B 原生 MTP 的成本感知调度','本轮用两张普通 RTX 4090，每张卡独立执行 TP1、batch 1。模型权重和 KV 保持 BF16，GDN 状态为 FP32。ReplaySSM 采用 32 槽，目标验证和草稿延伸均使用 32 路分组 Split-KV 和完整历史。草稿与目标模型权重全部冻结。']
    if released:
        notes.append(f"两档共 {status['valid']} 条正式请求。每档 96 个独立提示，各重复 3 次。前 64 题的统计单独保留，扩展面板按预先冻结的顺序纳入后 32 题。")
        for g in DATASETS:
            z=d['09_online'].query("group==@g")
            w=z.loc[z.tok_s.idxmax()];v=z[z.method=='v3'].iloc[0];spec=cfg['chosen'][g]
            notes.append(f"{LABEL[g]} 选定 {spec['definition']}。V3 达到 {v.tok_s:.3f} tok/s，最高为 {fmt(w.method)} 的 {w.tok_s:.3f} tok/s。固定间隔采用 {fmt(spec['controls']['period'])}，静态位置采用 {fmt(spec['controls']['static'])}。")
            sig=d['10_paired'].query("group==@g and subset=='all'")
            for key in dict.fromkeys([spec['fixed'],'v2','svip-opt','dloop-full',spec['aliases']['period'],spec['aliases']['static'],spec['aliases']['forced']]):
                s=sig[sig.method==key].iloc[0]
                verdict='正向证据' if s.lo>0 and (s.holm<.05 or pd.isna(s.holm)) else ('负向证据' if s.hi<0 and (s.holm<.05 or pd.isna(s.holm)) else '证据不足')
                notes.append(f"- 相对 {fmt(key)} 的吞吐变化为 {s.delta_pct:+.3f}%，95% 区间 [{s.lo:.3f}%, {s.hi:.3f}%]，{verdict}。")
        subset=d['10_paired'].query("subset=='all' and holm==holm")
        stable=(subset.lo.gt(0)&subset.holm.lt(.05)).all() and len(subset)>0
        notes.append('两个长度下的主要对照均支持调度收益，可以安排跨架构复核。' if stable else '主要对照尚未全部获得正向证据。暂不把自适应间隔作为已证实的论文核心贡献，建议先补同输出核验和更广任务分布，再决定跨架构复核。')
        notes.append('论文仍需外部任务质量证据、跨设备或跨架构独立复核和更强的性能归因。本研究只测试原生 MTP 门控适配，没有训练或加载专用 DLoop 权重。')
    else:notes.append('**开发阶段报告**。表 1～7 为同前缀离线结果。当前按离线领先的候选展示间隔消融。表 8 使用独立实测。正式测试未闭合，表 9～12 和在线图不提前填数。')
    notes+=['## 样本和正确性','原始 2,892 个前缀，每个 15 档各 3 次。保留全部 130,140 条记录及首次差异。2,852 个严格一致前缀用于拟合，排除 40 个分叉样本，其中 22 个还呈非单调。先按题分四折，再在训练侧按题交叉拟合。旧控制器 24 个分组复算一致。全量和严格曲线分列见 [固定深度](fixed.csv)。','旧题按 ID、原文与模板化 token 哈希排除。8K 与 32K 分别有 112 与 122 道合格新提示，每档先留 16 题筛选，余下取同样的 96 题。SPEED-Bench v1.1 low entropy，贪心、关闭思考、自然 EOS、上限 4,096。不同重复交换 GPU，同一提示与重复内所有对照都在同卡。']
    for tag in ['gate0','gate1']:
        p=R/tag
        if (p/'verified.json').exists():
            s=read(p/'verified.json');a=read(p/'action-parity.json')
            notes.append(f"{tag} 的 GPU {s['device']} 已核验 {s['requests']} 请求，CPU 与 CUDA Graph 控制动作核对 {a['checks']} 个。自然停止 {s['stops'].get('stop',0)} 条，触顶 {s['stops'].get('length',0)} 条。k=1、2 覆盖首拒、全收、跨环合并，k=2 另有部分接受。")
        if (A/(tag+'-forks.json')).exists():
            for f in read(A/(tag+'-forks.json')):
                if f.get('first_diff'):
                    notes.append(f"{f['key']} 在第 {f['first_diff']} 枚出现跨深度首差，目标前两名分差为 {f['first']['margin']:.3f} 和 {f['second']['margin']:.3f}。同宽分段与连续执行一致。跨宽结果与近并列分数的数值差异相符，无法保证任意前缀逐 token 一致。")
    notes+=['## 调度逻辑','对观察到的前 m 个草稿，先预测连续接受概率。Logistic 使用按位置的多输出概率和单调约束。Hazard 仅使用已接受到前一位置的合法样本，条件概率连乘。MLP 使用 32 或 32×32 隐层。直接回归与成本加权回归拟合累计提交量。F1 是可见 token 置信度，F2 加累计统计，F4 加上下文和训练侧成本表。冻结轨迹没有合法的逐轮历史，因此 F3 留作后续实验。','每个 k 的预期提交为 1 加连续接受概率之和，减去参考吞吐乘以该动作预计耗时，得到锁定效用。第二个预测器由后向递推的折外收益拟合。D1 预测继续价值再减预测终止价值，D2 拟合同前缀净收益，D3 将净收益拆为共享均值和更强正则的分间隔残差，D4 另拟合残差方差并扣减不确定性。B、C 按熵或收益差分箱后从数据学习动作。','每轮从 m=1 起，若最佳继续收益为正，额外生成 b 枚并重判，否则锁定 k。直达草稿的基准成本已在逐深度整轮时间中，只另收分段差价与新增判断的观测、预测和标量回读成本。所有策略在 m+b<15 时才能继续。正常轮提交 L+1，结束轮以实际提交为准。']
    for g in DATASETS:
        row=d['loss-total'].query("group==@g and method=='v2'").iloc[0]
        z=d['confidence'].query("group==@g and method=='v2'").set_index('confidence_band')
        notes.append(f"{LABEL[g]} 的 V2 相对事后动作平均损失 {row.loss:.3f} 个等效 token，深度选择贡献 {row.depth_loss:.3f}，额外执行开销贡献 {row.exec_loss:.3f}。低置信度四分位白猜 {z.loc['Q1','wasted']:.3f} 枚，高置信度四分位仍错失 {z.loc['Q4','missed']:.3f} 枚。深度损失还包含不可提前知道的未来信息，不能全部归因于分类误差。")
    head(1,'01_loss',d['01_loss'],'group method oracle_bin share k L N ms checks wasted missed depth_loss exec_loss')
    head(2,'02_min',d['02_min'],'group kmin tok_s k k1 k2 tpr checks')
    head(3,'03_features',d['03_features'],'group method bce brier ece mae depth_mae loss first3')
    head(4,'04_forecast',d['04_forecast'],'group method bce brier ece mae depth_mae loss lock1 first3 gpu_graph_us numpy_us')
    notes.append('表 3、4 的早期速度合并 m=1、2、3 单次锁定结果，预测时间为独立测量中位数。两档共享预测器。表 5 固定入选预测器与间隔集，表 6 固定预测器及继续模型。完整交叉结果见 [离线扫描](sweep.csv)。')
    head(5,'05_value',d['05_value'],'group model kind set tok_s depth checks overhead_us')
    head(6,'06_steps',d['06_steps'],'group model kind set tok_s depth checks overhead_us')
    notes.append('间隔集 1～4 分别为 {1}、{1,2}、{1,2,3,4}、{1,2,3,4,6}。表 7 共享权重固定预测及成本，限制动作。独立校准在训练侧用相同三点预算调整参考吞吐，继续收益头重新拟合，确定性静态规则没有额外动作头。匹配版 V2 使用预测锁定价值形成配对优势，旧 V2 独立列在表 1 与在线对照。')
    head(7,'07_intervals',d['07_intervals'],'group mode method tok_s depth checks overhead_us')
    z=d['08_system'];mini=z[((z.stage=='CPU-GPU')&(z.method.isin(['V2','logit-F1','logit-F12'])))|((z.stage=='parts0')&(z.method=='pick0')&(~z.component.str.contains('_us_call|wall_launch|gpu_span')))]
    head(8,'08_system',mini,'stage group method component n mean median p95')
    notes+=['单独 top2 和熵为独立参考操作，线上已由共享 Triton 归约合并。特征留在显卡，控制器和成本表预捕获，动作需要一次标量回读。同步可能包含等待前序草稿的时间。主机调度残差含调度与传输，不能视为 Python 的独占耗时。GPU 区间有嵌套，禁止相加替代墙钟。价格敏感性模拟固定动作，仅替换每次判断费用。','[原始决策间隔](actions.csv) · [价格模拟](price.csv) · [分位数分析](confidence.csv) · [最低深度的置信度分层](min-confidence.csv)']
    if 'screen' in d:notes+=['## 在线开发集筛选',table(d['screen'],'group method tok_s')]
    if 'controls' in d:notes+=['## 在线开发集调参',table(d['controls'],'group method tok_s')]
    if released:
        notes.append('吞吐为扣除首个非空流式包后，累计提交 token 除以累计秒数。每题三次重复聚类，按提示成组重采样 10,000 次，双侧配对随机置换检验，主要对照在两档共同做 Holm 校正。相同执行规则只计一次。结果还按输出哈希一致、GPU、重复、任务类别分层。')
        head(9,'09_online',d['09_online'],'group method n tok_s end_tok_s ttft total_s output eos_pct peak_alloc_MiB')
        head(10,'10_paired',d['10_paired'].query("subset in ['all','same']"),'group method subset prompts identical delta_pct lo hi median wins holm')
        head(11,'11_behavior',d['11_behavior'],'group method wall_ms k L N accept_rate checks interval LOCK CONTINUE short deep waste draft_ms verify_ms control_ms')
        notes.append('表 11 的草稿、验证、控制器三项来自独立开发提示分项诊断，仅用于定位成本，正式测速未插入这些事件。轮统计排除零输出轮，完整耗时仍覆盖这些工作。AR 不执行草稿。')
        head(12,'12_transfer',d['12_transfer'].query("dimension!='repeat'"),'group method dimension stratum n tok_s ttft output')
    notes+=['## 配图']
    for i,title in enumerate(FIGS,1):
        base=f'figures/fig{i:02}'
        if (out/(base+'.png')).exists():notes.extend([f'### 图 {i}　{title}',f'![{title}]({base}.png)',f'[PDF]({base}.pdf) · [绘图数据]({base}.csv)'])
    notes.append('复算入口为 src/report3.py。所有时间以收据为准。独立测试结束前不得把离线估计或开发集筛选写成正式结果。')
    (out/'REPORT.md').write_text('\n\n'.join(notes)+'\n')
    write(out/'integrity.json',{str(x.relative_to(out)):file_hash(x) for x in sorted(out.rglob('*')) if x.is_file() and x.name!='integrity.json'})
    print('REPORT',out,'tables',len(d))
if __name__=='__main__':main(sys.argv[1])
