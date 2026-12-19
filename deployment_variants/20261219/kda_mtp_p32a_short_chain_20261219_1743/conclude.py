"""Chinese report for the frozen P3.2a receipts, not a model-selection program."""
from publish import index,md,fmt
from shared import *
import sys
def report(d):
    def tab(f):return rows(d/(f+'.csv'))
    def at(f,b,**kw):return index(tab(f),band=b,**kw)
    def pair(b,p):return at('T7_pairs',b,policy=p)
    def perf(b,p):
        r=pair(b,p)
        return f"{fmt(r['net_pct'])}% [{fmt(r['lo'])}%, {fmt(r['hi'])}%]"
    def two(func):return ' / '.join(func(b) for b in ('8K','32K'))
    def g(b,t,f):return fmt(at('grade',b,task=t,group=f)['AUC'])
    def vals(f,field,**kw):return two(lambda b:fmt(at(f,b,**kw)[field]))
    def pe(p,field):return two(lambda b:fmt(pair(b,p)[field]))
    def num(f,field,**kw):return two(lambda b:at(f,b,**kw)[field])
    def diag(b):
        r=at('full_stops',b,feature='F2')
        return f"{r['L1_stops']}/{r['L1_total']}（{fmt(r['L1_stop_pct'])}%）"
    def rname(k):return {'P2':'分段 Fixed-2','Native2':'原生 Fixed-2','DF2':'自适应 {1,2} · 历史','EF2':'自适应 {2,3} · 历史','EF1':'自适应 {2,3} · 累计','DF0':'自适应 {1,2} · 当前','OLD':'P3.1 原控制器'}[k]
    def main():
        rs=[]
        for b in ('8K','32K'):
            for k in ('Native2','P2','OLD','DF0','DF2','EF1','EF2'):
                r=dict(pair(b,k));r['policy']=rname(k)
                rs.append(r)
        return md(rs,'band policy rate0 fee_us rate_net net_pct lo hi native_pct','输入 对照 零成本tok/s 控制µs/轮 净tok/s 对分段% 下界% 上界% 对原生%')
    def costs():
        v=[]
        for b in ('8K','32K'):
            for code,name in [('P2','1→2'),('P3','2→3')]:
                r=at('T2_cost',b,arm=code)
                old=[float(z['old_slope_ms']) for z in tab('price_comparison') if z['band']==b]
                v.append(dict(r,arm=name,old_ms=sum(old)/len(old)))
        return md(v,'band arm old_ms delta_ms lo_ms hi_ms old_price price actual_survival','档位 动作 旧斜率ms 实测ms 下界ms 上界ms 旧门槛 新门槛 实际多交付比例')
    def gains():
        out=[]
        for b in ('8K','32K'):
            for task,tag in [('q2','D'),('q3','E')]:
                for name,where in [('累计','F1-F0'),('历史','F2-F1'),('熵','H-F2'),('概率间隔','M-F2'),('logit间隔','G-F2'),('三项同时加','F3-F2')]:
                    x,y=where.split('-')
                    r=at('increments',b,task=task,change=where)
                    if tag=='D' and x=='F1':s=dict(net=0,delta_us=0)
                    else:s=at('policy_contrasts',b,candidate=tag+x,base=tag+('F0' if y=='F1' and tag=='D' else y))
                    out.append(dict(r,net=s['net'],fee=s['delta_us'],feature=name))
        return md(out,'band task feature change dAUC lo hi dBrier fee net','档位 任务 新增项 比较 ΔAUC 下界 上界 ΔBrier Δµs 净变化%')
    gate=read(d/'combination_gate.json')
    def passing():
        out=[]
        for r in gate['independent']:
            out.append(f"{r['band']} {r['policy']} 有 {sum(i>0 for i in r['folds'])}/4 折为正")
        return '，'.join(out)
    def opportunity(b):
        r=at('streak',b)
        return f"{b} 共 {r['streak_n']} 轮满足条件，连续接受三枚的比例为 {float(r['p3_streak']):.3%}，其余为 {float(r['p3_other']):.3%}，差 {float(r['delta'])*100:.3f} 个百分点，95% 区间 [{float(r['lo'])*100:.3f}, {float(r['hi'])*100:.3f}]"
    def duration(b):
        w=at('early_vs_late',b,feature='F2')
        z=at('T8_overhead',b,policy='EF2')
        return f"{b} 有 {w['changed']} 轮改了动作，按训练折成本每轮多值 {fmt(w['delta_budget_us'])} µs。等价增量为 {fmt(w['delta_tokens_round'])} token/轮，区间 [{fmt(w['lo'])}, {fmt(w['hi'])}]。真实第二次判断相对不判断多花 {fmt(z['fee_us'])} µs/轮"
    def ciwin(b):
        eligible=[r['policy'] for r in tab('T7_pairs') if r['band']==b and r['policy'][0] in 'DEC' and float(r['lo'])>0]
        return (b+' 的探索性区间下界为正的控制器有 '+', '.join(eligible)) if eligible else b+' 没有自适应策略的净提升区间完全高于零'
    costs_train=tab('fold_counts')
    check=read(d/'audit.json')
    scans=tab('scan_requests')
    nstop=sum(r['end']=='stop' for r in scans)
    props=sum(int(r['n']) for r in scans)
    w=read(d/'verification.json')
    deployed=tab('live_preset')
    max_err=max(float(x['prob_error']) for x in deployed)
    foot=[]
    for b in ('8K','32K'):
        for key in ['DF2','EF2']:
            q=pair(b,key)
            v=at('T8_overhead',b,policy=key)
            foot.append(dict(q,interval_l=v['lo'],interval_h=v['hi'],surplus=v['room_us']))
    text=f"""# KDA P3.2a　Ling 的第二枚值得等，第三枚值得猜吗？

**部署建议为分段 Fixed-2。** 在本轮严格同前缀比较中，单把原生两枚改为预定两枚的分段执行，吞吐就提高了 {pe('P2','native_pct')}%。动态选深的收益必须从这条更快的基线开始算。下文斜线分隔的两项始终依次为 8K、32K。

首枚后决定是否停的主要方案净变化为 {two(lambda b:perf(b,'DF2'))}。第二枚后决定是否追加的主要方案为 {two(lambda b:perf(b,'EF2'))}。主要方案均使用累计概率与最近接受历史 F2。{ciwin('8K')}。{ciwin('32K')}。区间未校正多重比较。

[九张完整表](TABLES.md) · [字段与逐轮数据](README.md) · [运行和复算](../../deployment_variants/20261219/kda_mtp_p32a_short_chain_20261219_1743/README.md) · [失败与修复](RECOVERY.md)

{main()}

这里的数字是**单轮同前缀回放**。各决策的分母采用同路径预定动作的实测时间，再加入同起点、相同动作下控制器的实测增量，每项只算一次。直接执行的配对墙钟也在 [原始配对汇总](paired_support.csv) 中。单轮恢复状态、中断后复验和特征采集均不计入上表。没有用这条轨迹报告自然请求速度。

## 证据与样本

- 单张普通 RTX 4090，TP1、batch 1，SGLang 0.5.19，PyTorch 2.9.1+cu128，Triton 3.5.1。BF16 权重和完整 KV，18 层 FP32 KDA、ReplaySSM 32 槽、原生 NEXTN，目标验证与草稿延伸均用 16 路 Split-KV。CUDA Graph 开启。贪心，seed 1，EOS 156895，最多 4096 个新 token。
- 仅使用原来曝光的 32 题，每个输入档各 8 道高熵与 8 道低熵。实际输入为 8961–10225 和 35103–39629 token。没有接触封存题。完整逐轮特征无法由旧记录重建，重新采集一遍固定三枚分段轨迹，共 {props:,} 个输出 token，{nstop} 道自然结束，其余触顶。首包每题一枚，后续共 {check['rounds']:,} 轮。32 个终止轮单列，训练和预测统计保守地全部排除，其中 13 个实际交付少于理论的 L+1。
- 每题取最靠近输出八等分中点的真实起点，去重后 {check['prefixes']} 个。极短题 v3-speed32-096 共 17 枚输出，只有 6 个不重复起点。其中 2 个只剩 3 枚和 1 枚输出，另存记录。其余 {check['strict']} 个严格起点覆盖 32 题，按长度为 128 与 124。没有发生候选不嵌套。
- 每个起点都对照原生和分段的 1、2、3 枚。相同深度逐项核对候选、有效位置、接受、交付、目标 logits 哈希、状态、卷积、目标及草稿 KV 和下一轮草稿种子。独立状态复算相对 L2 最大 {check['max_kda_rel_L2']:.3e}。保留 {check['fixed_timings']} 条预定计时、{check['native_timings']} 条原生两枚计时和 {check['profiles']} 条独立分项诊断。每次重置到相同起点，预定路径禁用决策，三轮交错执行。正式墙钟两端同步 GPU，另测 GPU 事件和主机切图，两套时间不相加。
- 后续独立配对重新沿固定三枚轨迹抵达这些起点，决策只拿到当时可见的草稿和先前完成的接受历史。合格阶段共 {w['validated_requests']} 条请求，逐 token、长度及结束原因与原 A1 吻合。严格样本共 {check['paired_timings']:,} 对实测控制器与预定动作。GPU 对折外 CPU 的最大概率差 {max_err:.3e}。跨进程物理快照摘要均不同。四个短测的有效状态、KV 与 logits 以及全体分支的提交哈希与计数吻合，不能宣称整块物理状态按位相同。见 [复核边界](RECOVERY.md)。
- 首枚预测 q2 的标签是 L≥2，第二枚后预测 q3 的标签是 L≥3，两个任务在决策时均未知已提议位置的接受结果。四折各以 24 题训练和 8 题测试，每折 {min(int(x['train']) for x in costs_train):,}–{max(int(x['train']) for x in costs_train):,} 个非终止训练轮。合并两档训练但分档计价与评估。不复用缺少同定义历史和不确定度的 7039 个训练起点。训练折单独做标准化、拟合和成本估计，无测试折调参。按题、按输入档及熵分层配对重采样 10,000 次，整题保留所有重复，区间为 2.5% 与 97.5% 分位数。模型和四折划分在重采样时固定。

## 1–2　机会主要在哪一端

**第三枚的机会更大。** 同一分段图中，事后只挑 1 或 2 枚可达 +{pe('O12','net_pct')}%，只挑 2 或 3 枚为 +{pe('O23','net_pct')}%，三档任选为 +{pe('O123','net_pct')}%。这些是知道每个起点的实际交付和三次平均成本后，最大化总交付除以总耗时的上限。上限也能利用计时噪声，不能把它当作可实现的预测增益。

1. 首枚后停。全轨迹 F2 在 L=1 时只识别出 {two(diag)}，在 L≥2 上误停 {vals('full_stops','L2plus_stop_pct',feature='F2')}%，少交付 {num('full_stops','lost_tokens',feature='F2')} 枚。L=0 时停下的比例高达 {vals('full_stops','L0_stop_pct',feature='F2')}%。整体能区分草稿好坏，却仍很难识别「第一枚会过，第二枚刚好不过」。[首枚成功条件下的判断](L1_discrimination.csv) 只作事后解释。
2. 第二枚后加。全轨迹 F2 在 {num('full_add','added',feature='F2')} 轮追加，实际可多交付 {num('full_add','win',feature='F2')} 枚，命中率为 {vals('full_add','win_pct',feature='F2')}%，仍错过 {num('full_add','miss',feature='F2')} 个机会。严格同起点上，分别追加 {num('T6_add','added',policy='EF2')} 次，成功 {num('T6_add','success',policy='EF2')} 次。全轨迹按轮加权，等进度抽样则每题至多八个位置，二者权重和用途不同。
3. 上一轮另有 461 个严格起点。[历史数据复算](legacy_natural.csv)另列原生两枚、E 和 F 的自然吞吐。用旧的逐起点成本复算得到三档事后上限 +11.727% / +13.331%。旧 P3.1 的 E 组第 1 次非终止轨迹在 L=1 时建议停 175/4759 和 204/3700，实际仍被补齐。该组自然生成比原生两枚高 3.481% / 2.184%，始终执行两枚。本轮单独量出了执行路径差，不能直接把旧成绩归功于自适应。轨迹不同，历史命中数和本轮比例仅作背景。

## 3–6　能预测什么，能否转成更好的决定

对第二枚，F2 的 AUROC 为 {two(lambda b:g(b,'q2','F2_1'))}，对第三枚为 {two(lambda b:g(b,'q3','F2_2'))}。8K 的首个任务更容易，32K 两者接近。若每题单独计算再等权平均，第二枚为 {vals('within_prompt','mean_auc',task='q2',feature='F2')}，第三枚为 {vals('within_prompt','mean_auc',task='q3',feature='F2')}。尤其在 8K，跨题排序会高估逐轮选择的辨别力。

当前最大概率对第二枚的 AUROC 只有 {two(lambda b:g(b,'q2','F0_1'))}，对第三枚为 {two(lambda b:g(b,'q3','F0_2'))}。8K 单用当前或累计置信度时，没有一次 q3 越过追加门槛。预测准确和动作合算是不同问题。见 [阈值附近校准](price_calibration.csv) 与 [按题辨别力](within_prompt.csv)。

{gains()}

每行相对于该行的基线，净变化指扣除实测控制成本后两策略之比减一。ΔBrier 越低越好。首枚时 F1 与 F0 数学等价，复用同一个拟合。H、M、G 是分别在 F2 基础上的独立增量，不可相加。首枚预测最有用的增量来自历史。32K 的累计置信度对第三枚有小幅增益，额外不确定度的贡献有限，分数排序改善不等于能稳定提升净吞吐。[按策略区间](policy_contrasts.csv) 保留成对差值和开销。

**隐藏向量未测。** 目前的钩子可验证 logits，但未建立 prefill 和提交后延伸两种来源的 MTP 输出头输入行对齐证据。没有为采特征额外运行目标前向，不能据此推断隐藏状态无信息。
"""
    text+=f"""
## 7–8　原线性成本和首枚锁定的问题

{costs()}

原 k=1…15 斜率在两档都高估了第二枚、低估了第三枚。旧斜率取原训练折的均值。两代实现和前缀抽样存在差别，不能把所有差异都归给线性拟合。单看这次同图的两个增量，也不能用同一斜率准确描述它们。上表的打平概率使用全档描述值，实际决策只使用 [训练折的价格](training_costs.csv)。价格为分段固定两枚的训练折 tok/s 乘相邻动作的平均增量秒数。

在 8K，第一枚之后再产生第二枚平均多花 1.442 ms，第二枚之后再产生第三枚多花 2.017 ms。32K 分别是 1.687 和 2.060 ms。目标历史更长，固定两枚每秒提交更少，所以第三枚在 32K 的打平概率反而更低。

**提前锁定会丢信息。** 同样是预测连续接受三枚，F2 只看第一枚时 AUROC 为 {two(lambda b:g(b,'q3','F2_early'))}，看到第二枚后升至 {two(lambda b:g(b,'q3','F2_2'))}。若把两枚直接锁定作为基准，每轮都没有追加机会。强制补一枚也会禁止 k=1。两条规则都过于刚性，但本轮没有理由仅因出现了更多动作就将其替换为高开销控制器。

**过去八轮都至少接受两枚的信号。** {opportunity('8K')}。{opportunity('32K')}。这里只比较具有完整八轮历史的起点。按各折门槛，仅凭这一信号机械追加的全轨迹净值为 {vals('streak_policy','streak_proxy',feature='F2')} 个等价 token，未收费。8K 连胜时平均命中率仍略低于该档打平概率。32K 有一定信号，但对照差值区间跨零。

## 9–10　额外判断能否回本

{md(foot,'band policy zero_pct budget_us fee_us interval_l interval_h surplus net_pct','输入 策略 忽略开销% 打平预算µs 决策µs 下界µs 上界µs 余额µs 净增%')}

打平预算按同一组起点的总交付量除以分段固定两枚吞吐，再减动作本身所耗的总时间，最后除以起点数。负数表示免费也不能回本。每一对墙钟都从相同快照独立执行，真实决策包含特征、模型、读回和后续图执行节奏变化。第二枚后做判断要等第二步结果返回，无法把总差额全归给分类器算术。分项事件、CPU 等待和墙钟可能重叠，没有叠加收费。

在全轨迹上，另用同样的模型容量与训练折计价比较首枚就决定是否追加第三枚和等第二枚再判断。{duration('8K')}。{duration('32K')}。等价价值来自折外标签和训练折价格，反映额外信息的经济量级。它与单轮回放的打平预算来自不同样本，不能混算。[提前与延后](early_vs_late.csv) 和 [控制器差值](live_preset.csv) 分别保留两套证据。

两档应各自估计边际成本。32K 让第三枚更容易达到打平门槛，忽略开销时 EF1 的提升为 {pe('EF1','zero_pct')}%，计入后为 {pe('EF1','net_pct')}%。首枚停的轻量 DF0 净变化为 {two(lambda b:perf(b,'DF0'))}。当前证据支持分开计价，尚不支持根据本批数据上线两套不同控制器。

## 11–14　取舍与下一步

- **值得进入小规模闭环验证的方案。** 先用分段 Fixed-2 对原生 Fixed-2，核实同深度的路径优势能否在完整自然请求中保留。若继续自适应研究，优先考察 32K 的 {{2,3}}，只在实际第二次判断的整轮增量压到打平线之下后再做闭环。以 F2 为例，32K 的打平预算为 {fmt(pair('32K','EF2')['budget_us'])} µs/轮。
- **GDN 三组件。** 复用分段执行、按可见信息预测连续接受概率和按交付价值计价的思路。概率模型和阈值要在 Ling 上单独拟合。全深度一条直线改为两个局部成本，保留不追加的选项。不要直接搬用首枚锁定或强制补齐。先解决读回和中断执行带来的成本，再考虑增加特征。
- **是否继续。** 第三枚有可利用的信息，尤其在 32K。现阶段的关键限制是同路径净收益小和每题差异大。首停在大量 L=1 样本中仍然漏判。暂缓扩大实验，不开启外部基线、留出集或新神经预测器训练。
- **最终推荐。** 采用分段 Fixed-2。组合策略按预先约定仅当同一输入档 DF2 和 EF2 都为正、且各自至少 3/4 折为正时执行。{passing()}。{('没有输入档达标，未执行组合策略。表中 O123 只表示事后上限。' if not gate['eligible'] else '实际组合范围见组合判据和表 7。')}

这些判断限于本卡、这 32 题及固定三枚轨迹。先前每轮接受情况由固定三枚产生，真实控制器会改变后续的历史、起点和观测缺失模式。每题至多八个计时起点，不能把上万轮分类观测当成上万个独立题，也不能据此宣称已取得线上加速。
"""
    (d/'REPORT.md').write_text(text)
if __name__=='__main__':report(Path(sys.argv[1]))
