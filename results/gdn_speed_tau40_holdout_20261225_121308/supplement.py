"""Render the paper-facing tables and mechanism appendix from the verified public package."""
from pathlib import Path
from collections import Counter
import csv

# Digest of the original export. This checkout contains its byte-verified contents.
ARCHIVE_SHA256 = 'b5ad50b50dcb31c4ee6b1b51ca5d6d4834cb830576550442304deca4320c7f21'
root=Path('SPEED_TAU40_Results')
def table(name):
 with (root/(name+'.csv')).open(encoding='utf-8',newline='') as file:
  return list(csv.DictReader(file))
def fmt(v):return f'{float(v):.3f}'
def pct(v):return f'{float(v):+.3f}%'
rows=table('requests');effects=table('effects');cards=table('cards');mech=table('mechanism')
assert len(rows)==1024 and len(effects)==98 and len(cards)==128 and len(mech)==28
lines=['# Qwen3.5 独立留出实测 · TAU40 与七个对照','',
'在两种模型的 8K、32K 高熵 open_books 输入上，TAU40 的解码和端到端吞吐均排第一。相对开发集选定的固定深度，解码提升 14.492% 至 17.442%，四个 98.75% 同时区间均在零以上。最接近的是 Utility-V3，TAU40 的解码优势缩小到 1.424% 至 3.831%。','',
'## 范围与核验','',
'两张普通 RTX 4090 独立运行，TP1、batch 1。SGLang 0.5.19，贪心、非思考、seed 1，最多生成 4,096 枚。FP32 GDN、32 槽 ReplaySSM、完整 BF16 KV、CUDA Graph，NEXTN 单链 top-1，目标验证与草稿延伸均用 32 路分组 Split-KV。保留原 F1b、一步前瞻停止和 τ = 0.40。','',
'从 808 条归档元数据核对身份，补充排查项目历史训练和评测曝光。按长度档和档内长度四分位用固定种子抽样，入选的每档 32 题分别在两卡各 16 题，两模型共用题面和设备分配。独立性限于能够核验的项目曝光范围，无法排除与基础模型预训练内容重合。','',
'正式 1,024 条，每卡 512 条，128 条新 AR、896 条投机。192 条资格请求及预热另计。128 个八方法组齐全，所有投机输出与同卡 AR 在输入、输出 token、长度和停止原因上匹配。共核对 2,445,904 个交付 token、907,758 个流式包和 601,124 个有交付的验证轮。正式工作进程均一次正常退出。启动至 DONE 用时 3 小时 37 分 56 秒，至独立解包复算完成共 3 小时 39 分 38 秒。','',
'## 吞吐与主要比较','','单位为 tok/s，括号内为同卡配对后相对本轮 AR 的倍率。解码从首包后开始，端到端包含预填充。绝对吞吐用两卡交付总量除以两卡用时之和。','',
'## Qwen3.5-9B'+(root/'REPORT.md').read_text().split('## Qwen3.5-9B',1)[1].rstrip(),
'','## TAU40 相对各基线的净收益','',
'行内均为同卡同题吞吐比。先在卡内求总交付量除以总用时，再将两卡比值等权取几何平均。下表括号内为逐项 95% 区间，Fixed 解码的主要判断采用上方 98.75% 校正区间。','',
'|模型|长度|对照|解码增益 [95%]|端到端增益 [95%]|','|---|---|---|---:|---:|']
def interval(x):
 return f"{pct(x['gain_pct'])} [{pct(x['low95'])}, {pct(x['high95'])}]"
for m in ['9B','4B']:
 for d in ['8K','32K']:
  t=[x for x in effects if (x['model'],x['dataset'])==(m,d)]
  for a in dict.fromkeys(x['reference']for x in t):
   vals=[interval(next(x for x in t if x['reference']==a and x['metric']==metric)) for metric in ('decode','e2e')]
   lines.append(f'|{m}|{d}|{a}|{vals[0]}|{vals[1]}|')
lines+=['','## 每轮为何更快','',
'9B 的 8K 档，TAU40 的平均提案从固定 5 枚降到 3.648 枚，每轮耗时和每交付一枚所需时间都降低。9B 的 32K 档则相反，TAU40 比固定 4 枚多提议，每次验证的摊销时间略有上升，但平均交付从 3.323 增至 4.003 枚。4B 两档都减少了平均草稿深度并提升轮均交付。这些分解描述同题时钟和交付量的变化，无法单独识别预测器和停止规则的因果贡献。','',
'有交付轮统计平均提案和首拒前接受量。交付与轮耗时的分母为所有目标验证次数，含没有交付的验证。毫秒按总解码秒数摊销，包含控制器、验证和提交。','',
'|模型|档位|方法|有交付轮|验证次数|平均提案|平均接受|交付/验证|ms/验证|','|---|---|---|---:|---:|---:|---:|---:|---:|']
for x in mech:
 lines.append('|'+'|'.join([x[k] for k in ('model','dataset','arm','rounds','verify')]+[fmt(x[k])for k in ('mean_k','accepted_per_round','decode_tokens_per_verify','ms_per_verify')])+'|')
lines+=['','## 分卡与终止情况','',
'两卡分题，单卡数值受所分题目影响。这里的到顶和 EOS 数量按每模型每题计一次。','',
'|模型|长度|卡|AR tok/s|Fixed tok/s|Utility-V3 tok/s|TAU40 tok/s|对 Fixed|对 Utility-V3|EOS|到顶|','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for m in ['9B','4B']:
 for d in ['8K','32K']:
  for g in '01':
   def keep(z):return (z['model'],z['dataset'],z['gpu'])==(m,d,g)
   q={x['arm']:float(x['tps']) for x in cards if keep(x) and x['metric']=='decode'}
   c=Counter(x['stop']for x in rows if keep(x) and x['arm']=='AR')
   lines.append('|'+'|'.join([m,d,g]+[fmt(q[a]) for a in ('AR','Fixed','Utility-V3','TAU40')]+[pct(100*(q['TAU40']/q[a]-1))for a in ('Fixed','Utility-V3')]+[str(c['stop']),str(c['length'])])+'|')
lines+=['','## 复算','',
'在本报告所在目录，用 Python 3.10+ 与 NumPy 执行以下命令。','',
'~~~bash','(cd SPEED_TAU40_Results && sha256sum --quiet -c CHECKSUMS.sha256 && python3 -B recompute.py)','python3 -B independent.py SPEED_TAU40_Results','python3 -B supplement.py','~~~','',
'原脱敏包的 SHA-256 为 '+ARCHIVE_SHA256+'。原始 token 匹配由授权服务器核验，公开计时包用于复算统计与逐轮计数。','']
Path('REPORT.zh.md').write_text('\n'.join(lines),encoding='utf-8')
