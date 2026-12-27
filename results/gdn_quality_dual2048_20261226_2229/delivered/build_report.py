from pathlib import Path
import math,csv,hashlib,zipfile,collections,json
folder=Path('delivered')
def read(n):
 with open(folder/n,newline='') as f:return list(csv.DictReader(f))
s=read('summary.csv'); p=read('paired.csv'); raw=read('scores.csv')
summary=json.loads((folder/'independent.json').read_text())
modes=['A0','A1','Fixed','TAU40']
diff=[]
md=['# Qwen3.5 双卡任务质量复测','',
'**Fixed 和 TAU40 在本次全部 5,932 条投机生成中均与同卡 A1 完全一致。** 两种投机方法都保留了本次 aligned2 普通解码的成绩。原版 A0 与 A1 有输出差异，在两个模型的 GSM8K 上 A1 略高，在 HumanEval 上略低。四个配对区间均包含零。本轮未设非劣界值，不能据此推断总体等价。','',
'## 测量范围','',
'每模型各用完整 GSM8K test 1,319 题与 HumanEval 164 题。题单含此前已曝光题。每题每方法自然生成一次，非思考、严格贪心、seed 1、最多 2,048 个新 token。GSM8K 按显式答案或最后一个数值精确比较，HumanEval chat pass@1 按完整函数通过原始测试计分。所有触顶、未解析、测试失败和代码运行异常均保留。','',
'两张普通 RTX 4090 各自 TP1、batch 1。项目版 SGLang 0.5.19、BF16 权重与完整 KV、FP32 GDN、32 槽 ReplaySSM、CUDA Graph。上下文容量 8,192，KV 池 8,224。两模型最长正式输入都是 436 token，保留 32 个预留位置后仍满足输出预算。A0 使用原单位置 AR，A1 使用 aligned2。Fixed 和 TAU40 以 A1 为目标，使用原生 NEXTN 单链 top-1，目标验证和草稿延伸都使用 32 路 Split-KV。GSM8K 固定深度为 5，HumanEval 的 9B 和 4B 分别为 8 和 7。TAU40 保留 F1b、τ=0.40、提前锁定和一步延伸。','']
for m in ('9B','4B'):
 md += ['## Qwen3.5-'+m,'','|任务|方法|正确 / 总数|得分 %|与 A1 完整一致 %|自然 EOS %|触顶数|触顶 %|平均输出 token|解码 tok/s|','|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for x in s:
  if x['model']==m:
   md.append('|{task}|{arm}|{correct}/{n}|{score_pct}|{equal_pct}|{eos_pct}|{clipped}|{cap_pct}|{mean_tokens}|{decode_tok_s}|'.format(**x))
 md+=['']
md+=['## 数值路径对照','','|模型|任务|仅 A0 正确|仅 A1 正确|A1 − A0 百分点|配对 95% 区间|完整输出不同|判分翻转涉及触顶|','|---|---|---:|---:|---:|---:|---:|---:|']
diag=[]
for row in p:
 m=row['model'];d='GSM' if row['task']=='GSM8K' else 'HE'
 groups={a:{x['key']:x for x in raw if x['model']==m and x['dataset']==d and x['arm']==a} for a in modes}
 nc=0;cap=0
 for key,x in groups['A0'].items():
  z=groups['A1'][key]
  if all(x[k]==z[k] for k in ('output_sha256','output_tokens','stop')):continue
  nc+=1
  if x['correct']!=z['correct'] and 'length' in {x['stop'],z['stop']}:cap+=1
  diff.append(dict(model=m,task=row['task'],key=key,score_changed=int(x['correct']!=z['correct']),**{a+'_'+k:v[k] for a,v in [('A0',x),('A1',z)] for k in ['correct','output_tokens','stop','parse']}))
 md.append('|{model}|{task}|{A0_only}|{A1_only}|{delta_pp}|[{low95_pp}, {high95_pp}]|'.format(**row)+f'{nc}|{cap}|')
 def speed(arm):
  v=list(groups[arm].values());return sum(int(x['decode_tokens']) for x in v)/math.fsum(float(x['decode_seconds']) for x in v)
 diag.append(f"|{m}|{row['task']}|{speed('Fixed'):.3f}|{speed('TAU40'):.3f}|{100*(speed('TAU40')/speed('Fixed')-1):+.3f}%|{speed('TAU40')/speed('A1'):.3f}×|")
with (folder/'A0_A1_differences.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(diff[0]));w.writeheader();w.writerows(diff)
md+=['','完整一致要求输入一致、生成 token 序列、长度和停止记录均一致。完整输出不同不一定影响作答。GSM8K 上 9B 的 562 份输出不同，只有 16 题判分翻转。4B 的 629 份输出不同，只有 30 题判分翻转。4B 每个方法各有 1 道未解析。','',
'HumanEval 的 9B 在第 109、129 题由对变错，后者 A1 触顶。4B 在第 32、160 题由对变错，在第 134 题由错变对。这些题号使用原始数据集 ID。触顶与判分变化同时出现不能证明因果关系。','',
'区间以题为单位在每个模型、任务内配对重采样 50,000 次，采用逐项百分位区间，未作多重校正。差值基于未舍入的原始计数。','',
'## 同模型同卡速度诊断','','|模型|任务|Fixed tok/s|TAU40 tok/s|TAU40 相对 Fixed|TAU40 / A1|','|---|---|---:|---:|---:|---:|',*diag,'',
'速度按首 token 后总输出除以总解码时间计算。每题仅计时一次，按执行块运行，未做方法顺序平衡或重复测速。速度仅用于本次同卡诊断。','',
'## 执行、隔离评分与验收','','|物理卡|模型|资格|正式|截至分支生成验收的用时|整卡峰值 MiB|','|---|---|---:|---:|---:|---:|']
for m,x in summary.items():
 t=x['elapsed_seconds'];md.append(f"|GPU {x['gpu']}|{m}|{x['qualification']}/8|{x['formal']}/5932|{int(t//3600)} h {int((t%3600)//60)} min {t%60:.3f} s|{max(x['peak_MiB'].values()):,.3f}|")
md+=['','北京时间 2026 年 12 月 26 日 22:32 启动，次日 03:02 完成 4B，05:47 完成 9B。共 16 条资格和 11,864 条正式生成。所有生成块均首次通过，无 GPU 重跑。原有 644 MiB 进程保留，整卡峰值含其他占用。复核时两卡利用率为 0%。','',
'服务器 Docker 受账号环境限制，服务器合并输出并完成 GSM8K 后评分子进程报错。个人协调电脑后台连接中断，恢复后使用独立 Podman 环境，先通过 164 个官方参考解，再对提交代码执行官方测试。容器使用固定的 Python 3.11 镜像、非 root、禁网、无宿主目录挂载、只读根目录、1 CPU、512 MiB 和 32 进程限制。同题相同完整测试程序共享确定性结果。全部程序正常得到判分，没有把基础设施异常当成答错。服务器和协调电脑的两份 GSM8K 表逐字节相同。','',
'两分支与根目录的 GENERATION_OK 已验收，协调电脑的 QUALITY_DONE 已验收。独立复核了原始 token、停止记录、输入摘要、卡号和配置。脱敏包重新解压并核对摘要，重新计算了 16 个汇总格、4 个配对比较并编译论文表。','',
'## 复算','','使用 Python 3.11 和 NumPy 2.3.5，在交付目录运行以下命令。第一份脚本复算官方脱敏包，第二份脚本与原始验收摘要交叉复核。','',
'    shasum -a 256 -c CHECKSUMS.sha256','    shasum -a 256 -c ARTIFACTS.sha256','    python3 -B recompute.py','    python3 -B recheck_summary.py','','补充的 review_raw.py 仅适用于授权服务器，以本轮私有 RUN 目录为唯一参数。公开归档不包含模型、题面、生成原文、token 序列、设备标识、私有路径或连接材料。']
(folder/'质量复核报告.md').write_text('\n'.join(md)+'\n')
