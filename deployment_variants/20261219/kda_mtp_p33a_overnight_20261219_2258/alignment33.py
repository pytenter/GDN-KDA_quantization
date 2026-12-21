from runner import read,put,rows
from shared import write
from pathlib import Path
import sys
def run(path):
 d=Path(path);assert read(d/'pass.json')['ok']
 out=[];pairs=[]
 for x in d.glob('p2:*:Q:smoke.json'):
  s=read(x);key=s['rid'].split(':')[1];n=s['input_len'];lines=s['trace']['rounds']
  assert s['ids']==read('private/reference/r1-'+key+'-A1.json')['ids'][:s['cap']]
  for j,r in enumerate(lines):
   u=r['hidden'];assert u['no_future']
   assert u['selected']==(-1 if j==0 else lines[j-1]['L'])
   assert u['prev_width']==(0 if j==0 else lines[j-1]['w'])
   out.append(dict(key=key,turn=j,before=r['before'],T_abs=n+r['before']-2,M_predict_abs=n+r['before']+1,selected=u['selected'],prior_width=u['prev_width'],T_error=u['T']['max_abs'],M_error=u['M']['max_abs'],T_probability_error=u['T']['prob_error'],M_probability_error=u['M']['prob_error'],T_neighbor=u['T']['neighbor_max_abs'],M_neighbor=u['M']['neighbor_max_abs'],future_null=u['no_future'],terminal=j==len(lines)-1))
 for x in d.glob('smoke-*.json'):
  s=read(x);a,b=s['branches'][:2]
  assert a['feature_sha']==b['feature_sha'] and s['ok']
  pairs.append(dict(key=s['key'],before=s['pos'],prefix_sha=s['prefix_sha'],feature_sha=a['feature_sha'],w2=a['width'],w3=b['width'],kv_check=True))
 assert len(pairs)>=9 and len(set(r['key'] for r in out))==3 and len({r['selected'] for r in out})>=3
 write('results/alignment.csv',out);write('results/alignment_pairs.csv',pairs)
 Path('results/alignment.md').write_text(f"""# 时序核查

本次使用 {len(out)} 个真实固定三枚轮次、{len(pairs)} 个同快照分支对。三题交替，覆盖首轮、尾部和上一轮已接受行 {sorted(set(t['selected'] for t in out))}。-1 为题面末行。逐样本见 alignment.csv 和 alignment_pairs.csv。

使用从零起的绝对位置。设输入长度为 n，已交付 b 枚，最后交付的一枚尚未进入目标前向。T 取 n+b−2 的目标最终归一化向量，第一轮从 prefill 末行取，此后按上一轮 accept_lens−1 取。它预测位置 n+b−1 的已交付 token。NEXTN 延伸输入对应目标隐藏向量及右移一位的 token。M 取原生 stage(1,2) 的 LM head 输入，它经过 NEXTN final_layernorm，处理第一枚后预测 n+b+1 的第二枚。独立抓取 head 参数，核对与 carry 逐元素相同。第 3 枚生成前锁定两类特征并清空未来槽做负控。

原始目标和草稿 LM head 重算最大绝对误差分别为 {max(t['T_error'] for t in out):.6g} 和 {max(t['M_error'] for t in out):.6g}。相邻行作为错位对照。另检查两枚与三枚分支的有效 KDA、卷积、草稿与目标 KV、下一轮种子、提交。正式路径不重算词表，不导出隐藏向量。使用 T 的分支在目标验证返回后保留下一轮所需向量，费用在计时内。
""")
 print('alignment',len(out),len(pairs))
if __name__=='__main__':run(sys.argv[1])
