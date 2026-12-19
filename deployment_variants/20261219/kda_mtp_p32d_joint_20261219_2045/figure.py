"""A small fixed-axis interval plot from the two published pair tables."""
from pathlib import Path
import sys
from src.shared import rows
def build(d):
 v=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 482" role="img" aria-labelledby="title desc">','<title id="title">Joint 对三组策略的相对吞吐变化</title>','<desc id="desc">回放中的优势在自然生成时大幅收窄。所有校正区间均覆盖零。</desc>','<rect width="1000" height="482" rx="16" fill="#f8fafc"/>','<g font-family="PingFang SC,Microsoft YaHei,Noto Sans CJK SC,Arial,sans-serif">']
 def txt(x,y,s,size=16,color='#1a293e',bold=400,anchor="start"):
  v.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{bold}" text-anchor="{anchor}">{s}</text>')
 def line(x,y,rx,ry,c,w=1):
  v.append(f'<line x1="{x:.2f}" y1="{y}" x2="{rx:.2f}" y2="{ry}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>')
 def xx(x):return 462+90*float(x)
 txt(28,37,'组合策略相对三个对照的解码吞吐变化',23,bold=700)
 txt(28,65,'同一张 RTX 4090 · Ling-3.0-tiny · 32K · 16 题 · 题级配对重采样 10,000 次',15,'#425a73')
 txt(28,102,'Joint 对照组',16,bold=600)
 txt(955,102,'相对增益',16,bold=600,anchor='end')
 for n in range(-2,5):
  line(xx(n),120,xx(n),405,'#43596f' if n==0 else '#dce3eb',2 if n==0 else 1)
  txt(xx(n),104,str(n)+'%',14,'#43596f',anchor='middle')
 for pos,(label,src,color) in enumerate([('同前缀回放','replay_pairs.csv','#315aab'),('自然生成','T5_32K.csv','#007d70')]):
  y=137+pos*145
  txt(28,y,label,17,color,700)
  for i,r in enumerate(rows(d/src)[:3]):
   assert r['method']=='Joint'
   cy=y+28+i*37
   txt(54,cy+5,r['control'],16)
   line(xx(r['corrected_low']),cy,xx(r['corrected_high']),cy,color,1.8)
   line(xx(r['low']),cy,xx(r['high']),cy,color,6)
   v.append(f'<circle cx="{xx(r["gain"]):.2f}" cy="{cy}" r="7" fill="{color}" stroke="white" stroke-width="2"/>')
   txt(955,cy+5,f"{float(r['gain']):+.3f}%",16,color,600,'end')
 line(28,418,970,418,'#d8e0eb')
 txt(28,445,'点为总吞吐增益，粗线为 95% 区间，细线延伸到 Bonferroni 校正区间（98.333%）。',15)
 txt(28,468,'零线左侧表示 Joint 较慢。两种口径的校正区间均覆盖零。',14,'#425a73')
 (d/'intervals.svg').write_text('\n'.join(v+['</g></svg>'])+'\n')
if __name__=='__main__':build(Path(sys.argv[1]))
