from analyze import get,V,S,P,W
from xml.sax.saxutils import escape
import csv
A=next(r for r in csv.DictReader(open('9B_paired.csv')) if r['same_chain']=='1' and r['kV']==r['kS']=='2' and r['nV']==r['nS'])
z={r['method']:r for r in get('9B') if r['task']==A['task'] and r['start']==int(A['start'])}
assert len(z)==4 and {r['k'] for r in z.values()}=={2}
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1150 630" width="1150" height="630"><rect width="100%" height="100%" fill="#fcfdff"/><g font-family="Arial, PingFang SC, Microsoft YaHei, sans-serif">']
def txt(x,y,label,size=15,fill='#17354c',w=400,align='start'):
 out.append(f'<text x="{x}" y="{y}" font-weight="{w}" text-anchor="{align}" font-size="{size}" fill="{fill}">{escape(label)}</text>')
def rect(x,y,W,h,c):
 out.append(f'<rect x="{x}" y="{y}" width="{W}" height="{h}" rx="2" fill="{c}"/>')
txt(32,42,'最后一枚草稿算完后，目标验证何时开始？',25,w=700)
txt(32,74,'9B  ·  MT-Bench 首轮  ·  已输出 '+A['start']+' 枚  ·  四条路径的两枚候选相同，首枚均被拒绝，各交付一枚',16)
blue='#1863a0';red='#c34e36';teal='#14775f';gray='#dae2ea';gold='#f5cf83'
for i,(k,c) in enumerate([('CPU 等判断',gold),('CPU 准备验证',teal),('GPU 草稿',blue),('验证前间隔',red),('目标图（仅开头）','#7789a3')]):
 x=33+180*i;rect(x,100,18,13,c);txt(x+25,112,k,14)
def X(t):return 222+(t+2800)*.19
txt(1091,152,'间隔',14,w=700,align='end')
for t in [-2500,-2000,-1500,-1000,-500,0,500,1000]:
 x=X(t);txt(x,152,('0' if not t else f'{t/1e3:+.1f}'),14,w=600,align='middle')
 rect(x,164,1,368,'#8094a4' if t==0 else '#e4eaf0')
for i,(a,n) in enumerate([(V,'SVIP'),(S,'single104'),(P,'异步读回'),(W,'末枚加判断')]):
 r=z[a];t={v[0]:v[1:]for v in r['times']};e=t['draft_segment-'][2]
 y=182+92*i
 def band(l,h,top,color):
  l=max(l-e,-2800);h=min(h-e,1200)
  if h>l:rect(X(l),top,X(h)-X(l),19,color)
 txt(34,y+25,n,18,w=650)
 txt(167,y+14,'CPU',13);txt(167,y+41,'GPU',13)
 for lo,hi in r['reads']:band(lo,hi,y,gold)
 band(t['draft_total-'][0],t['target_verify_graph+'][0],y,teal)
 band(t['draft_segment+'][2],e,y+27,blue)
 h=t['target_verify_graph+'][2]
 band(e,h,y+27,red);band(h,h+2000,y+27,'#7789a3')
 txt(1092,y+42,f'{(h-e)/1000:.3f} ms',17,red,700,'end')
txt(32,564,'横轴单位为 ms，零点为各路径最后一枚草稿计算结束。红色区间包含验证前的准备及依赖，不能全算作 GPU 空闲。',15)
txt(32,595,'图示为按位置排序的首个相同候选、相同深度 k=2 的匹配样例。CPU 与 CUDA Event 对时，吞吐另行无探针测量。',15)
open('timeline.svg','w').write(''.join(out)+'</g></svg>')
