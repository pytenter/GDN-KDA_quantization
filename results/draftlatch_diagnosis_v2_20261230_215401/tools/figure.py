"""Paired clock lanes at a depth shared by all four arms; no timing-based example selection."""
from pathlib import Path as P
import sys,gzip,csv,html
src,out=map(P,sys.argv[1:3])
raw=list(csv.DictReader(gzip.open(src/'sd_events_us.csv.gz','rt')))
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="960" viewBox="0 0 1320 960" role="img" aria-label="同一草稿深度下四种末枚处理方式对验证发射时点的影响">']
def txt(x,y,v,s=16,c='#19334b',a='start',w=400):
 svg.append(f'<text x="{x}" y="{y}" text-anchor="{a}" font-family="Arial, PingFang SC, Noto Sans CJK SC, sans-serif" font-size="{s}" fill="{c}" font-weight="{w}">{html.escape(str(v))}</text>')
def box(x,y,w,h,c,r=3):
 svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{c}" rx="{r}"/>')
def line(x,y,y2,c,dash=""):
 svg.append(f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y2}" stroke="{c}" stroke-width="1.4" stroke-dasharray="{dash or "none"}"/>')
box(0,0,1320,960,'#f5f8fb',0)
txt(44,50,'末枚完成前，CPU 能把验证准备做到哪一步？',31,w=700)
txt(45,85,'同题、同候选链，取每个模型首道资格题中首个 k = 3 的交付轮。横轴以末枚完成为零点，单位为毫秒。',18,'#485d72')
for x,c,tag in [(47,'#467ab8','GPU 末枚草稿'),(280,'#ebaa53','CPU 末次等待'),(516,'#18897c','CPU 准备验证'),(744,'#854cad','GPU 目标验证'),(978,'#90a7be','种子与前面各枚未画出')]:
 box(x,111,17,15,c)
 txt(x+26,125,tag,16)
def axis(us):return 250+(us+3000)*.202
for y,m in [(153,'9B'),(522,'4B')]:
 z=[r for r in raw if r['model']==m and r['id']=='5'and r['k']=='3' and r['arm'] in 'ABCD']
 idx=min(int(r['index'])for r in z);g={r['arm']:r for r in z if int(r['index'])==idx}
 assert len(g)==4 and len(set(a['N']for a in g.values()))==1
 box(26,y,1268,352,'white',12)
 txt(48,y+39,m,25,w=700)
 txt(108,y+38,f"输入 05 · 第 {idx+1} 轮 · 交付 {g['A']['N']} 枚",18,'#39556e')
 txt(1248,y+38,'末枚结束 → 验证开始',16,'#354c5f','end',600)
 for t in [-3,-2,-1,0,1]:
  x=axis(t*1000);line(x,y+69,y+334,'#264661' if not t else '#dde6ec','4,4' if t else '')
  txt(x,y+61,'0' if not t else f'{t:+d}',15,'#314963','middle')
 for j,(a,name) in enumerate(zip('ABCD',['原路径','只发图','只等待','计算并读回'])):
  r=g[a];p=y+83+65*j
  f=lambda k:float(r[k]);t=f('last_gpu_done')
  txt(50,p+26,a,19,w=700);txt(78,p+25,name,16)
  txt(233,p+12,'CPU',13,'#5c7180','end');txt(233,p+35,'GPU',13,'#5c7180','end')
  def bar(top,l,h,c):
   l=max(-3000,l);h=min(1000,h)
   if h>l:box(axis(l),top,axis(h)-axis(l),15,c)
  if a in 'CD':bar(p,f('wait_entry')-t,f('wait_return')-t,'#ebaa53')
  bar(p,f('prep_start_rel'),f('host_submit')-t,'#18897c')
  bar(p+22,-f('last_device'),0,'#467ab8')
  bar(p+22,f('last_gap'),1000,'#854cad')
  txt(1248,p+26,f"{f('last_gap')/1000:.3f} ms",19,'#39264e','end',600)
txt(44,910,'绿色覆盖从控制返回到验证图调用前的 CPU 区间。紫色只显示目标图开头。未绘制等待前的控制判断和单独的熵图。',16,'#42586b')
txt(44,938,'这是 rep 0 的实测片段，不能当作三遍无探针计时均值。两条时间线分别对齐，主机时间和 GPU 时间存在重叠。',16,'#42586b')
svg.append('</svg>');out.write_text('\n'.join(svg)+'\n')
