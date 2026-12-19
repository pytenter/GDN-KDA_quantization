"""Small, self-contained offline vector charts, no GUI or internet dependency."""
from tables import *
from html import escape
def page(prefix=False):
 out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 450" font-family="Arial,sans-serif" font-size="15" fill="#203447"><rect width="1100" height="450" fill="white"/>']
 def add(x,y,label,opts=''):out.append(f'<text x="{x}" y="{y}" {opts}>{escape(str(label))}</text>')
 add(35,35,'Ling-3.0-tiny   /   RTX 4090   /   TP1    ·    '+('B03 prefix replay   /   local tokens per second' if prefix else 'Natural EOS   /   decode tokens per second'),'font-size="21" font-weight="bold"')
 for j,l in enumerate(('8K','32K')):
  start=35+535*j; add(start,75,l,'font-size="20" font-weight="bold"')
  if not prefix:
   r={a['arm']:float(a['tok_s']) for a in load('T4_natural.csv') if a['rep']=='both' and a['length']==l}
   for i,key in enumerate(['A1','O02','O03','B01','B02','B03','B04','B05']):
    v=r[key];y=94+40*i;x=start+54;w=340*v/max(r.values());color='#384e65' if i==0 else '#aa643c' if i<3 else '#177e75'
    add(start,y+18,key);out.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="25" rx="3" fill="{color}"/>');add(round(x+w+8),y+18,f'{v:.2f}')
  else:
   r=[x for x in load('T5_cost.csv') if x['length']==l]
   if not r:continue
   lim=math.ceil(max(float(x['tok_s']) for x in r)/40)*40
   for y in range(5):
    y0=364-y*60;add(start,y0+4,round(lim*y/4));out.append(f'<path d="M{start+45} {y0}h425" stroke="#d6e3dc"/>')
   for i in range(15):add(start+41+30*i,388,i+1)
   for tag,color,label,dx in [('oct','#177e75','Octiles',90),('offset','#aa643c','Fixed offsets',255)]:
    points=[]
    for x in r:
     if x['anchors']==tag:
      u=start+45+30*(int(x['k'])-1);v=364-240*float(x['tok_s'])/lim;points.append(f'{u},{v:.3f}')
      out.append(f'<circle cx="{u}" cy="{v:.3f}" fill="{color}" r="4"/>')
    out.append(f'<polyline points="{" ".join(points)}" stroke="{color}" fill="none" stroke-width="2"/>');add(start+dx,77,label,f'fill="{color}"')
   add(start+195,424,'Draft depth k')
 (root/('prefix.svg' if prefix else 'natural.svg')).write_text(''.join(out)+'</svg>')
if __name__=='__main__':page();page(True)
