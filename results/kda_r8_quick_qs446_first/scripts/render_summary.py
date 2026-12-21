"""Render the local, aggregate-only research note without network access."""
from pathlib import Path
import csv, re, html, sys, json
root=Path(sys.argv[1])
esc=html.escape
def readrows(path):
 with (root/path).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
screen={r['method']:r for r in readrows('screen/methods.csv')}
conf={r['method']:r for r in readrows('confirm/methods.csv')}
winners=json.loads((root/'screen/selection.json').read_text())['shortlist']
def val(s):
 x=str(s)
 return re.sub(r'\*\*([^*]+)\*\*',r'<strong>\1</strong>',esc(x))
def shade(x):
 if x.endswith('%') and x.startswith(('+','−','-')):return 'pos' if x.startswith('+') else 'neg'
 return ''
def tab(code):
 parts=[[v.strip() for v in line.strip('|').split('|')] for line in code.splitlines()]
 h=parts[0];rows=parts[2:]
 assert all(len(r)==len(h) for r in rows)
 big=len(rows)>=40
 bar=('<div class="search"><input aria-label="按方法筛选" type="search" placeholder="搜索方法，例如 Strict2"><span>点击列名排序</span></div>' if big else '')
 buf=[bar,'<div class="scroll"><table><thead><tr>']
 for c in h:
  buf.append(f'<th><button type="button">{esc(c)}</button></th>' if big else f'<th>{esc(c)}</th>')
 buf.append('</tr></thead><tbody>')
 for r in rows:
  buf.append('<tr class="'+('sel' if r[0] in winners else 'fix' if r[0]=='Native3' else '')+'">')
  for c in r:buf.append('<td class="'+shade(c)+'">'+val(c)+'</td>')
  buf.append('</tr>')
 buf.append('</tbody></table></div>')
 return ''.join(buf)
def comparison():
 arr=[]
 for m in winners:
  for label,c in [('初筛',screen),('换题复核',conf)]:
   arr.append([m,label,*[float(c[m][k]) for k in ['8K_decode_pct','32K_decode_pct','decode_pct','e2e_pct']]])
 mx=max(1.,max(abs(r[i]) for r in arr for i in range(2,6)))
 chart=['<div class="plotbox"><div class="plot"><b>入围方案</b><b>阶段</b>']
 for label in ['8K 解码','32K 解码','综合解码','综合端到端']:chart.append('<b>'+esc(label)+'</b>')
 for m,l,*a in arr:
  chart+=[f'<span>{esc(m)}</span>',f'<span>{l}</span>']
  for n in a:
   w=abs(n)/mx*48; left=50 if n>=0 else 50-w
   col='pos' if n>=0 else 'neg'
   chart.append(f'<div class="col {col}"><em style="left:{left:.3f}%;width:{w:.3f}%"></em><strong>{n:+.3f}%</strong></div>')
 chart+=['</div></div><p class="note">相对同卡同题的原生固定 3 枚。各列同尺度，柱条从 0 向两侧展开，正值更快。</p>']
 return ''.join(chart)
style="""
:root{--ink:#152b3e;--muted:#4d6473;--green:#006958;--rust:#a6461e;--edge:#d8e1e4}
*{box-sizing:border-box} body{margin:0;color:var(--ink);background:#f3f5f6;font:16px/1.75 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;max-width:1380px;padding:20px clamp(12px,3vw,44px) 65px}
header{border-top:6px solid #208379;padding:24px 0 12px}
h1{margin:6px 0;font-size:clamp(22px,3.1vw,34px);line-height:1.4} .cap{color:#13685e;font-weight:650;font-size:13px;letter-spacing:.1em}
nav{display:flex;gap:6px 20px;flex-wrap:wrap;margin:9px 0 18px}
a{font-size:14px;color:#096259;text-underline-offset:4px}
section{padding:22px clamp(12px,2vw,30px);border:1px solid var(--edge);border-radius:14px;background:white;margin-bottom:17px}
h2{margin:0 0 13px;font-size:22px;line-height:1.5}h3{font-size:17px;margin:23px 0 10px} p{max-width:84ch;margin:10px 0;color:#293e50} .note{font-size:13px;color:var(--muted)}
.scroll,.plotbox{overflow:auto;border:1px solid var(--edge);border-radius:9px;margin:8px 0 14px}
.scroll{max-height:73vh}
table{border-collapse:separate;border-spacing:0;white-space:nowrap;font-size:13px;width:100%;text-align:right}
th,td{padding:7px 10px;border-bottom:1px solid #e3e9ea}
th{font-weight:600;color:#234052;background:#ebf1f3;position:sticky;top:0;z-index:2}
td:first-child,th:first-child{position:sticky;left:0;font-weight:600;text-align:left}
td:first-child{background:white;z-index:1}th:first-child{z-index:3}
tr.sel td{background:#edf6f2}tr.fix td{background:#eef2ff}tr:hover td{background:#fff7e4}
.pos{color:var(--green)}.neg{color:var(--rust)}
button{color:inherit;font:inherit;border:none;background:none;cursor:pointer;padding:2px}
input{border:1px solid #adc2c7;padding:9px 12px;min-width:218px;border-radius:6px;font:14px inherit}
.search{display:flex;align-items:center;gap:18px;font-size:13px;color:var(--muted);margin-top:12px}
.plot{display:grid;grid-template-columns:102px 85px repeat(4,minmax(136px,1fr));min-width:775px;padding:12px;align-items:center;font-size:14px;row-gap:6px;text-align:center}
.plot b{font-size:13px;color:#496475}.plot span{text-align:left;padding:0 5px}
.col{position:relative;isolation:isolate;line-height:2.25}.col:before{content:'';position:absolute;top:0;bottom:0;left:50%;border-left:1px solid var(--edge);z-index:-2}
.col em{position:absolute;top:0;bottom:0;background:currentColor;opacity:.17;z-index:-1;border-radius:3px}
@media print{body{background:white}main{padding:0}nav,.search{display:none}.scroll,.plotbox{max-height:none;overflow:visible}section{padding:8px 0;border:0}table{font-size:8pt}th,td{position:static!important;padding:2px}tr{break-inside:avoid}@page{size:A4 landscape;margin:10mm}}
"""
script="""
for(const div of document.querySelectorAll('.search')){
 const table=div.nextElementSibling.querySelector('table');
 const body=table.tBodies[0];
 div.querySelector('input').addEventListener('input',e=>{
  for(const row of body.rows) row.hidden=!row.cells[0].textContent.toLowerCase().includes(e.target.value.trim().toLowerCase());
 });
 let last=-1,order=1;
 [...table.querySelectorAll('button')].forEach((button,i)=>button.addEventListener('click',()=>{
  order=i===last?-order:-1;last=i;
  const cell=r=>r.cells[i].textContent;
  [...body.rows].sort((u,v)=>{
   const x=cell(u),y=cell(v);
   return order*((isNaN(parseFloat(x))||isNaN(parseFloat(y)))?x.localeCompare(y,'zh-CN',{numeric:true}):parseFloat(x)-parseFloat(y));
  }).forEach(row=>body.appendChild(row));
 }));
}
"""
doc=(root/'REPORT.md').read_text().strip().split('\n\n');body=[];links=[]
for piece in doc:
 piece=piece.strip()
 if piece.startswith('# '):title=esc(piece[2:])
 elif piece.startswith('## '):
  anchor='a'+str(len(links));h=esc(piece[3:])
  if links:body.append('</section>')
  body.append(f'<section id="{anchor}"><h2>{h}</h2>')
  if not links:body.append(comparison())
  links.append(f'<a href="#{anchor}">{h}</a>')
 elif piece.startswith('### '):body.append('<h3>'+val(piece[4:])+'</h3>')
 elif piece.startswith('|'):body.append(tab(piece))
 elif piece:body.append('<p>'+val(piece)+'</p>')
body.append('</section>')
html0=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{style}</style></head><body><main><header><div class="cap">KDA / R8　·　RTX 4090 × 2　·　开发集</div><h1>{title}</h1></header><nav>{''.join(links)}</nav>{''.join(body)}</main><script>{script}</script></body></html>"""
(root/'REPORT.html').write_text(html0)
print('HTML',len(links),'sections',html0.count('<table>'),'tables')
