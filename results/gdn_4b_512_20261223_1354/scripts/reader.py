"""Render our report, no external assets and no network requests."""
import html,re,base64
from pathlib import Path
root=Path(__file__).resolve().parents[1]
body=[];links=[];active=False
def inline(s):
 s=html.escape(s)
 s=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',s)
 s=re.sub(r'\[([^\]]+)\]\(([^)]*)\)',r'<a href="\2">\1</a>',s)
 return s
for s in (root/'REPORT.md').read_text().splitlines()+['']:
 if s.startswith('|'):
  if s.startswith('| ---'):continue
  fields=[inline(x.strip()) for x in s.strip('|').split('|')]
  row=''.join('<td>'+i+'</td>' for i in fields)
  if not active:
   body.append('<div class="grid"><table><thead><tr>'+row.replace('td>','th>')+'</tr></thead><tbody>');active=True
  else:
   cl='focus' if any(t=='C5-11 (M1)'for t in fields)else 'caution'if '†'in s else ''
   body.append('<tr class="'+cl+'">'+row+'</tr>')
  continue
 if active:body.append('</tbody></table></div>');active=False
 if not s:continue
 if s.startswith('#'):
  h,t=s.split(' ',1);l=len(h)
  if l==1:body.append('<h1>'+inline(t)+'</h1>')
  else:
   i='s'+str(len(links));links.append(f'<a href="#{i}">{inline(t)}</a>');body.append(f'<h{l} id="{i}">{inline(t)}</h{l}>')
 elif s.startswith('!['):
  raw=(root/re.search(r'\((.+)\)',s)[1]).read_bytes()
  body.append('<img alt="固定深度曲线" src="data:image/png;base64,'+base64.b64encode(raw).decode()+'">')
 else:body.append('<p class="'+('note'if s.startswith('**解读限制')else '')+'">'+inline(s.removeprefix('- '))+'</p>')
page="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3.5-4B 自适应 MTP 论文主表补测</title><style>
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding:16px}body{margin:0;background:#f5f7fa;color:#172a40;font:16px/1.8 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft Yahei",sans-serif}
main{max-width:1440px;margin:auto;padding:36px 4vw 84px;background:white}h1{font-size:clamp(25px,3vw,38px);line-height:1.3}h2{margin:40px 0 16px;padding-top:18px;border-top:1px solid #d9e4eb;font-size:23px}
h3{font-size:19px;margin:30px 0 8px}small,strong{color:#00685e}a{color:#11659a;text-underline-offset:3px}
nav{display:flex;flex-wrap:wrap;gap:5px 20px;font-size:14px}p{max-width:1080px;margin:.85em 0}.note{padding:12px 20px;background:#fff7e7;border-left:4px solid #d8ac59}
img{max-width:100%;width:1010px;height:auto}table{border-collapse:separate;border-spacing:0;font-size:13px;font-variant-numeric:tabular-nums;min-width:100%;white-space:nowrap}
.grid{overflow:auto;max-height:78vh;border-bottom:1px solid #274662;margin:16px 0 26px}tr:nth-child(even){background:#f4f7f9}
td,th{text-align:right;padding:6px 11px}th{background:#1e3954;color:white;position:sticky;top:0}td:first-child,th:first-child{text-align:left}tr.focus{color:#006356;background:#e1f4ec;font-weight:600}tr.caution{background:#fff6e6}tbody tr:hover{background:#e1eef8}
@media print{main{padding:0}nav{display:none}.grid{overflow:visible;max-height:none}table{font-size:7pt;white-space:normal}td,th{padding:2pt}th{position:static}tr{break-inside:avoid}h2,h3{break-after:avoid}}
</style><main><small>GDN · 4B &nbsp; / &nbsp; b660e47 &nbsp; / &nbsp; 双 RTX 4090 &nbsp; / &nbsp; 32 题，736 条正式记录</small>"""
page+=body[0]+'<nav>'+''.join(links)+'</nav>'+'\n'.join(body[1:])+'</main></html>'
for path in re.findall('href="([^"]+)"',page):
 if not path.startswith('#'):assert (root/path).exists(),path
assert page.count('<table>')==page.count('</table>')>=6
(root/'REPORT.html').write_text(page,encoding='utf-8')
