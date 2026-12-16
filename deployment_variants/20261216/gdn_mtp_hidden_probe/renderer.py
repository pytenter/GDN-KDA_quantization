from common import *
import html,re,base64
md=(O/'REPORT.md').read_text()
def inline(s):
 a=html.escape(s)
 a=re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',a)
 return re.sub(r'\[([^\]]+)\]\(([^)]+)\)',r'<a href="\2">\1</a>',a)
def render():
 b=[];nav=[];idx=0
 for block in md.split('\n\n'):
  if block.startswith('## '):
   idx+=1;name=inline(block[3:]);nav.append(f'<a href="#s{idx}">{name}</a>')
   b.append(f'<h2 id="s{idx}">{name}</h2>')
  elif block.startswith('### '):b.append('<h3>'+inline(block[4:])+'</h3>')
  elif block.startswith('# '):b.append('<div class="mark">GDN &nbsp; / &nbsp; MTP &nbsp; + &nbsp; HIDDEN STATE PROBE</div><h1>'+inline(block[2:])+'</h1>')
  elif block.startswith('|'):
   h=block.splitlines();start='<div class="scroll"><table>'
   for j,row in enumerate(h):
    if j==1:continue
    tag='th' if j==0 else 'td'
    s=''.join(f'<{tag}>'+inline(k.strip())+f'</{tag}>' for k in row.strip('|').split('|'))
    cn=' class="focus"' if re.search(r'<td>(?:B 完美机会门控|H1 加累计统计|H5 加两者|R7 双向量门控|R7)</td>',s) else ''
    start+='<tr'+cn+'>'+s+'</tr>'
   b.append(start+'</table></div>')
  elif block.startswith('!['):
   label,img=re.findall(r'!\[(.+)\]\((.+)\)',block)[0]
   encoded=base64.b64encode((O/img).read_bytes()).decode()
   b.append(f'<img alt="{label}" src="data:image/png;base64,{encoded}">')
  else:b.append('<p>'+inline(block)+'</p>')
 style="""
 *{box-sizing:border-box}body{color:#183045;background:#f1f5f8;margin:0;font:16px/1.8 -apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif}
 main{max-width:1140px;margin:auto;background:#fff;padding:54px 6% 96px}p{overflow-wrap:anywhere}p strong{color:#135f60}
 h1,h2,h3{line-height:1.38;letter-spacing:-.02em}h1{font-size:clamp(26px,4vw,41px);margin:.35em 0}h2{font-size:23px;border-top:2px solid #214562;padding-top:21px;margin-top:54px}h3{font-size:19px;margin-top:32px}
 .mark{color:#0b7875;letter-spacing:2px;font-size:13px;font-weight:700}a{color:#176899;text-decoration:none}a:hover{text-decoration:underline}nav{background:#f4f8fa;padding:12px 17px;margin-top:18px}
 nav div{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));font-size:14px}
 .scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:14px}th,td{padding:8px 10px;text-align:right;white-space:nowrap;border-bottom:1px solid #dee5eb}th:first-child,td:first-child{text-align:left}
 th{background:#183e57;color:#fff}tr:nth-child(odd){background:#f6f9fa}tr.focus{color:#0b5a55;background:#e0f4ef;font-weight:600}img{width:100%;height:auto;margin:42px auto 0;display:block;max-width:890px}img+p{font-size:14px;color:#46586a;margin-top:10px}
 @media print{main{padding:0}table{font-size:9px}td,th{padding:4px}tr,img{break-inside:avoid}h2,h3,img{break-after:avoid}nav{display:none}img{max-width:82%}}
 """
 b.insert(4,'<nav><details><summary>六张主表 · 分析 · 图表与复算</summary><div>'+''.join(nav)+'</div></details></nav>')
 (O/'REPORT.html').write_text('<!doctype html><html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>GDN MTP · 隐藏向量与草稿决策</title><style>'+style+'</style><main>'+''.join(b)+'</main></html>')
render()
