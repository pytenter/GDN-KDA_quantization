"""Turn paired timing trajectories into an HTML viewer with no browser dependencies."""
from analyze import *
import json
by={}
for m in ['9B','4B']:
 for z in get(m):
  v=by.setdefault(m,{}).setdefault(z['task'],{}).setdefault(z['start'],{})
  assert z['method'] not in v
  marks={};jobs=[];cols=['draft_segment','target_verify_graph','draft_extend_graph','feature','predict','seed']
  for label,a,b,t,stream in z['times']:
   name=label[:-1]
   if label.endswith('+'): marks[name]=[a,t]
   if name=='draft_total' and label.endswith('-'):prep=a
   if name=='target_verify_graph' and label.endswith('+'):
    jobs.append([0,'验证准备',prep,a])
   if name in cols and label.endswith('-'):
    x,y=marks[name]
    jobs.append([1,['草稿','目标验证图','延伸图','特征','判断','首枚'][cols.index(name)],y,t])
  end=next(j[3]for j in jobs[::-1] if j[1] in ['草稿','首枚'])
  begin=next(j[2]for j in jobs if j[1]=='目标验证图')
  jobs+=[[0,'CPU 读回等待',u,v]for u,v in z['reads']]
  v[z['method']]=[z['k'],z['n'],round(begin-end,2),[[t,name,round((a-end)/1e3,5),round((b-end)/1e3,5)]for t,name,a,b in jobs]]
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>DraftLatch 同题时间线</title>
<style>
body{background:#f6f9fb;color:#142d42;font:16px/1.6 -apple-system,BlinkMacSystemFont,sans-serif;max-width:1230px;margin:auto;padding:3%}section{padding:22px;background:white;border:1px solid #d4e0ea;border-radius:12px}h1{font-size:27px;margin:0}p{color:#466075}button,select{font:inherit;background:#fff;padding:5px;border:1px solid #becdd7;border-radius:6px;margin:6px}button{cursor:pointer}svg{width:100%;font-size:14px}#key span{display:inline-block;margin:4px 16px 0 0;font-size:14px}strong{color:#143f60}
</style><h1>DraftLatch 与 SVIP 的 CPU / GPU 时间线</h1>
<p>本地 RTX 4090 · 只含单独采集的诊断轮。切换输入位置可查看真实的轮次边界。<br>横轴以该方法最后一枚草稿结束为零点，k=1 时以首枚准备结束为准。负数表示此前已经执行。</p>
<section>
模型<select id="m"><option>9B</option><option>4B</option></select>
题目<select id="q"><option value="MT">MT-Bench</option><option value="HE">HumanEval</option><option value="GSM">GSM8K</option></select>
已输出<select id="pos"></select>
<button id="prev">上一轮</button><button id="next">下一轮</button>
<select id="view"><option>末枚附近</option><option>完整轮</option></select>
<div id="key"></div><svg id="chart" viewBox="0 0 1160 495"></svg>
<div id="hint">把光标移到色块上查看时长。</div></section>
<p>仅列出 SVIP 与 single104 同题且自然推进到相同前缀的轮次。实际选深可以不同。三条 single104 路径候选和决定逐轮一致。CPU 的标量等待可与 GPU 工作重叠，空白处也可能有未标记算子。图中时间不用于正式测速。</p>
<script>
const data=DATA_HERE, C={'验证准备':'#187960','CPU 读回等待':'#e3aa47','目标验证图':'#515d87','草稿':'#216fad','延伸图':'#778ca9','判断':'#9f4180','特征':'#589ea0','首枚':'#556c6c'},arms={'svip-tuned':'SVIP','dl40':'single104','dlpipe':'异步读回','dlwait':'末枚加判断'};
const $=id=>document.getElementById(id), sel=id=>$(id).value, here=()=>data[sel('m')][sel('q')];
$('key').innerHTML=Object.entries(C).map(([c,v])=>'<span><b style="color:'+v+'">■</b> '+c+'</span>').join('');
function reset(){let x=here();$('pos').innerHTML=Object.keys(x).filter(k=>Object.keys(x[k]).length===4).map(k=>'<option>'+k+'</option>').join('');draw()}
function draw(){let z=here()[sel('pos')],f=$('view').selectedIndex;
if(!z){$('chart').innerHTML='';return}
let jobs=Object.values(z).flatMap(u=>u[3]),lo=f?Math.floor(Math.min(...jobs.map(j=>j[2]))):-3,hi=f?Math.ceil(Math.max(...jobs.map(j=>j[3]))):2;
const X=x=>184+810*(x-lo)/(hi-lo), T=(x,y,t,c='#163550')=>'<text x="'+x+'" y="'+y+'" fill="'+c+'">'+t+'</text>';
let s=T(10,32,'相对时刻 (ms)')+T(1015,32,'至验证图间隔');
for(let i=0;i<=10;i++){let v=lo+(hi-lo)*i/10,p=X(v);s+=T(p-10,32,v.toFixed(1))+'<path d="M'+p+' 44v430" stroke="#dbe1e7"/>'}
s+='<path d="M'+X(0)+' 44v430" stroke="#132539" stroke-dasharray="3 3"/>';
let y=66;for(let [a,n]of Object.entries(arms)){
 let [k,d,g,steps]=z[a];s+=T(6,y+15,n)+T(6,y+43,'k='+k+' · 交付 '+d)+T(137,y+15,'CPU')+T(137,y+43,'GPU')+T(1016,y+43,(g/1000).toFixed(3)+' ms','#b64134');
 for(let [row,l,b,e]of steps){
 if(e<lo||b>hi)continue;
 let x=X(Math.max(b,lo)),w=Math.max(0.65,X(Math.min(e,hi))-x);
 let title=n+' · '+l+' | '+b.toFixed(3)+' 至 '+e.toFixed(3)+' ms，共 '+((e-b)*1000).toFixed(1)+' μs';
 s+='<rect x="'+x+'" y="'+(y+28*row)+'" width="'+w+'" height="20" rx="1" fill="'+C[l]+'"><title>'+title+'</title></rect>'}
 y+=106}
 $('chart').innerHTML=s;for (let el of document.querySelectorAll('rect'))el.onmouseenter=()=>$('hint').textContent=el.textContent}
$('m').onchange=$('q').onchange=reset;$('pos').onchange=$('view').onchange=draw;
$('prev').onclick=()=>{$('pos').selectedIndex=Math.max(0,$('pos').selectedIndex-1);draw()};
$('next').onclick=()=>{$('pos').selectedIndex=Math.min($('pos').length-1,$('pos').selectedIndex+1);draw()};
reset();$('pos').value='126';draw();
</script></html>"""
Path('timeline.html').write_text(html.replace('DATA_HERE',json.dumps(by,ensure_ascii=False,separators=(',',':'))))
