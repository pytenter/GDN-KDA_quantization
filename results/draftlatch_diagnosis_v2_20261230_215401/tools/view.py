"""Build a self-contained browser view of the actual calibrated intervals."""
import gzip,sys,json,csv
from pathlib import Path as P
data,out=map(P,sys.argv[1:3])
def timeline(z):
 a=z['arm'];tags={}
 for label,x,y,t,s in z['times']:tags.setdefault(label,[]).append([x,y,t])
 def value(k,i=0):return tags[k][-1][i]
 if a=='AR':
  o=value('ar_graph+',2)
  return [z['index'],z['N'],*[round((v-o)*.001,5)for v in [value('ar_graph+'),value('ar_graph-'),value('ar_graph-',2),value('sample+',2),value('sample-',2),*z['proc'],*z['reads'][0]]],round(o/1e3,4)]
 end='draft_segment-'if z['k']>1 else 'seed-'
 o=value(end,2);st=end[:-1]+'+'
 blocks=[]
 def bar(lane,name,l,h):
  if name in ("准备验证","目标图") or (h>=o-9000 and l<o+40000):blocks.append([lane,name,round((l-o)*.001,5),round((h-o)*.001,5)])
 bar(0,'末枚发射',value(st),value(end))
 bar(1,'末枚'if z['k']>1 else '种子',value(st,2),o)
 for name,x,y in [('准备验证','draft_total-','target_verify_graph+'),('元数据','prepare+','prepare-'),('发射目标图','target_verify_graph+','target_verify_graph-')]:
  bar(2 if name=='元数据'else 0,name,value(x),value(y))
 for x,y in z['reads']:bar(0,'等事件'if a=='C' and z['k']<15 and y==z['reads'][-1][-1] else '读回等待',x,y)
 for label,name in [('feature','特征'),('predict','预测'),('extra_entropy','额外熵'),('extra_threshold','阈值'),('target_verify_graph','目标图'),('draft_extend_graph','延伸图')]:
  for u,v in zip(tags.get(label+'+',[]),tags.get(label+'-',[])):bar(1,name,u[2],v[2])
 return [z['index'],z['k'],z['N'],blocks]
d={}
for z in map(json.loads,gzip.open(data/'time.jsonl.gz','rt')):
 v=d.setdefault(z['model']+' · '+z['task']+' · '+str(z['id']),{})
 v.setdefault(z['arm'],[]).append(timeline(z))
page="""<!doctype html><html lang="zh"><meta charset="utf-8"><title>DraftLatch ｜执行时间线</title>
<style>
body{font:16px/1.58 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;max-width:1220px;background:#f8fafb;color:#182c3e;margin:24px auto;padding:0 16px}h1{font-size:26px;margin:0}p{margin:4px 0 14px}select,input,button{padding:7px 9px;font-size:14px;background:white;border:1px solid #afbbc9;border-radius:5px;color:inherit}button{cursor:pointer}small{color:#526574}section{background:white;padding:12px;border-radius:7px;border:1px solid #dde4e9;margin-top:14px}svg{width:100%;display:block}table{width:100%;font-variant-numeric:tabular-nums;font-size:14px;border-collapse:collapse}th,td{padding:6px;text-align:right;border-bottom:1px solid #dee6ec}td:first-child,th:first-child{text-align:left}#tip{font-size:15px;min-height:27px;color:#1d5f90}label{margin:0 4px}
</style><h1>从最后一枚草稿到目标验证</h1><p>实际诊断遍的 CPU 单调时钟与 CUDA Event，单位 ms。鼠标悬停查看区间。所有时间轴均不用于测吞吐。</p>
<label>模型 · 任务 · 输入编号 <select id="case"></select></label><label>视图 <select id="mode"><option value="four">同轨迹 A–D</option><option value="A">single104</option><option value="SVIP">SVIP</option><option value="Step">逐步判断</option><option value="AR">普通 AR</option></select></label>
<div style="margin-top:9px"><button id="prev">上一轮</button><label>第 <input type="number" min="1" id="idx" value="2" style="width:73px"> / <span id="count"></span> 轮</label><button id="next">下一轮</button> <select id="zoom"><option value="1">末枚附近</option><option value="2">完整验证</option><option value="3">等待结束附近</option></select></div>
<section><div id="tip"></div><svg id="viz"></svg><div id="numbers"></div></section>
<p><small>投机视图以最后一枚在 GPU 完成为零点，k=1 时以种子复制完成为零点。A 为正常提前锁定，B 只发额外图，C 只等事件，D 做额外计算并读回。k=15 不追加操作。不同方法的自然轮号没有配对意义，只有 A–D 在同一输入同轮逐项核对。AR 展示相邻最多三个步，以第一个图起点为零。元数据区间包含在准备验证内，主机等待可能与设备工作重叠。</small></p>
<script>const data=__DATA__;
const el=id=>document.getElementById(id), clr={'末枚':'#07675b','种子':'#07675b','读回等待':'#c05132','等事件':'#c05132','准备验证':'#2f65a5','元数据':'#6997c7','目标图':'#7757a3','延伸图':'#9984c5','额外熵':'#ffad40','阈值':'#bb5009','AR图':'#07675b','采样':'#bd6521','输出处理':'#2f65a5'};
const fmt=n=>n.toFixed(3);for(const k in data)el('case').add(new Option(k,k));
function draw(){let src=data[el('case').value],a=el('mode').value,mode=a==='four',ar=a==='AR',arr=src[mode?'A':a],n=Math.min(arr.length,Math.max(1,Math.floor(+el('idx').value)))-1;el('idx').value=n+1;el('count').innerText=arr.length;
let v=el('viz'),W=1180,root=135,zoom=+el('zoom').value,L=ar?-0.5:zoom===3?-.1:arr[n][1]===15?-6.5:-3.3,R=ar?(arr[Math.min(arr.length-1,n+2)].at(-1)-arr[n].at(-1)+arr[n][4]+3):zoom===1?1.8:zoom===2?37:.25,scale=t=>root+(t-L)/(R-L)*(W-160),inc=ar?5:zoom===1?.5:zoom===2?5:.05,h=mode?471:ar?345:145;
v.setAttribute('viewBox','0 0 '+W+' '+h);v.innerHTML='';el('tip').innerText=ar?'普通解码的相邻时间间隔':'零点左侧表示与最后一枚计算并行的时间';
function svg(tag,atts,str){let e=document.createElementNS('http://www.w3.org/2000/svg',tag);for(let key in atts)e.setAttribute(key,atts[key]);if(str)e.textContent=str;v.appendChild(e);return e}
for(let i=Math.ceil(L/inc);i*inc<R;i++){let xx=scale(i*inc);svg('line',{x1:xx,x2:xx,y1:21,y2:h,stroke:i===0?'#46535a':'#e9eef1'});svg('text',{x:xx,y:14,'text-anchor':'middle','font-size':13},(i*inc).toFixed(inc<.1?2:inc<1?1:0))}
function bar(j,lane,label,s,e){if(s>R||e<L)return;let x=scale(Math.max(s,L)),y=j*108+34+lane*24,w=Math.max(1,scale(Math.min(e,R))-x),r=svg('rect',{x,y,width:w,height:21,rx:2,fill:clr[label]||'#576475'});r.onpointerenter=()=>{el('tip').innerText=label+'   '+fmt(s)+' ～ '+fmt(e)+' ms，耗时 '+((e-s)*1000).toFixed(2)+' µs'};if(w>label.length*15+10)svg('text',{x:x+5,y:y+15,fill:'white','font-size':13,'pointer-events':'none'},label)}
let tab=ar?'<tr><th>解码步</th><th>图跨度</th><th>采样</th><th>采样结束到下一图</th></tr>':'<tr><th>方法</th><th>k</th><th>交付</th><th>CPU 准备</th><th>主机提交提前量</th><th>GPU 目标图开始</th></tr>';
let arms=ar?arr.slice(n,n+3):(mode?['A','B','C','D']:[a]);
arms.forEach((id,j)=>{let lines,head;if(ar){let [i,count,b,e,ge,sp,se,x,y,t,u,o]=id,O=o-arr[n].at(-1);lines=[[0,'发射',O+b,O+e],[1,'AR图',O,O+ge],[1,'采样',O+sp,O+se],[2,'输出处理',O+x,O+y]];head='#'+(i+1);tab+='<tr><td>'+head+'</td><td>'+fmt(ge)+'</td><td>'+fmt(se-sp)+'</td><td>'+(arr[i+1]?fmt(arr[i+1].at(-1)-o-se):'—')+'</td></tr>'}else{let [i,k,N,z]=src[id][n];lines=z;head=id+'  k='+k;let pre=z.find(l=>l[1]=='准备验证'),V=z.find(l=>l[1]=='目标图');tab+='<tr><td>'+id+'</td><td>'+k+'</td><td>'+N+'</td><td>'+fmt(pre[3]-pre[2])+'</td><td>'+fmt(-pre[3])+'</td><td>'+fmt(V[2])+'</td></tr>'}
svg('text',{x:0,y:49+108*j,'font-size':14,'font-weight':700},head);['CPU','GPU',ar?'处理':'元数据'].forEach((k,i)=>svg('text',{x:127,y:49+108*j+24*i,'text-anchor':'end','font-size':13},k));for(let l of lines)bar(j,...l)});
el('numbers').innerHTML='<table>'+tab+'</table>'}
function change(){let v=data[el('case').value];el('mode').options[0].disabled=!v.D;if(!v.D&&el('mode').value==='four')el('mode').value='A';el('idx').value=2;draw()}
for(let i of ['case','mode'])el(i).onchange=change;el('idx').onchange=draw;el('zoom').onchange=draw;el('prev').onclick=()=>{el('idx').value--;draw()};el('next').onclick=()=>{el('idx').value++;draw()};change();
</script></html>"""
(out/'timeline.html').write_text(page.replace('__DATA__',json.dumps(d,ensure_ascii=False,separators=(',',':'))))
