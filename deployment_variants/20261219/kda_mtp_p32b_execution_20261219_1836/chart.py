"""Self-contained comparison chart. Data embedded from the finalized CSVs only."""
from shared import *
import sys
def chart(d):
 a={k:rows(d/f) for k,f in [('live','T8_online.csv'),('replay','T7_replay.csv'),('steps','T6_cost.csv'),('marginal','T3_forced.csv')]}
 page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Ling 短链执行实验</title>
<style>
body{font-family:system-ui,sans-serif;margin:0;background:#f2f4f5;color:#132942}main{max-width:910px;margin:auto;padding:4vw 3vw}section{background:white;padding:2em;margin:1em 0;border-radius:1em}button{font:inherit;color:#264062;background:#f2f4f6;border:none;padding:.5em 1em;border-radius:2em;cursor:pointer}button[aria-pressed=true]{color:white;background:#154765}p{line-height:1.7}small{letter-spacing:.08em;color:#236157}h1{font-size:1.9em}svg{width:100%;font-family:inherit;font-size:15px}#cap,#txt{font-size:.95em;color:#41576a}
</style><main><small>LING-3.0-TINY　 /　RTX 4090　 /　32K　 /　P3.2b</small><h1>省下等待时间后，自适应能快多少？</h1>
<section><h2>相对分段固定两枚的解码吞吐</h2><button onclick="plot(0)">自然生成</button> <button onclick="plot(1)">同前缀回放</button><div id="fig"></div><p id="cap"></p></section>
<section><h2>优化前后每轮多花的时间</h2><button onclick="cost('all')">全部</button> <button onclick="cost('2')">停在两枚</button> <button onclick="cost('3')">继续第三枚</button><div id="bars"></div><p id="txt"></p></section>
<p>16 道开发题，按高低熵分层、按题配对重采样 10,000 次。点为总量之比，横线为 95% 区间。跨零时不能确认稳定加速。自然生成每种方法重复两次，同前缀回放来自固定三枚历史，124 个起点各三次。</p></main>
<script>
const d=DATA, b=document.querySelectorAll("button"), names={DF0:"DF0 · 一或两枚",OF1:"EF1 · 累计概率",OF2:"EF2 · 加接受历史"};
function text(x,y,t,c="#183955",a="start"){return '<text x="'+x+'" y="'+y+'" fill="'+c+'" text-anchor="'+a+'">'+t+'</text>'}
function line(x,y,w,z,c="#e3eaec",r=1){return '<line x1="'+x+'" x2="'+w+'" y1="'+y+'" y2="'+z+'" stroke="'+c+'" stroke-width="'+r+'"/>'}
function plot(i){
 b[0].setAttribute("aria-pressed",!i);b[1].setAttribute("aria-pressed",!!i);
 const data=i?d.replay:d.live,key=i?"vs_P2":"gain",x=v=>315+76*v;
 let svg='<svg viewBox="0 0 800 217">';
 for(let a=-2;a<=4;a++)svg+=text(x(a),200,a+"%","#496579","middle")+line(x(a),15,x(a),178,a?"#e3eaec":"#1d374b",a?1:1.7);
 Object.keys(names).forEach((m,j)=>{let o=data.find(v=>v.method==m),v=+o[key],l=+o[key+"_low"],h=+o[key+"_high"],y=j*54+41,c=l>0?"#00786d":"#9d5810";
 svg+=text(1,y+5,names[m])+line(x(l),y,x(h),y,c,3)+'<circle fill="'+c+'" cx="'+x(v)+'" cy="'+y+'" r="7"><title>'+v.toFixed(3)+'% ['+l.toFixed(3)+', '+h.toFixed(3)+']</title></circle>'+text(793,y+5,(v>0?"+":"")+v.toFixed(3)+"%",c,"end");
 });document.getElementById("fig").innerHTML=svg+'</svg>';document.getElementById("cap").textContent=i?"每个起点恢复同一快照。两种优化后的追加策略点估计均为正，区间仍跨零。":"每种策略用自己的实际历史。DF0 是唯一相对固定两枚区间完全高于零的方法。";}
function cost(k){
 ["all","2","3"].forEach((m,j)=>b[j+2].setAttribute("aria-pressed",m===k));
 let svg='<svg viewBox="0 0 800 220">';
 ["EF1","OF1","EF2","OF2"].forEach((m,j)=>{let z=d.steps.find(a=>a.method===m&&a.k===k),v=+z.mean_us,c=j%2?"#00786d":"#657c93",y=25+52*j;
 svg+=text(0,y+5,"EF"+m[2]+(j%2?" 优化后":" 原版"))+line(113,y,113+.79*v,y,c,19)+text(790,y+5,v.toFixed(3)+" µs",c,"end");});
 document.getElementById("bars").innerHTML=svg+"</svg>";document.getElementById("txt").textContent=k==="3"?"决定追加时，两枚验证准备会作废。三枚分支的成本反而上升。":"先排队计算第二枚及预测，在等待期间准备两枚验证。多数轮停在两枚，节省的时间足以覆盖追加时的代价。";}
plot(0);cost("all")
</script></html>"""
 (d/'compare.html').write_text(page.replace('DATA',json.dumps(a,ensure_ascii=False).replace('</','<\\/')))
if __name__=='__main__':chart(Path(sys.argv[1]))
