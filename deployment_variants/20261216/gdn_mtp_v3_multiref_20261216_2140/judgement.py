from common import *
def assess(rows,para,ci):
 p=rows('P1_pairs_fork');high=rows('P3_pairs_fork')
 if not p:return
 lookup={(r['group'],r['source'],r['a'],r['b']):r for r in p}
 def values(a,b,field='ratio'):return [float(lookup[g,'all',a,b][field])for g in groups]
 checks=values('lean','double')+values('lean','v3')
 para('主候选 A 对 B、C 四个工程点估计的最低比值为 %.3f。'%min(checks)+('达到预筛所需的 0.99 点估计。还需检查来源内方向和质量。'if min(checks)>=.99 else '有点估计低于预设的 0.99，未通过预筛。')+' 32K 自然吞吐仍触发保留 C 的规则。')
 for b,label in [('late','第 1 枚首查'),('stride','逐枚检查'),('noadd','一步补齐'),('linear','C9 成本表'),('last','有序概率序列')]:
  lo=values('lean',b,'lo');up=values('lean',b,'hi')
  choice='有两档同向支持，建议保留' if min(lo)>1 else '两档均落后，建议不保留' if max(up)<1 else '尚待确认，冻结版本先保持原样'
  para(label+'　'+choice+'。A 对相应消融的两档比值为 '+'、'.join(ci(lookup[g,'all','lean',b]) for g in groups)+'。')
 second=values('stats','double','hi')
 para('D2 及远距离锁定　'+('B 在两档均有方向性收益，建议保留整套继续机制。'if max(second)<1 else '没有观察到 B 在两档都有明确增益的证据，工程上暂不保留第二阶段；没有证明两者等价。'.replace('；','。'))+'此项同时变化了远锁、间隔和继续预测。')
 for g in groups:
  for m in ['lean','svip-tuned']:
   a=[q for q in rows('P2_allocation')if q['group']==g and q['m']==m and q['scope']=='strict']
   if not a:continue
   f={q['mode']:float(q['tps'])for q in a}
   para(g.replace('speed','')+'K '+('A'if m=='lean'else '调优 SVIP')+f" 每轮平均提议 {float(a[0]['depth']):.3f} 枚。按已知深度查表相对均分 {(f['known']/f['equal']-1)*100:+.3f}%，在线相对预知 {(f['online']/f['known']-1)*100:+.3f}%，在线相对均分 {(f['online']/f['equal']-1)*100:+.3f}%。")
 para('分配实验固定的是各方法自己的总提议量，不同方法的分配增幅不能直接相减作因果解释。消融结论来自开发侧，不在两个长度之间事后拼装控制器。')
 if high:
  for g in groups:
   a=next(x for x in high if x['group']==g and x['source']=='all' and x['a']=='lean' and x['b']=='svip-tuned')
   b=next(x for x in rows('P3_pairs')if x['group']==g and x['b']=='svip-tuned')
   para(g.replace('speed','')+'K 高熵先导中，A 对调优 SVIP 的同前缀比值为 '+ci(a)+'，自然吞吐比值为 '+ci(b)+'。'+('方向发生反转，不能宣称稳定迁移。'if (float(a['ratio'])-1)*(float(b['ratio'])-1)<0 else '两种口径方向一致，仍需独立验证。'))
