from common import *
def get(name,g=None,**kw):
 return [r for r in lines(O/(name+'.csv')) if (not g or r['group']==g) and all(r[x]==str(k) for x,k in kw.items())]
def row(name,g=None,**kw):
 r=get(name,g,**kw);assert len(r)==1,(name,kw,len(r));return r[0]
def three(x):
 if x is None or x=='':return '—'
 if isinstance(x,(int,np.integer)) or (isinstance(x,str) and 'e-' in x):return str(x)
 try:return f'{float(x):.3f}'
 except:return str(x)
def table(h,rows):
 return '\n'.join('|'+'|'.join(three(v) for v in line)+'|' for line in [h.split(),['---']*len(h.split()),*rows])
def gather(m,g,k,**kw):
 return row(m,g,**kw)[k]
def vals(a,v):return [a[k] for k in v.split()]
def delay(g,tag):
 return row('table5',g,policy=tag,scope='both',cost='deployed' if tag in ['R7','R8','R9'] else 'frozen')
def perf(g,k):return row('table3',g,method=k)
def p0row(g,k):return row('table1',g,rep='rotate',policy=k)
def curve(g,task,k,field='ap'):
 return np.mean([float(a[field]) for a in get('metrics',g,task=task,method=k) if a[field]])
def risk(g,scope,k):
 return row('risk',g,scope=scope,method=k)['ap']
def short(g):return g.removeprefix('speed')+'K'
def sizeinfo(g):
 a=get('capture',g);whole=[x for x in a if x['eligible_primary']=='1']
 return [short(g),len(a),sum(x['same_cache']=='0' for x in a),sum(bool(x['prior_reason']) for x in a),len(whole),len(set(x['key'] for x in whole)),*map(lambda z:int(z),[len(get('capture',g,eligible_primary=1,fold=f)) for f in range(4)])]
def core():
 tabs=[]
 tabs.append(table('干预 8K 32K 8K较M5% 32K较M5% 8K较强基线% 32K较强基线%',[[nm]+[p0row(g,k)[v] for v in ['tps','vsM5','vsStrong'] for g in glist] for k,nm in zip('ABCDEFG',['A 原始 M5','B 完美机会门控','C 只判断推荐值不值得','D 原集合必追加，理想长度','E 原集合可以取消','F 只救漏选并选对长度','G 完美门控和长度'])]))
 tabs.append(table('表示 决策前可见 需要额外前向 另存字节 8K读出µs 32K读出µs',[vals(r,'tensor available forward extra_bytes_if_copied')+[r.get(g+'_us','') for g in glist] for r in lines(O/'table2.csv')]))
 tabs.append(table('输入特征 维度 8K_AP 32K_AP 8K_AUC 32K_AUC 8K等量净收益 32K等量净收益',[[nm,int(perf('speed8',k)['dim'])]+[perf(g,k)[v] for v in ['ap','auc','matched_net'] for g in glist] for k,nm in zip(['H'+str(i) for i in range(11)]+['H2tok','H5tok','H2past','HN'],['H0 当前概率','H1 加累计统计','H2 加 V3 信息','H3 加 MTP','H4 加目标','H5 加两者','H6 加轨迹变化','H7 对齐后的关系','H8 条件打乱','H9 等维噪声','H10 仅隐藏向量','H2 + token','H5 + token','H2 + 历史接受','H2 + 归一化前 MTP'])]))
 labels=['<0.50','0.50–0.70','0.70–0.90','0.90–0.95','0.95–0.99','≥0.99']
 tabs.append(table('输入 Top-1概率 位置 题数 正例 H2 H3 H4 H5 H8 H5增量 95%区间',[[short(r['group']),labels[int(r['bin'])]]+[int(float(x)) for x in vals(r,'n prompts positive')]+vals(r,'H2 H3 H4 H5 H8 H5_diff')+['['+three(r['H5_lo'])+', '+three(r['H5_hi'])+']' if r.get('H5_lo') else '—'] for r in lines(O/'table4.csv')]))
 tags=['R0','R1','R2','R3','R4','R5','R6','R7','R8','R9','R10','R11','R12']
 tabs.append(table('停止策略 8K 32K 8K较V3% 32K较V3% 8K较M5% 32K较M5%',[[nm]+([delay(g,k)[v] for v in ['tps','vsV3','vsM5'] for g in glist] if k!='R10' else ['未触发']*6) for k,nm in zip(tags,['R0 原 V3','R1 逐枚判断','R2 禁止提前锁定','R3 静态调度','R4 原 M5','R5 只调 M5 阈值','R6 H2 二分类门控','R7 双向量门控','R8 门控和选长度','R9 直接预测收益','R10 联合训练','R11 受限理想策略','R12 全深度理想策略'])]))
 tabs.append(table('输入 方法 每次轮换调用数 零成本tok/s 开关差µs 计费µs 计费后tok/s 超V3余量µs 超强基线余量µs',[[short(r['group']),r['policy'],int(float(r['calls']))]+vals(r,'zero us_observed us_deployed real vsV3_us vsStrong_us') for r in get('table6',scope='both')]))
 return tabs
