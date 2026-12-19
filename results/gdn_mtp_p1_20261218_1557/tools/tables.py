"""Render stable three-decimal tables from full precision CSV, without rounding inputs."""
from pathlib import Path
import csv,json,sys,math
from analyse import labels,display,cellnames,ours,CV,fix
def table(columns,rows):
 return '\n'.join(['| '+' | '.join(columns)+' |','|'+'|'.join(['---']+['---:']*(len(columns)-1))+'|']+['| '+' | '.join(str(y) for y in row)+' |' for row in rows])
def fmt(a):
 return f'{float(a):.3f}' if a is not None and a!='' else '—'
def pair(r):
 return f"{float(r['gain_pct']):+.3f}% [{float(r['lower_pct']):+.3f}, {float(r['upper_pct']):+.3f}]"
def run(d):
 read=lambda s:list(csv.DictReader((d/(s+'.csv')).open(encoding='utf-8-sig')))
 a,b,c,d4,e,f,g=[read(s) for s in ['T1_integrity','T2_fixed','T3_methods','T4_low96','T5_paired','T6_subgroups','T7_stages']]
 ix=lambda rows,cell,name:next(x for x in rows if x['cell']==cell and x['method']==labels[name])
 def pivot(rows,methods,cells):
  return table(['方法']+cells,[[labels[m]]+[fmt(ix(rows,u,m)['tps']) for u in cells]for m in methods])
 sections=[]
 def emit(title,tab,remark=''):sections.append('## '+title+'\n\n'+tab+'\n\n'+remark+'\n')
 emit('T1 题目和输出核对',table(['条件','面板','题数','输入范围','请求','同卡 A1 一致','跨卡一致','A1 与 A0 不同'],[[x['cell'],x['panel'],x['questions'],x['min_input']+'–'+x['max_input'],x['requests'],x['exact_a1']+'/'+x['a1_comparisons'],x['cross_equal']+'/'+x['cross'],x['a0_diff']+'/'+x['a0_matched_device']] for x in a]),'同卡列以投机请求为分母，跨卡列按题目和方法去重。原版 A0 对照按题目和物理卡去重。')
 emit('T2 固定深度曲线，单位 tok/s',pivot(b,fix,cellnames),'![原生固定深度曲线](fixed.png)')
 emit('T3 自然解码主表，单位 tok/s',pivot(c,display,cellnames),'OOF 采用四折选择，post hoc 使用本组全部 32 题选择一个 k，仅作乐观参照。')
 emit('T4 历史低熵完整题集，单位 tok/s',pivot(d4,['ar','v3',ours],[x+' (96)'for x in cellnames[:2]]),'包含低熵主面板每档 32 题，同一题不重复计入独立样本量。')
 def select(rows,cell,control,tag='all'):
  return next((r for r in rows if r['candidate']=='C5-11' and r['cell']==cell and r['control']==labels[control] and r['subset']==tag),None)
 emit('T5 C5-11 相对各对照的增幅及 95% 区间',table(['对照']+cellnames,[[labels[m]]+[pair(select(e,x,m))for x in cellnames] for m in ['v3','lean11','linear','fixed3','fixed5','fixed6',CV,'svip-tuned','fast','specpp','dv','svip-plus','ar']]),'单位为百分比。同一提示的两卡记录作为一个重采样单位，10,000 次，随机种子 20261218。胜题数及逐题中位数见 T5_paired.csv。')
 for ctrl in ['fixed3','v3',CV]:
  rows=[]
  for x in cellnames:
   for tag,title in [('all','全部'),('eos','自然 EOS'),('cap','触顶'),('lowrep','低重复'),('highrep','高重复')]:
    r=select(f,x,ctrl,tag)
    if r:rows.append([x,title,r['n'],pair(r),fmt(r['saved_s']),fmt(r['share_pct'])])
    else:rows.append([x,title,0,'—','—','—'])
  emit('T6 C5-11 相对 '+labels[ctrl]+' 的时间分解',table(['条件','子集','题数','增幅和区间','节省秒数','贡献 %'],rows),'正值表示节省时间。贡献分母为该条件下两张卡合计净节省。自然 EOS 与触顶互斥，四元组重复率 ≤10% 和 >10% 是另一种划分。净节省接近零时占比可能很大。')
 selected=['fixed3','v3','linear','lean11',ours]
 records=[]
 for x in cellnames:
  for m in selected:
   p=ix(g,x,m);r=ix(c,x,m)
   records.append([x,labels[m]]+[fmt(p[y])for y in ['verify_ms','draft_proposal_ms','extend_ms','ctrl_gpu_ms']]+[fmt(r[y])for y in ['wall_ms','k','L','N','control_reads_per_1k']])
 emit('T7 分项耗时和实际提交',table(['条件','方法','验证','提案','延伸','控制','正式轮时','k','L','N','每千枚回读'],records),'耗时单位为 ms/轮。前四项来自独立 CUDA Event 诊断，每条件预先指定两道题，每题最多 192 枚。验证包含原生验收与提交。控制计入特征与预测事件。同步、调度和未归属间隔单列，事件合计不代表正式墙钟。每千枚回读只计控制器产生的标量读取。\n\n![分项诊断](stages.png)')
 rows=read('length_change')
 emit('补表　32K 相对 8K 的吞吐变化',table(['熵组','方法','总差值','轮时贡献','提交量贡献'],[[v['entropy'],v['method']]+[fmt(v[k])for k in ['tps_change','round_effect_tps','commit_effect_tps']]for v in rows if v['method'] in [labels[m] for m in selected]]),'单位 tok/s。按 N × 1000/轮时 分解，两个替换顺序取平均。两档题目不同，分解只描述实测变化。')
 (d/'TABLES.md').write_text('# P1 实验表\n\n'+'\n'.join(sections))
if __name__=='__main__':run(Path(sys.argv[1]))
