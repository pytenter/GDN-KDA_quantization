from tables import *
def main():
 meta=paneldata()
 desired=['8K-low','8K-high','32K-low','32K-high','all']
 out=[]
 def append(*a):out.extend(a)
 def reading(f):return load(f+'.csv') if (root/(f+'.csv')).exists() else []
 def tab(items,cols,text=()):
  if not items:return '本阶段尚无完整可核验的记录。'
  data=[]
  for v in items:
   r={}
   for k in cols:
    a=v.get(k)
    if k not in text and a not in (None,''):
     try:a=float(a)
     except ValueError:pass
    r[k]=a
   data.append(r)
  return table(data,cols)
 def tb(x,c,t=()):return tab(x,dict(i.split('=') for i in c.split()),t)
 cases=reading('natural');strict=reading('strict_branches');snaps=reading('anchor_map')
 full=len(cases)==1152
 logs=reading('T7_attempts')
 append('# Ling-3.0-tiny 原生 MTP 深度与成本实验','本报告只涉及指定的 32 道 SPEED-Bench 开发题。每组 8 题，同一题的重复、快照和分支共享统计单位。未读取 808 道封存题。')
 append('## 覆盖范围',f'自然生成 {len(cases)} / 1,152 条，同前缀轨迹重建 {len(reading("rebuild"))} / 32 题，严格分支 {len(strict)} 条。短测、功能测试、独立分项与特征诊断不进入自然吞吐。')
 t1=reading('T1_summary')
 append('## T1　目标数值与状态路径',tb(t1,'attempt=运行 comparisons=同快照比较 scores_identical=分数一致 argmax_vector_identical=整列选词一致 delivery_identical=交付前缀一致 max_abs=分数最大绝对差',('comparisons','scores_identical','argmax_vector_identical','delivery_identical')))
 append('对同一快照的相同候选前缀，附探针原版与无探针原版分别保存，不能叠加样本数。原版 14 个快照中，宽度 2–8 相对宽度 16 的 98 次对照均在第 2 层 MoE 路由首次出现可观测差异。宽度 9–16 的 112 次均一致。专用矩阵向量内核原本只用于 1–8 行。首差位置与该切换吻合。', 'A0 与 N3 保留环境原版。A1 与 B 固定目标侧 MoE 路由、投影和 LM head 归约形式，MLA 以绝对位置分配连续小块至 16 个分片，按逻辑位置屏蔽未来行，FP32 归并。A1 真实单行调用 KDA 更新，B 各深度独立捕图。统一设置同时改变了多个算子，不能将所有收益只归于路由。', 'N3 保存候选递归状态，B 在验证时只保存原始 K、V、逐通道门控与 beta。使用 32 个记录槽，每轮只折入实际接受的前缀，故每轮一次合并。与周期性写回比较时必须区分。层级对照另见 T1_common.csv、T1_snapshots.csv。')
 if full:
  t=reading('T3');best=reading('T3_best');ci=reading('T3_paired')
  append('## T2　四条正式路径','同一方法的两遍时间与实际交付分别求和。吞吐扣除首个非空流式包，端到端包含预填充。原版与统一版会产生不同文本，跨文本数值仅描述实际运行。',tb(reading('T2'),'cell=分组 method=方法 tok_s=解码tok/s e2e=端到端tok/s ttft_ms=首包ms N=交付/轮 A1_agree=同A1 A0_agree=同A0 EOS=EOS cap=触顶',('A1_agree','A0_agree','EOS','cap')))
  append('## T3　固定深度与逐题事后选择',tb(best,'cell=分组 best=整组最佳 tok_s=解码tok/s vs_B03=对B03倍数 prev_gain=对浅一档相对增益 next_gain=对深一档相对增益 cv_tok_s=留折速度 request_oracle=逐题事后tok/s'))
  append('每折以另外三折选固定深度，按留出题总输出除以总耗时汇总。全体按工作量合并，各组等权结果另见 T3_equal_weight.csv。95% 区间按题配对重采样 10,000 次，随机种子 20261218。全样本最优为探索性描述，不能视为新题保证。')
  for c in desired:
   rows=[x for x in t if x['cell']==c and x['method'] not in ('A0','N3')]
   append('### '+c,tb(rows,'method=固定方法 tok_s=解码tok/s vs_A1=对A1 vs_B03=对B03 e2e=整题tok/s ms_round=ms/轮 L=接受/轮 N=交付/轮 accept=接受率 EOS=EOS cap=触顶 peak_GiB=峰值GiB',('EOS','cap')))
 if strict:
  append('## T4　整轮与分项成本','无探针 wall 覆盖草稿提案、验证、接受、提交与延伸。切图和快照恢复另记。GPU 分项来自每题最早与最晚的有效快照。相邻位置的增量是实测差值。CUDA Graph 内 KDA、MLA 和 MoE 等未逐算子计时，不能用不同口径相减。分段线性预设折点 4、8。',tb([x for x in reading('T4_fits') if x['split']=='all'],'cell=分组 cost=阶段 method=模型 slope=线性斜率 r2=R² rmse=RMSE max_abs=最大误差 max_k=位置 max_rel=最大相对误差 spearman=排序相关',('max_k',)))
  groups=by([r for r in reading('T4_fits') if r['split']!='all'],lambda v:(v['cell'],v['cost'],v['method']))
  append(tb([dict(cell=c,cost=p,model=m,rmse=math.sqrt(np.mean([float(y['rmse'])**2 for y in s])),hit=sum(z['actual_best']==z['predicted_best'] for z in s)) for (c,p,m),s in groups.items()],'cell=分组 cost=阶段 model=拟合 rmse=留题RMSE hit=排序首位一致折数',('hit',)))
  append('## T5　同前缀局部上限','每个前缀全部 15 档同起点、每档 3 遍。主分析要求剩余超过 16、无裁剪、交付与 A1 对齐。逐题选一档与逐轮选一档均用总交付量除以总时间。留出一遍计时仍看过未来接受结果，不能作为在线实测。',tb([v for v in reading('T5') if v['view']=='strict'],'cell=分组 action=选择 snapshots=前缀数 tok_s=局部tok/s vs_B03=对B03 vs_fixed=对最强固定 vs_prompt=对逐题 held_vs_fixed=留出计时对固定 with_switch=含切换tok/s reversals=题内反转题数',('action','snapshots','reversals')))
  append('## T6　接受链与追加成本',tb([v for v in reading('T6_chain') if int(v['k'])==15],'cell=分组 n=分母 zero=零接受 ge3=P≥3 ge5=P≥5 ge8=P≥8 ge12=P≥12 ge15=P≥15',('zero','n')))
  append('第 15 枚全接受为右删失。经验命中率只包括已经到达的位置。features.csv 中使用该位置实际草稿词表计算概率、熵和间隔，未来标签在 labels.csv 中。T6_extra.csv 按同前缀相邻深度计算净增益，时间价格由同组其他题的最佳固定吞吐决定。这不能替代在控制器真实停止点做追加消融。')
  for n in ['depth','time','accept','oracle','choice']:append(f'![]({n}.png)')
 append('## T7　完整性与复现',f'保留 {len(logs)} 个有退出收据的 GPU 进程，其中 {sum(x["exit"]!="0" for x in logs)} 个非零退出。运行清单见 T7_attempts.csv。每次失败独立留痕，历史失败不计入有效请求。物理状态与图见 T7_buffers.csv、T7_graphs.csv，原始输入和输出留在私有目录。')
 (root/'REPORT.md').write_text('\n\n'.join(out)+'\n')
if __name__=='__main__':main()
