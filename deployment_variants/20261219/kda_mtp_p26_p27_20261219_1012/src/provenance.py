"""Write a detached source map plus unified diffs relative to the P2 publication."""
from pathlib import Path
from hashlib import sha256
import sys,os,difflib,json
here=Path(__file__).resolve().parent
old=Path(sys.argv[1]);out=here.parent
base='deployment_variants/20261218/kda_mtp_p2_20261218_2126/src/'
def dig(x):return sha256(x.read_bytes()).hexdigest() if x.exists() else None
files=[]
why={'runner':'复用真实模型入口，区分新旧草稿路径，换用独立端口。','execution':'按配置和运行块校验任务，绑定参考输出与回放起点。','worker':'复用 15 档 Graph 和 KDA 提交，增加草稿路由与回放凭据。','branches':'重建新 B03，合并固定偏移与全程八分位。','extract':'按 arm 去重并导出无文本逐轮记录。','queuecheck':'绑定本轮签名和图命中。','split_plan':'生成 512 条队列与两套回放起点。','branch_export':'复核新轨迹、特征及严格样本。','supervise':'单卡推进、资格隔离、恢复、补测。','extend_route':'仅接管草稿提交后延伸并隔离诊断图。','draft_mla':'由 numeric_mla 派生的 8、16、32 路草稿全历史实现。','micro':'同状态恢复、实机事件及全词表核对。','paired':'配对计时及拒绝后缀负对照。','prereg':'基于旧版实测冻结误差限。','select_route':'仅第零折按预先固定规则选型。','online_stats':'按题聚类的自然生成比较与交叉验证。','fork_stats':'按题折外规则、独立时钟和二分复核。','observe':'轻量只读进度与剩余时间估计。','watch':'记录显存、设备负载和退出码。','finish':'单例控制、后台监控与真实退出码。','explore':'按实测决定是否追加深度。'}
with (out/'overlay.patch').open('w') as f:
 for p in sorted(here.iterdir()):
  if p.suffix not in ('.sh','.py'):continue
  q=old/p.name
  flag='add' if not q.exists() else 'same' if dig(p)==dig(q) else 'change'
  files.append({'file':p.name,'base':base+p.name if q.exists() else None,'base_sha':dig(q),'sha':dig(p),'status':flag,'comment':'沿用原 P2 文件。' if flag=='same' else why.get(p.stem,'本轮独立核验、统计或报告。')})
  if flag=='same':continue
  src=q.read_text().splitlines(True) if q.exists() else []
  f.writelines(difflib.unified_diff(src,p.read_text().splitlines(True),'a/src/'+p.name if q.exists() else '/dev/null','b/src/'+p.name))
(out/'source_map.json').write_text(json.dumps(dict(base='ead4813f242b34080ccc6c12b7b7e7493914d5c2',reference='deployment_variants/20261212/gdn_replay_draft_extend_split',files=files),ensure_ascii=False,indent=2)+'\n')
