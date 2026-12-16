from common import *
def describe():
 measured=[x for x in lines(O/'cost_stats.csv') if x['kind']=='component' and x['depth']=='all']
 notes=[]
 for name,location,source,shape,dtype,life,pos,ready,forward,keep,risk,byte,key in [
 ('HT','qwen3_5.py 1774–1801 · eagle_worker_v2.py 912–929','目标第 31 层后 final RMSNorm','1 × 4096','BF16','上一轮 extend 前可读，跨轮要留存','目标 t−1 预测已提交锚点 t','是','否','缓存被选行','低，限已接受行',8192,'read_t'),
 ('Target residual','qwen3_5.py 1781–1785','目标末层 RMSNorm 前残差','1 × 4096','BF16','融合加法后未单独返回','t−1','瞬时','否','需钩子','低，未单独保存',8192,''),
 ('HD_m','qwen3_5_mtp.py 248–264 · logits_processor.py 481–520','原生 MTP 单层，final RMSNorm 后','1 × 4096','BF16','上次 extend 选行或当前 decode，覆盖前消费','输入 t+m−1，预测 t+m','是','否','同图读取可免，跨图保存一行','低，只读 j≤m',8192,'read_d'),
 ('HN_m','qwen3_5.py 1781–1785 · layernorm.py 1090–1110','MTP final RMSNorm 前相加残差','1 × 4096','BF16','融合 norm 返回的第二项，调用者丢弃','同 HD','是','否','需钩子','低，只读 j≤m',8192,''),
 ('HT + HD_m','gpu/shadow.py · project','两路 16 维投影','2 × 16','FP32','控制器当前轮','停止点','是','否','预分配','低',128,'project'),
 ('Target current','eagle_worker_v2.py · verify','未验证候选的目标输出','m × 4096','BF16','本轮验证后','t 及以后','否','是','禁止读取','直接泄漏',None,''),
 ('GDN checkpoint','paired_deep.py · Snapshot','24 个递归层','24 × 32 × 128 × 128','FP32','跨轮，32 槽增量另存','历史边界','是','否','未作为特征','回滚前有污染风险',0,''),
 ('Conv / KV','paired_deep.py · Snapshot','时序卷积缓存与目标及 MTP 页表','按层和位置','KV BF16','跨轮','合法历史','是','否','未作为特征','必须排除候选写槽',0,'')]:
  times={x['group']+'_us':x['wall_us'] for x in measured if x['part']==key}
  notes.append(dict(tensor=name,location=location,source=source,shape=shape,dtype=dtype,lifetime=life,position=pos,available=ready,forward=forward,cache=keep,risk=risk,extra_bytes_if_copied=byte,**times))
 write(O/'table2.csv',notes)
if __name__=='__main__':describe()
