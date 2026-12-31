# 代码核查与时间边界

以下行号对应原部署中加入探针前的代码。两代控制器主要差异可查 prior/online3.diff、prior/v3_segments.diff、prior/code_check.csv。新测部署变化见 raw/online3_9B.diff、raw/online3_4B.diff 和 src/v2probe.py。所有插桩在本次新副本内，原始方法、原论文和推理环境保持不变。

## 单目标、逐步策略与 SVIP

- DL20556 的 controller104.py 第 12–25 行投影第 m+2 列，输入是本轮 1 到 m 已见概率。13 个头的参数数目含偏置为 104。第 69–75 行取严格大于阈值。第 82–117 行依次跑特征图、预测图和标量读取，或按已经锁定的动作追加末枚。实际最小深度 2。m=14 不额外打分，直接补到 15。故 k=15 对应 13 次判断、14 个动作。不能用动作数代替同步次数。
- 新 Step 复用同样的输入序列，取原始 m+1 列，能停在 1。继续后重判，m=14 仍判断一次。老 NOLOCK40 在 deployment_variants/20261224 的 TAU40_4Bench/bridge.py 第 65–80 行绑定多目标、累计最小值校正和阈值效用扫描。给定 m，最优深度等于 m 就验证，否则仅再猜一枚，仍未达上限则重判。两代均能停在 1，观察目标及数值处理不同。因而历史 OLS 效应包含对照实现变化。静态对照保留计算和读回，通常取 k=5。不能用原生 Fixed-5 替换。
- online3.py 第 227、234、327、334、413、626 行附近依次为标量读取、原决策、单段草稿、分段链、验证和交付处理。SVIP 读取归一化熵及冻结阈值，保留 k=1。到 k=15 时它和新 Step 各有 14 次判断。相同深度不能推出所有控制器判断次数相同。
- v3_segments.py 的 Captures._forward_piece 第 81–104 行做单层前向、保留必要 logits、Top-1 与 carry。第 125–149 行捕图，每个相邻区间均有单独发射路径。105 个可捕获区间只反映预建图的覆盖能力。历史对照中实跑仍是逐枚生成。主机发射时刻和 GPU 首个 kernel 开始之间可能存在排队。
- V2 为 B、D 在正常控制器结束后执行 entropy[k−1] 及同位置的 svip-tuned 决策图。预测输出进入原 SVIP 独立标量缓冲区，D 取值只存审计记录，C 用同流的事件代替。审计遍结束时核实第 k 个候选、对应槽位的熵、冻结阈值和输出动作。k=15 三个额外分支均不执行。未改验收或状态。时间线中 CPU 准备区间从 draft_total 返回至目标图 replay 包装器，单独的元数据子区间由 eagle_prepare_for_verify 标识。

## 公共执行路径

相对目录为 sglang/srt。目标批次模型在 strict.py:46–99、numeric.py、coherent.py:78–119 中安装 aligned2 的固定投影与递归。投机的目标验证使用单独的形状，真实 AR 使用单位置。目标普通路径的连续状态更新和候选验证的提交路径不相同。

|具体位置|本次核验到的内容|仍需区分|
|---|---|---|
|managers/scheduler.py 的 event_loop_overlap、run_batch、process_batch_result|交付与下一次发射交叠，CPU 等待会跨轮|结果处理里的显式等待不能代表所有 CPU 等待|
|model_executor/runner/decode_cuda_graph_runner.py:1276、1449 和 model_executor/runner_backend/full_cuda_graph_backend.py:149|load_batch 装入元数据，随后 execute 和图 replay|图外工作与 GPU 上整个图分别测量|
|layers/attention/hybrid_linear_attn_backend.py:424–438、576、641–699|解码时生成和搬运强制刷新标志，更新游标前构造有效槽、去重并写回。TARGET_VERIFY 不走这一段解码游标推进|搬运刷新标志不代表真的进行了检查点合并|
|speculative/eagle_worker_common.py:461、speculative/eagle_utils.py:511|目标验证入口、验证元数据准备。最后一次等待会推迟准备发射|目标图内的状态重放和图外接受提交不可互换|
|models/qwen3_5_mtp.py:243、layers/logits_processor.py:833–895|原生 MTP 调用词表投影。4B 单输入另在图内单独界定该函数|函数区间包含其内部操作，没有 DRAM 计数器或逐条指令|
|controller104.Policy.read 和 online3.scalar|每次判断的主机分支有对 GPU 输出的依赖|逐次的 scalar 时间之和包含前方队列和已提交工作|

独立 AR 探针核对原模块 SHA-256，数值为 d3fa4f08292c50c6a6a4b81acc19edb2dddd8b217a22a4389b65e12635a64886。计时点依次围住 load_batch、_replay_metadata、ff_mask.to、有效槽索引、torch.unique、第二次掩码索引和位置写回。探针位置和插入逻辑见 tools/ar_one.py。CPU 事件依照同一请求的原点对时，跨度嵌套，不能求和。仅记录时钟，未把新增同步放进 AR。
