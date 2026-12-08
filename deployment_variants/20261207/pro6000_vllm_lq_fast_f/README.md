# PRO 6000 vLLM 2K 目标引导草稿快路径

这组实验复用原 4K/8K 的 PRO 6000、冻结输入、vLLM 0.30.0、TileLang 0.1.12 及原版作者 LeapQuant W16 目标验证。GDN 和 KDA 分别以 TP1 测量。目标端读取完整历史，保留三步 NEXTN、四个验证位置和相同的接受规则。F 仍用最近 1,024 个历史位置与目标 query 选择的 1,024 个远端位置。草稿使用原绝对位置和 BF16 KV。

| 配置 | 草稿历史 | 草稿前向 |
|---|---|---|
| 完整草稿 B | 完整历史 | 原 vLLM eager |
| 原版 F | 2K 目标引导 | 原逐查询头索引注意力，eager |
| 快路径 F | 2K 目标引导 | 批量页索引、分组读 KV、三次独立草稿 CUDA Graph 回放 |

快路径只捕获三次草稿模型前向，含原生 BF16 KV 写入。生成索引时读取当前请求的实际页表。索引内核与分组注意力在图内运行，目标引导刷新、采样及当前元数据更新仍计入请求墙钟。三组共用原有的目标 CUDA Graph。历史预算限制草稿读取，缓存仍保留完整历史供刷新使用。

KDA 的分组 MLA 使用额外的 BF16 残差乘法近似原来用 FP32 概率计算的加权和。初版在固定短测中改变了草稿接受长度。短测保留原始收据，正式比较使用复核后的实现。

## 执行

在原 PRO 6000 checkout 中执行。每个阶段独占本轮 GPU 锁，正式请求只测 batch 32。

```bash
task=deployment_variants/20261207/pro6000_vllm_lq_fast_f
out=run/pro6000_vllm_lq_fast_f_20261207
bash "$task/launch.sh" "$out" rollback
bash "$task/launch.sh" "$out" kernel --benchmark-calls 20
bash "$task/launch.sh" "$out" indices
bash "$task/launch.sh" "$out" qualify
bash "$task/launch.sh" "$out" formal
bash "$task/launch.sh" "$out" report
```

资格检查用两个独立请求，记录每轮提交 token 和接受长度，核对目标引导索引与作者内核的回滚。固定长度段在三组上均至少预热到 16 个已生成 token。正式每点运行三轮，计时 64 个满批解码轮。`summary.json` 报告同轮配对的吞吐比值，`timing.csv` 保留分子、秒数、每轮提交和刷新。`smoke/`、`formal/` 保留各次实际配置、CUDA Graph 收据、退出状态和复现命令。

KDA 4K 的原版和分组版若仅在接受长度上有差异，脚本会先封存该次短测。用两个 `smoke/` 下已通过退出核验的原版和快版目录设置 `old` 与 `fast`，再在同一张卡上比较分组 eager 与分组 Graph。该对照要求两者的每轮提交、接受和选块收据相同，逐次核对实际索引，与原版对齐的目标输出 token 也必须相同。

```bash
proof="$out/qualification/kda-4096-draft-eager/$(date +%s%N)"
rc=0
bash "$task/launch.sh" "$out" eager-check --old-receipt "$old" \
  --graph-receipt "$fast" --out "$proof" || rc=$?
mkdir -p "$proof"
printf '{"returncode":%s}\n' "$rc" > "$proof/exit.json"
test "$rc" -eq 0 || exit "$rc"
bash "$task/launch.sh" "$out" formal --model kda --length 4096
```
