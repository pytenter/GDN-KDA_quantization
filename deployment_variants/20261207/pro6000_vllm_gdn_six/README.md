# PRO 6000 上的 GDN FP32 与 LeapQuant 六组对照

在前一轮 32K 分组 split-KV 部署上增加原生 FP32 递归状态和普通解码 A。两种精度都用 Qwen3.5-9B 的 BF16 权重和注意力缓存。普通解码 A 用原生 FA2。B 和 F 的四位置目标验证采用同一个 16 路分组 split-KV，始终读取完整目标历史。B 读完整草稿历史，F 使用 2,048 位预算、共享候选读出和一次扫描刷新。

FP32 在 24 个 GDN 层使用 vLLM 的原生 FP32 状态递推及接受槽。LeapQuant 使用作者的 rank-4 INT8 W16。资格短测检查 FP32 状态与接受槽，核对 LQ 的 INT8 残差、scale 与补偿张量。LQ B、F 从上一轮按输入、源码、GPU、满批重放和实际退出收据复用三次计时。

从 PRO 6000 的项目根目录复跑。

```bash
run="$PWD/run/pro6000_gdn_32k_six_20261207"
prior="$PWD/run/pro6000_gdn_32k_target_split_20261207"
(
  rc=0
  bash deployment_variants/20261207/pro6000_vllm_gdn_six/launch.sh "$run" "$prior" || rc=$?
  printf '%s\n' "$rc" > "$run/logs/formal.exit"
  exit "$rc"
)
```

batch 32 主表使用上一轮相同的 32 个精确 32,768-token 输入。每次独立计时 64 个引擎解码轮，吞吐以真正提交的 token 为分子。四个新组交错执行，两个复用组与新记录按重复号配对，保留测量时间差。缓存池探测独立于主表，分别检查 FP32 F 与 LeapQuant F 在真 batch 44 的满批回放、实际缓存池、生成期刷新和是否抢占。
