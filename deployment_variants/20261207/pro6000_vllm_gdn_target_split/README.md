# vLLM GDN 的 16 路分组 split-KV 目标验证

移植自同卡 SGLang 测速所用的 `verify_mla.py`，SHA-256 为 `d8616b1648293df806c57e46b1caaecfe31529a01f2e2a78c864cdf1fe7c77ce`。新内核保留四个候选位置与同组四个查询头共读、16 路历史分段、FP32 部分结果和四位置因果后缀。由 vLLM 原生 BF16 KV 写入提供完整 K/V；通过页表读 544-token 物理页。

适配器只替换 GDN 八个全注意力层的四位置验证 CUDA Graph。普通路径、prefill 与草稿不受替换影响。完整草稿 B 和带候选共享及一次扫描刷新的 F 都能独立使用 FA2 或分组验证。F 的草稿预算固定 2,048，目标历史始终完整。目标递归状态继续用作者 LeapQuant rank-4 INT8 W16。

## 复现

在同一张 PRO 6000 的 vLLM 0.30.0、TileLang 0.1.12 环境中，从仓库根目录运行。

```bash
run="$PWD/run/pro6000_gdn_32k_target_split_20261207"
(
  rc=0
  bash deployment_variants/20261207/pro6000_vllm_gdn_target_split/launch.sh "$run" || rc=$?
  printf '%s\n' "$rc" > "$run/logs/formal.exit"
  exit "$rc"
)
```

独立实卡核验将分页内核与 FA2 和 FP32 参考比较，覆盖跨页、单请求长度变化、更换物理页及对未来位置的因果屏蔽。B 和 F 的真模型短测对照逐轮提交 token 和接受长度。W16 另运行作者内核的跨窗口回滚夹具。

正式使用上轮相同的 32 条精确 32,768-token 输入，固定 batch 32。B 和 F 的两种验证后端共四组，交错跑三轮。每次的 64 个满批引擎轮包含草稿、目标验证、接受提交、实际刷新和 W16 写回。编译、预热与预填充排除在外。GPU 计数记录每个目标层的满批回放次数，收据只在计时边界读取。
