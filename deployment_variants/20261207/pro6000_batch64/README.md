# PRO 6000 上的 batch 64 纯解码测速

在同一张 RTX PRO 6000 上串行测量 Qwen3.5-9B 和 Ling-3.0-tiny。每个模型在精确 4,096 和 8,192 输入 token 下分别运行 FP32-A/B/F 和 LeapQuant-A/B/F。总计 24 个测速点，每点三轮。A 为普通解码，B 为原生 NEXTN 全历史草稿，F 为目标引导 2,048 历史位置。目标注意力保留完整历史。目标权重、注意力 KV 和草稿精度沿用原部署；LeapQuant 使用作者 TileLang 的 rank-4 INT8 W16。

GDN 的 B/F 使用 16 路分组 split-KV 目标验证。F 使用前一轮已核验的草稿 Graph 与分组读 KV，LeapQuant B/F 保留前一轮的共享检查点实现。KDA 的 B/F 使用已核验的四位置 Triton MLA 目标验证和原生草稿执行方式。KDA 两种长度统一用原始目标引导 F，因为独立的草稿 Graph 快路径在 4K 有接受结果分叉。两种模型的正式结果按各自同卡、同输入和同轮次配对。

各模型沿用冻结清单前 64 个独立请求 ID。同长度的 64 条输入中有 44 份不同的 token 序列，保存实际哈希与顺序。关闭 prefix cache，检查每轮确有 64 条活跃请求和独立请求状态。全部计时点固定 64 个已预热的满批轮次，以模型经验证后实际提交的 token 为分子。计时覆盖真实刷新与状态写回，排除加载、建图、预填充和预热。该受控测速忽略 EOS。

## 在 PRO 6000 上复跑

将此目录与前序部署源放在同一父目录。前序依赖包括 `pro6000_gdn_f_capacity`、`pro6000_vllm_gdn_six`、`pro6000_vllm_gdn_target_split`、`pro6000_vllm_lq_gdn_32k`、`pro6000_vllm_lq_fast_f_stage0`、`pro6000_vllm_lq_fast_f` 和 `pro6000_vllm_lq`。启动脚本使用既有 vLLM 0.30.0、TileLang 0.1.12 环境及同卡锁。

```bash
task=deployment_variants/20261207/pro6000_batch64
run="$PWD/run/pro6000_batch64_20261207"
bash "$task/launch.sh" "$run"
python3 -B "$task/summarize.py" "$run"
```

再次执行启动命令会独立复核既有已通过收据并补齐尚未执行的点。明确诊断并修复后，可传 `--retry-failed` 补跑失败点。退出码、实际运行命令、模型和内核收据、逐请求输出计数与哈希、计时前后 Graph 和刷新证据均位于 `cases/`。 `index.jsonl` 保留每次尝试与后续复核。
