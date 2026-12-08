# GDN 容量与吞吐配对

沿用同一张 RTX PRO 6000 Blackwell、vLLM 0.30.0、TileLang 0.1.12、Qwen3.5-9B 的 MTP 和目标引导 2,048 历史策略。FP32 使用原生 GDN 验证，LeapQuant 使用共享 W16 检查点版本，两组都使用 16 路分组 split-KV 并保留完整目标历史。两组按 FP32→LeapQuant、LeapQuant→FP32、FP32→LeapQuant 轮换，TP1，计时 64 个满批引擎轮，计入刷新和真实接受后的提交数。

输入从冻结的 `assets/prompts.json` 与 `assets/tokens` 恢复。每个样本核对原始 token 哈希、长度和模板末尾。现有清单包含 256 条不同提示。4K 与 8K 的含义分别是精确 4,096 和 8,192 输入 token。

## 运行

将此目录与以下前序依赖放在同一父目录，使用与前序测速相同的服务器虚拟环境及权重。

- `pro6000_vllm_gdn_six`、`pro6000_vllm_gdn_target_split`
- `pro6000_vllm_lq_gdn_32k`、`pro6000_vllm_lq_fast_f_stage0`
- `pro6000_vllm_lq_fast_f`、`pro6000_vllm_lq`

```bash
base=$PRO6000_ASSETS
CUDA_VISIBLE_DEVICES="" "$base/env/vllm/bin/python" -B case.py --audit-assets --length 4096 --batch 256
CUDA_VISIBLE_DEVICES="" "$base/env/vllm/bin/python" -B case.py --audit-assets --length 8192 --batch 256
bash launch.sh "$PWD/run"
```

仅在原实验退出且 GPU 空闲后运行。启动命令使用同卡锁和独立输出目录，首先检查物理卡 UUID 和计算进程。
已有 `summary.json` 时，可用 `bash launch.sh "$PWD/run" --resume` 重新核验原始收据并从未尝试的配对点继续。

4K 和 8K 均先尝试真实 batch 256。只有 8K 的任一臂遇到有证据的显存或缓存块限制时，才在两臂上配对补测 128。默认池不足时先记录图捕获后的实际空闲块和显存，只有实测能支持扩池才尝试同样大小的自定义池。成功须通过真实满批收据，无预抢占，四次 CUDA Graph 回放每轮，计时区间内确实执行目标引导刷新。固定轮数忽略 EOS。

`summary.json` 保留全部尝试、CUDA 或缓存池失败及其原始路径，以及真实同轮配对。`paired.tsv` 仅包含通过的配对。`capacity_plan.json` 记录实际引擎在分配与最终捕图前完成的显存规划。`capacity_admission.json` 来自已初始化引擎，给出实际可用块与按调度器计算的并发最低需求。若最低需求已超出池，记录本次引擎初始化和退出，避免让 256 个请求进入必然发生抢占的调度。vLLM 的分组描述符共用同一物理缓存，LeapQuant 的 W16 存储也按共享前的实际分配地址去重。物理总显存、配置池和经计时证明可行的并发分别报告。只有三轮都通过才记该点完成。
