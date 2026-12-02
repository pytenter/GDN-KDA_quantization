# 原 RTX 4090 上的 GDN CUDA Graph

Qwen3.5-9B 的 SGLang 实验保留原有 8 个配置、采样器和正式题目队列。SGLang 捕获 batch size 1 的完整 decode forward。每道题有自己的图。真实 prefill 末态写入本次图使用的缓冲，在每一步重放时调用原来的 GDN kernel。每个递推层有一个 GPU 计数器，正式结果归档前会核对 24 个计数器与实际重放次数。

同卡验证使用两个留出文档。每个位置比较完整 logits 的 SHA-256 和用原采样器抽取的 token，在 prefill 末尾、第 1 步、第 16 步和最后一步核对每层的持久状态。速度测试使用相同输入和固定的后续 token，先预热 8 步，再计时 48 步。另有每个配置 12 个 token 的自由生成对照。正式题目的 `elapsed_seconds` 从建图前开始，包含 prefill。

## 复现

在原服务器的实验根目录运行。入口由冻结的 eager 文件生成。

```bash
cd /srv/recurrent-assets/experiments/GDN_KDA_HADAMARD_MIXED_WRITEBACK_20261128
sha256sum gdn_sglang.py
patch --batch -s -o gdn_cuda_graph/gdn_sglang_graph.py gdn_sglang.py < gdn_cuda_graph/entry.patch
python3 -Bu gdn_cuda_graph/switch.py
```

原实验机上 eager 入口的 SHA-256 为 `f0d7dd8a27346a84bc75ef8aa7a370df3c7e03fa191e351ae170be9aae675156`。公开模板与配套补丁使用同一套示例站点参数。已有控制进程时，可用下面的命令查看接管状态和实测记录。

```bash
python3 -B gdn_cuda_graph/observe.py
```

GDN 的资格记录在实验机的 `run/gdn_cuda_graph/qualification`。其中 `replay.json` 保存逐位置对照，`speed.json` 保存同卡开关图的计时，`smoke.json` 关联自由生成的原始结果文件。正式记录继续进入 `run/gdn_sglang/endpoints/formal`，每条记录的 `runtime.backend_id` 标明实际后端。
