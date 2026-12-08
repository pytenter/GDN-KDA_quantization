# PRO 6000 · 新版 GDN/KDA 的 LeapQuant 效率对照

基于已核验的 vLLM 0.30.0 batch 128 冻结运行器。使用同一张 RTX PRO 6000 Blackwell Server Edition，TP1，作者 TileLang 内核与 rank-4 INT8 W16。GDN 的 B/F 使用 16 路分组目标验证。KDA 两个 F 使用新版采样行草稿 CUDA Graph 和 GPU 批量目标引导刷新。

## 3A 单层内核

输入为固定 seed 的合成投影张量。GDN 和 KDA 均为 32 头、K/V 维度 128，batch 32、128、256、512。FP32 使用实机部署的 vLLM FLA，LeapQuant 使用相同作者内核源码和 SM120 资源参数。计时边界覆盖门控和读出，LeapQuant 每个 64 步图包含四次 W16 写回。每档五次交错配对，每次计时前重置原状态。输出逐档读出误差、窗口计数和实际张量槽位字节。

## 3B 纯解码与 3C 显存、容量

`audit_3bc.py` 核对已有 72 次 batch 128 的满批计时和哈希，验证 3A 使用相同作者内核源码，再复算实际提交吞吐、显存峰值和 KV 池容量。当前插件将压缩数据存放在原 FP32 大小的槽位，窗口缓冲另行分配。引擎级数字为关闭前缀缓存的实测，压缩数据大小单独列出。

## 3D 离线吞吐

每模型用 128 条实际冻结提示，4K、8K 各半，并发上限 64。输出长度按 `offline_lengths.json` 回放，取自已测的 SPEED-Bench 输出长度，最短统一到 256。请求按相同顺序入队，按输入长度分两批执行。投机组在该批所有请求产生第一枚 token 后开始接受草稿，确保每条请求经过已核验的首选路径。墙钟从第一批提交计到最后一条完成并同步 GPU，包含第二批等待、预填充和退批尾段。每组先用同一队列完整预热，再测三次。主指标为总输出 token 除以整队列墙钟秒数。

短测用 16 条提示和并发上限 8，实际核对 RIFT 刷新、分组验证和草稿图回放。KDA 的 `causal_mla_tail_receipt.patch` 处理实际验证位置少于四个时的记录数组尺寸。计数与注意力更新路径照常工作。

## 复现

```bash
run=./run
out="$run/pro6000_leapquant_metrics_repro"
mkdir -p "$out/source"
cp -a "$run/pro6000_batch128_20261207/source/." "$out/source/"
cp -a deployment_variants/20261207/pro6000_leapquant_metrics "$out/source/"
task="$out/source/pro6000_leapquant_metrics"
patch --batch --fuzz=0 -d "$out/source" -p1 < "$task/causal_mla_tail_receipt.patch"
bash "$task/launch.sh" "$out" layer
bash "$task/launch.sh" "$out" offline --smoke
bash "$task/launch.sh" "$out" offline
python3 "$task/audit_3bc.py" --bench results/pro6000_batch128 \
  --capacity results/pro6000_8k_max_batch --out "$out"
```

[LeapQuant §4.3](https://arxiv.org/html/2609.38166#S4.SS3)
