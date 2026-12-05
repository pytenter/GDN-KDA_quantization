# Ling-3.0-tiny 草稿 KV 预算消融

在同一张 RTX 4090 上复测固定的 16 条 SPEED-Bench v1.1 32K low-entropy 提示。三种策略各使用 2,048、4,096 和 8,192 个草稿可读历史位置。目标统一使用原版 LeapQuant rank-4 INT8 W16、完整验证历史与 CUDA Graph。每个新引擎保持标准草稿 prefill 和单请求 TP1。两批各 8 条提示，第二批反转九组的配置顺序。

## 复现

将本目录复制到一个独立的 Linux 运行目录。使用已经有原始 LeapQuant NEXTN/RIFT 部署及 D 组参考清单的环境。原 release 的校验清单 SHA-256 为 `76fbcc0696fbf7fc7aeb5f1ae66f1f91d6c6e447a96c1aff143b23a64bfb7aa8`。使用 SGLang 0.5.19、PyTorch 2.9.1+cu128 和匹配的 CUDA 12.8 工具链。

```bash
export KDA_DEPLOY_ROOT=/path/to/admitted-ling-deployment
export KDA_RUNTIME=/path/to/sglang-environment
export KDA_SGLANG_SOURCE=/path/to/sglang/python
export RECURRENT_STUDY_ASSETS=/path/to/shared-deployment-assets
export CUDA_HOME=/path/to/cuda-12.8
export CC=/path/to/c-compiler
export CXX=/path/to/cxx-compiler
export SPEED_GPU='<physical RTX 4090 UUID>'
export SPEED_PROMPT_ARCHIVE=/path/to/historical-speedbench/prompts.jsonl
bash drive.sh
```

`SPEED_PROMPT_ARCHIVE` 提供历史 16 条提示及预热提示。输入转换沿用原 Ling 模板，由 `fixed_prompts.json` 锁定题号、长度和 token 哈希。脚本会先核验实际读取索引、刷新来源、已接受前缀的状态提交和解码图，再启动正式计时。GPU 锁与原部署共用。

运行结束后，在该实验目录提取收据并复算。以下命令生成本地分析文件，收据含输出 token，保留在实验存储。

```bash
python3 extract.py . > receipts.json
python3 collect.py
python3 report.py
```

[公开结果](../../../results/kda_draft_budget_ablation/README.md)包含逐请求计时、配对、模型与代码指纹，以及独立刷新诊断。发布版只将启动脚本中的站点路径和设备标识改为环境变量。公开计时和配对也可用对应目录的 `recompute.py` 核对，无需加载模型。
