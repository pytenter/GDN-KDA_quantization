# Qwen3.5-9B 原生 MTP 的自适应调度实验

[Utility-v3 首轮核心题](../../results/gdn_mtp_utility_v3/README.md) · [Utility-v4 正式确认](../../results/gdn_mtp_target_feedback_v4/README.md) · [V3 代码](gdn_mtp_utility_v3/README.md) · [V4 代码](gdn_mtp_target_feedback_v4/README.md)

## 无 GPU 复核

在仓库根目录用 Python 3.10 或更高版本运行。只需标准库，不下载模型或测试文本。

```bash
python3 -B deployment_variants/20261215/verify.py --table
```

该命令核验文件及源码摘要、题目 ID、输入哈希、设备交叉、停止原因、重复数、吞吐和全样本配对差值。4,720 行中有 320 条从 V3 开发集复用，共 4,400 份不同的请求记录。V4 测试的 16 个输入后来也用于 V3 核心题首轮，两组并非独立复现实验。

每个分组按首个非空流式包之后的总输出 token 除以总解码秒数计算，端到端列使用完整输出和整题秒数。输入与输出使用小端 32 位无符号整数序列的 SHA-256。公开版包含输入标识、长度、计时、哈希和验证记录摘要，GPU 使用编号 0、1。原始提示、生成内容、模型及拟合权重、逐轮完整张量、原始日志和主机信息留在私有归档。公开文件可独立复算汇总，不能从哈希还原文本或独立重建 CUDA trace。

## 复用代码

原仓库底本为 `d436fe5e97be0e1954b917563e03ba2a9465f975`。使用各目录的 `sources.json` 从仓库已有文件和本轮新增文件组装独立的源码树。脚本只创建新目录，不启动实验。清单同时列出运行时和公开版哈希，公开脚本对本机解释器、CUDA 路径、设备绑定和锁目录做了参数化。

```bash
python3 -B deployment_variants/20261215/assemble.py v3 "${RUN3:?}/src"
python3 -B deployment_variants/20261215/assemble.py v4 "${RUN4:?}/src"
```

RUN3、RUN4 需预先设为独立实验目录的绝对路径。完整复跑依赖原始输入和历史归档。硬件为两张普通 RTX 4090，每张卡独立 TP1、batch 1。Qwen3.5-9B 与内置 MTP、BF16 权重及 KV、FP32 递归状态、32 槽 ReplaySSM，投机验证和草稿延伸都使用全历史 32 路分组 Split-KV。SGLang 0.5.19、PyTorch 2.9.1+cu128、CUDA 12.8、Triton 3.5.1。贪心、关闭思考、seed 1、自然 EOS 或 4,096 枚上限。实际版本、模型 revision 及运行参数以各面板的 manifest.json 为准。

在 Linux 设置 GDN_BENCH_PYTHON、CUDA_HOME、GDN_ANALYSIS_PATH，保留原始 SGLang 运行时覆盖。GDN_LOCK_DIR 应由同机所有相关作业共用。启动前核实目标 GPU 空闲。使用同一台机器的其他任务时应按物理 UUID 隔离。未在本次发布中启动新的 GPU 测试。
