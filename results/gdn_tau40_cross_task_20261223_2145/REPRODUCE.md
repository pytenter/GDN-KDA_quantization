# TAU40 两轮结果复算

在仓库根目录使用 Python 3.11 或 3.12 与 NumPy 2.x。运行时无需模型、GPU、网络或私有题面。请勿使用 Python 的 -O 选项。

```bash
python3 -B deployment_variants/20261223/gdn_tau40_cross_task_20261223_2145/verify_release.py
```

1. 核对发布目录 SHA256、两轮原始完成收据、设备与协议绑定摘要、题单及分卡队列。每轮检查 2,880 个不同请求和 192 条普通解码，确认两轮原始收据没有重复。
2. 从各自的 `public/packets.csv.gz` 重建首包时间与交付计数，并用请求结束时间计算首包后解码时间。从 `public/rounds.csv.gz` 复核投机轮的宽度、接受数、交付量与判断次数。两个压缩文件只含计数、动作和相对时钟。
3. 独立重算两轮的 24 个折外选择、96 行吞吐、180 行配对收益与区间。每轮种子 446，重采样 10,000 次。复核相对固定深度的比较、题级排序和顺序记录。
4. 在独立临时目录重建两轮对照 CSV、中文汇总和英文 LaTeX 表，逐一比较。PDF 为排版成品，代码检查其文件摘要。重新排版可进入 `output/pdf` 连续执行两次 `pdflatex comparison.tex`。

只核对一轮时，可进入 `first/public` 或 `repeat/public` 执行 `OPENBLAS_NUM_THREADS=1 python3 -B independent.py .`。公开版把仅包含两行权重校验状态的文件改名为 `weights.txt`，同步更新该目录校验清单。原始完成收据中的文件均保留原内容。

原始逐 token 比较由授权机在计时完成后执行。公开复核能独立检查摘要、计数、时钟和统计，无法从哈希还原原始文本或重新运行逐 token 检查。两个 public 目录中的恢复命令仅适用于原私有环境。另见[部署前提](../../deployment_variants/20261223/gdn_tau40_cross_task_20261223_2145/)。
