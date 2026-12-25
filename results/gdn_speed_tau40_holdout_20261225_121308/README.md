# Qwen3.5-9B 和 4B · SPEED-Bench 高熵独立留出实验

[中文完整报告](REPORT.zh.md) · [八方法主表](SPEED_TAU40_Results/REPORT.md) · [运行代码与实验设置](../../deployment_variants/20261225/gdn_speed_tau40_holdout_20261225_121308/)

两张 RTX 4090 在 8K、32K 各测 32 道高熵 `open_books` 题。两模型用相同题目和分卡，每个组合测一次。正式结果共 1,024 条，含 128 条本轮 AR 和 896 条投机。服务器已逐 token 核对全部投机输出，输入、长度和停止原因均匹配。192 条资格请求与预热均排除。

| 模型 | 输入 | 开发集固定深度 | Fixed tok/s | TAU40 tok/s | 同卡解码收益 | 校正后 98.75% 区间 |
|---|---|---:|---:|---:|---:|---:|
| 9B | 8K | 5 | 92.754 | 107.901 | +16.271% | [+14.749%, +17.789%] |
| 9B | 32K | 4 | 103.005 | 118.002 | +14.492% | [+10.999%, +18.178%] |
| 4B | 8K | 5 | 174.500 | 204.631 | +17.442% | [+15.435%, +19.426%] |
| 4B | 32K | 5 | 169.024 | 197.983 | +17.081% | [+15.092%, +19.321%] |

绝对吞吐按两卡总交付量除以总用时计算。增益在各卡相同题组内求吞吐比，再对两卡取等权几何平均。按卡和输入长度四分位分层，整题配对重采样 50,000 次，种子 446。四个主要比较用 Bonferroni 校正。留出范围限于已核验的项目历史曝光记录，无法排除预训练重叠。单次计时无法分离同题重复运行的波动。

## 公开数据

- [运行配置](SPEED_TAU40_Results/design.json)、[固定深度开发记录](SPEED_TAU40_Results/fixed_dev.csv)、[完整队列](SPEED_TAU40_Results/jobs.csv) 与 [逐请求计时](SPEED_TAU40_Results/requests.csv)。
- [吞吐](SPEED_TAU40_Results/rates.csv)、[各卡结果](SPEED_TAU40_Results/cards.csv)、[收益与区间](SPEED_TAU40_Results/effects.csv) 和 [轮次分解](SPEED_TAU40_Results/mechanism.csv)。
- [流式包计数与时钟](SPEED_TAU40_Results/packets.csv.gz) 和 [逐轮计数与时钟](SPEED_TAU40_Results/rounds.csv.gz) 可复核时间、实际交付量与动作统计。原始文本、token ID、模型和服务日志留在授权环境。公开复算能核对输出一致性标记，逐 token 重验需要原始私有收据。

## 离线复算

进入本目录，在 Python 3.10+、NumPy 1.22+ 环境运行。macOS 可用 `shasum -a 256 -c CHECKSUMS.sha256` 核对文件。

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c CHECKSUMS.sha256
(cd SPEED_TAU40_Results && sha256sum -c CHECKSUMS.sha256 && python3 -B recompute.py)
python3 -B independent.py SPEED_TAU40_Results
python3 -B supplement.py
sha256sum -c CHECKSUMS.sha256
```

首个脚本用逐轮及流式记录复核统计表并逐字节核对原报告。第二个脚本独立从逐请求记录复算点估计和四个主要区间。最后一个脚本重新生成中文报告。原脱敏包的 13 个文件按原字节收录，避免再次存储压缩包。[摘要和发布说明](provenance.json) 与 [复算回执](verify.txt) 可供核对。
