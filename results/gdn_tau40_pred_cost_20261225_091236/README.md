# TAU40 P1 预测与决策开销

[中文复核报告](P1_review.zh.md) · [原包报告](TAU40_P1_Results/REPORT.zh.md) · [自然生成吞吐](TAU40_P1_Results/throughput.csv) · [配对区间](TAU40_P1_Results/paired.csv) · [固定动作开销](TAU40_P1_Results/cost.csv) · [预测差异区间](auroc_diff.csv)

在相同标签与两折交叉拟合条件下，观察两枚置信度比只看第二枚更能预测前四枚能否全部接受。四个模型与输入档组合的 AUROC 提高 0.028～0.032，Brier 下降 0.021～0.025。F1b-CF 对 F0-CF 的自然解码吞吐变化从 −0.695% 到 −0.020%，四个逐项 95% 区间都跨零。

同一轨迹、候选和深度下省去一次实际判断，每轮节省 1.618～1.774 ms。自然生成中 FULL40 对 NOLOCK40 的吞吐增益为 2.181%～4.998%，包含选深和轮数变化。这两种指标不可相加。

## 计数和范围

双 RTX 4090 分题，TP1、batch 1。SPEED-Bench 已曝光开发题每档 16 题，固定动作计时预先选取每档 8 题。自然输出上限 4,096，开销实验上限 512。全部 32 个阶段检查通过。

| 任务 | 请求数 | 计入测速 |
|---|---:|---|
| 资格检查 | 120 | 否 |
| 强制 15 枚的独立采集 | 64 | 否 |
| 自然生成 | 384 | 是 |
| 固定动作对照 | 544 | 是 |

1,112 条中有 [928 条计时](TAU40_P1_Results/timings.csv)，包括 96 条新 AR、832 条投机。[256 对 READ/LOCK](TAU40_P1_Results/cost_pairs.csv) 已在服务器逐轮核对。公开的逐起点数据仅包含匿名标识、命中标签与预测分数。重新核对生成 token、候选和状态需要私有收据。

## 复算

原脱敏包 SHA-256 为 `30e4a2fd9bf4b873ac83b17e5db8e986e823546fdec9606eddcc013c05c94a1b`。包内 11 个文件按原字节收录在 `TAU40_P1_Results/`。上层额外提供中文报告、AUROC 差值与复算脚本。使用 Python 3.12 与 NumPy 1.26.4 验证。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
shasum -a 256 -c CHECKSUMS.sha256
(cd TAU40_P1_Results && shasum -a 256 -c CHECKSUMS.sha256 && python3 -B recompute.py)
python3 -B verify_supplement.py
```

Linux 也可以使用 `sha256sum -c`。原始文件按字节核验，原包的六表复算规则不变。补充脚本逐项核验标识、样本数及区间。不同平台重算补充 Brier 差值的最大观察误差为 2.78 × 10⁻¹⁷，补充检查的绝对容差为 10⁻¹²。[复算回执](verify.txt)
