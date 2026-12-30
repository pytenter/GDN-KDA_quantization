# DraftLatch P0 · 9B 和 4B 双卡补测

[中文报告](DraftLatch_P0_Results/REPORT.zh.md) · [脱敏结果包](DraftLatch_P0_Results.zip) · [实验代码](../../deployment_variants/20261229/draftlatch_p0_20261229_183729/) · [LaTeX 表](DraftLatch_P0_Results/tables.tex) · [验收摘要](acceptance.json)

本轮复用 SPEED-Bench 高熵 open_books 冻结题单，每档 32 题。9B 用物理 GPU 0，4B 用物理 GPU 1，各为普通 RTX 4090、TP1、batch 1。主测自然 EOS，最多 4,096 枚。各方法同题同卡，各计时一次。解码速率为首包之后的交付总量除以解码总秒数。相对收益先按原题组计算，再取两组比值的等权几何平均。每个模型只使用一张物理卡。

| 模型与输入 | Fixed | K15 | single104 | jointOLS | joint1 | K15 相对 Fixed | joint1 相对 single104，逐项 95% 区间 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9B 8K | 92.619 | 107.999 | 108.143 | 108.026 | 108.155 | +16.549% | +0.011% [+0.003%, +0.019%] |
| 9B 32K | 102.946 | 118.082 | 118.259 | 118.048 | 118.282 | +14.637% | +0.019% [+0.008%, +0.031%] |
| 4B 8K | 173.450 | 204.823 | 205.461 | 205.295 | 205.790 | +18.326% | +0.145% [+0.019%, +0.399%] |
| 4B 32K | 169.082 | 198.699 | 198.961 | 198.576 | 199.203 | +17.468% | +0.120% [+0.026%, +0.261%] |

前五列速度单位为 tok/s。Fixed 按行使用开发集冻结的 5、4、5、5 枚。K15 允许自适应提议最多 15 枚。四组中 K15 和 single104 每组均有 32/32 条选深及交付轨迹相同。joint1 将单目标的特征与预测合图，保留主机读回。该批没有同期 SVIP。合图的增益很小，逐项区间不能衡量同题复测波动。

## 实测范围和限制

| 阶段 | 9B | 4B | 合计 |
|---|---:|---:|---:|
| 资格 | 132 | 132 | 264 |
| 自然生成主测 | 1,088 | 1,088 | 2,176 |
| 固定轨迹成本 | 528 | 528 | 1,056 |
| 插桩 | 64 | 64 | 128 |
| 全部 | 1,812 | 1,812 | 3,624 |

从本批启动至验收约 9 小时 42 分钟。服务器私有核验通过，主测 128 条 AR 与 2,048 条投机，各阶段合计 3,456 次投机匹配。最初单卡试运行未并入。资格和插桩单列。GPU 1 允许与低负载进程共存，采样推算约有 36 条请求与外部活动时段重叠，其中资格 1 条、主测 11 条、成本 24 条。详见 [标记的请求编号](acceptance.json) 和 [准入规则](../../deployment_variants/20261229/draftlatch_p0_20261229_183729/)。这些记录全部保留。时间重叠不能确定具体的干扰量，4B 的细微时间差需谨慎解读。

- [绝对速度与选深](DraftLatch_P0_Results/rates.csv) · [分卡及题组](DraftLatch_P0_Results/per_gpu.csv) · [选深轨迹](DraftLatch_P0_Results/trajectory.csv) · [固定轨迹增量成本](DraftLatch_P0_Results/stages.csv)
- [原始 64 项配对比较](DraftLatch_P0_Results/paired.csv) 包含分层按题 bootstrap 50,000 次、seed 446 的逐项和校正区间。[24 项补充比较](joint_comparison.csv) 沿用同批逐题计时和重采样序列，给出逐项区间，未修改原结果包。
- [逐请求](DraftLatch_P0_Results/requests.csv) · [逐轮统计](DraftLatch_P0_Results/rounds.csv.gz) · [配置与版本](DraftLatch_P0_Results/run_info.json) · [冻结队列](../../deployment_variants/20261229/draftlatch_p0_20261229_183729/engine/plan.csv)

## 复算

在本目录运行以下命令。Python 3.10+ 和 NumPy 即可。服务端使用 NumPy 2.3.5。

```bash
shasum -a 256 -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B verify_public.py
```

[只读复算脚本](verify_public.py) 校验结果包与解包文件、协议摘要、代码清单、逐请求与逐轮计数、配对表、中文报告及 LaTeX。原件通过 SHA-256 精确校验。跨环境复算另要求数值差小于 1e-9 且三位小数一致，报告及论文表逐字节相同。公开复算只能复核脱敏字段，原始 token 和图执行检查由服务器私有审计完成。[复核记录](verification.txt)

结果包 SHA-256 为 `31d10a522c8c6592a8aa5757944c37e0f113cf99cadac79fbc571b3136d91f3d`。
