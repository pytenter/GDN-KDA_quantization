# 12 月 21 日 · GDN 与 KDA 自适应投机解码

## 12 月 21 日 · Qwen3.5-4B 自适应 MTP 迁移

[中文报告](../../results/gdn_4b_transfer_20261221_2040/REPORT.md) · [双卡吞吐](../../results/gdn_4b_transfer_20261221_2040/T5_adaptive.csv) · [逐题配对](../../results/gdn_4b_transfer_20261221_2040/T7_paired.csv) · [代码与复算](gdn_4b_transfer_20261221_2040/)

双 RTX 4090 共完成 192 次自然生成，168 次投机输出与同卡普通解码逐 token 一致。8 道换题复核中，相对初筛冻结的分组最佳固定深度，直接迁移 9B 的 C5-11 提升 **6.735%**，按 4B 成本重新定价后提升 **5.303%**。两项均为开发集综合解码吞吐增益。

## Ling-3.0-tiny 的 R8 草稿深度实验 · KDA P4.1 与 P4.2

[中文报告](../../results/kda_r8_p41_p42_20261221_0949/REPORT.md) · [实验代码](kda_r8_p41_p42_20261221_0949/) · [运行配置](../../results/kda_r8_p41_p42_20261221_0949/manifest.json) · [核验记录](../../results/kda_r8_p41_p42_20261221_0949/verification.json)

在 32 道已曝光开发题上，C3 相对原生固定 3 枚的综合解码吞吐在主卡下降 1.345%，97.5% 配对区间为 [−1.603%, −1.052%]。复核卡独立测得下降 1.131%。两张卡均使用原 R8。自然结束和输出上限沿用同一协议。两卡结果分别计算。

| 研究问题 | 数据入口 |
|---|---|
| 同前缀下，事后选择深度有多少空间？ | [246 个起点和 15 档实测](../../results/kda_r8_p41_p42_20261221_0949/fixed_times.csv) · [固定深度与 Oracle](../../results/kda_r8_p41_p42_20261221_0949/T2.csv) |
| 自适应控制的开销能否被收益覆盖？ | [控制开销](../../results/kda_r8_p41_p42_20261221_0949/T6.csv) · [第二次判定](../../results/kda_r8_p41_p42_20261221_0949/T3_second_gate.csv) |
| 自然生成是否超过固定 3 枚？ | [各组吞吐](../../results/kda_r8_p41_p42_20261221_0949/T7.csv) · [两项主比较](../../results/kda_r8_p41_p42_20261221_0949/T8.csv) · [逐请求](../../results/kda_r8_p41_p42_20261221_0949/requests.csv) · [逐轮压缩表](../../results/kda_r8_p41_p42_20261221_0949/rounds.csv.gz) |

## 在仓库根目录复算

使用 Python 3.11 及以上和 NumPy，运行下列命令。默认只读取公开数据，无需 GPU、模型或网络。

```bash
python3 -B deployment_variants/20261221/verify_release.py
```

脚本核验 39 份结果的 SHA-256、运行清单中的 30 份源码及依赖的历史表。随后独立复算同前缀固定曲线、Oracle、控制开销和自然生成配对，核对 864 次请求、715,710 轮、108 项区间以及按题重采样 10,000 次的结果。公开材料用摘要核对输出，原始 token、私有训练特征、机器身份和权重留在实验环境。

## 在授权环境准备复跑副本

下面的命令会在仓库外新建目录，按原文件名还原所需的历史 CSV 和代码。若输出目录已存在，准备程序将退出。此命令不启动 GPU。

```bash
umask 077
python3 -B deployment_variants/20261221/verify_release.py --out "$RUN"
```

将 RUN 设为新的私有目录，保留原先的 SOURCE_RUN、FZ、AZ 及模型依赖。进入新目录后按[原实验说明](kda_r8_p41_p42_20261221_0949/README.md)执行预检与运行。公开的 reference.json 只保留基线提交、任务协议摘要和输入文件摘要。

## 后续实验代码

[九组全深度决策与自然生成](kda_r8_p43_p44_20261221_1515/) · [判断费用与单次决策诊断](kda_r8_diagnostics_20261221_1715/)

这两个目录对应同一个冻结版本。运行 `shasum -a 256 -c R8_P43_SOURCES.sha256` 可在本目录核验两套源码。上面的 P4.1 和 P4.2 报告只用于核对历史基线。

## R8 的 44 组选深快测与换题复核

[运行代码与公开复算](kda_r8_quick_qs446_first/) · [中文报告](../../results/kda_r8_quick_qs446_first/REPORT.md) · [44 组速度表](../../results/kda_r8_quick_qs446_first/screen/SPEED.md) · [复核结果](../../results/kda_r8_quick_qs446_first/confirm/summary.md)

两阶段共 400 条自然生成请求。换题后两个入围方案均未稳定超过 Native3。此批数据单独保存，与 P4.1–P4.4 的数字分开统计。
