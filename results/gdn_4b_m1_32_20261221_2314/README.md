# Qwen3.5-4B 自适应 MTP 的 32 题复核

[中文报告](REPORT.md) · [离线交互报告](REPORT.html) · [复现方法](REPRODUCE.md) · [部署与验证代码](../../deployment_variants/20261221/gdn_4b_m1_32_20261221_2314/) · [异常与重试](ANOMALIES.md)

原价 M1 在 32 道题中有 31 道的解码吞吐高于 SVIP。首包后纯解码的综合收益为 **+5.709%**，包含预填充的端到端收益为 **+4.868%**。下表列出最多生成 4,096 枚、自然停止时的结果。

| 输入 | M1 解码 tok/s | SVIP 解码 tok/s | 四档折外固定 tok/s | M1 对 SVIP | M1 对四档折外固定 |
|---|---:|---:|---:|---:|---:|
| 8K | 237.599 | 223.606 | 202.015 | +6.250% | +17.602% |
| 32K | 229.406 | 218.131 | 202.447 | +5.171% | +13.213% |
| 综合 | 232.713 | 220.354 | 202.269 | +5.709% | +15.387% |

绝对吞吐按总交付量除以总时间。相对收益先在相同卡号和输入长度内配对，再对速率比取等权几何平均。每个熵组与输入长度只比较预设的四档固定深度。16 个选深结果中有 7 个落在上界，仍需全深度实验才能判断与 1～15 枚固定基线的差距。

## 数据入口

| 内容 | 文件 |
|---|---|
| 32 道开发题与卡内顺序 | [输入摘要](plan/GDN_4B_32_manifest.csv) · [224 条任务](plan/jobs_224.csv) |
| 4B 自然生成 | [逐请求计时](data/4B/requests.csv) · [逐轮计数](data/4B/rounds.csv.gz) · [流式时间戳](data/4B/packets.csv.gz) |
| 正确性 | [同卡 A1 对照](data/4B/equivalence.csv) · [资格检查](data/4B/qualification.csv) · [运行环境](data/4B/environment.json) |
| 4B 统计 | [四窗口吞吐](tables/4B/rates.csv) · [配对胜负](tables/4B/paired.csv) · [折外选择](tables/4B/selection.csv) · [区间](tables/4B/comparisons.csv) |
| 9B 历史对照 | [原记录摘要](data/9B/source.json) · [同口径对比](tables/scale_comparison.csv) |
| 独立复算 | [4B 核验](tables/4B/independent.json) · [9B 核验](tables/9B/independent.json) · [校验和](CHECKSUMS.sha256) |

## 仅使用 CPU 核验

在本目录运行以下命令。Python 环境需包含 NumPy。核验器将重写两份 independent.json。

```bash
shasum -a 256 -c CHECKSUMS.sha256
python3 -B plan/check_plan.py
python3 -B scripts/independent.py 4B 9B
```

只有 4B 使用本轮新计时。9B 的记录来自同题号、同逻辑卡号的 [P1 历史实验](../gdn_mtp_p1_20261218_1557/)。这批题属于已曝光开发集，未评估封存题。
