# KDA P3.3a · 32K 第三枚追加决策

公开范围限于已取回的离线记录。16 题共记录 13,597 轮，去掉 16 个终止轮后有 13,581 个有效轮。124 个共同起点用于固定追加次数的对照。

| 方法 | 追加次数 | 第三枚命中 |
|---|---|---|
| OF1 原策略 | 45 | 28 |
| LC_C0 仅置信度 | 45 | 27 |
| LC_H4 置信度和草稿隐藏向量 | 45 | 18 |

[逐起点决策](decisions.csv) · [起点标签](anchor_labels.csv) · [离线结果](offline.csv) · [折外预测指标](metrics.csv) · [逐折结果](review/prediction_by_fold.csv) · [时序核查](alignment.md) · [核查摘要](verified_oof.json)

表中命中要求从第一枚连续接受到第三枚。offline.csv 中的 free_tps 来自离线拼接，不计入实机自然生成吞吐。rescued 与 lost 只对应 top45 排名变动。完整折外特征和预测文件留在私有环境。

截至 12 月 20 日北京时间 00:08，历史进度记录显示同前缀回放 3,348/13,392，自然生成 128/1,024。未取回完整逐请求 GPU 收据，故这里不发布最终 GPU 排名或重复测量结论。

[公开复算](../../deployment_variants/20261220/README.md) · [本目录校验和](CHECKSUMS.sha256)

[部署源码与依赖](../../deployment_variants/20261219/kda_mtp_p33a_overnight_20261219_2258/README.md)
