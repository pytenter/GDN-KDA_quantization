# DraftLatch 与 SVIP · 同题执行开销诊断

[双 RTX 4090 D 正式队列](../draftlatch_single104_20261229_2330/) · [同题时间线报告](timeline/REPORT.zh.md) · [静态图](timeline/timeline.svg) · [交互图源文件](timeline/timeline.html)

下列分析按时间顺序保存。每份报告的进度和建议对应其生成时点。后续只完成小范围诊断，大规模同题对照已暂停，各批次速度分开统计。

|目录|数据范围|主要观察|
|---|---|---|
|[execution](execution/REPORT.zh.md)|旧正式表、P0-C 与 DL20556 的阶段对照|相对 SVIP 的收益变化主要对应每轮耗时比变化，跨机器对照无法确定单一原因。|
|[graph_pair](graph_pair/REPORT.zh.md)|普通 RTX 4090 的 902 条有效记录，含中断前保存的 122 条|完整六路配对覆盖 9B 的 52 条输入和 4B 的 12 条输入。105 与 14 个区间的差异很小。|
|[timeline](timeline/REPORT.zh.md)|本地普通 RTX 4090 物理 GPU 0，两模型各三题，24 条探针和 72 条无探针计时|末枚多判对照在 9B、4B 各增加 0.768 和 0.744 ms/轮，异步版各节省 0.024 和 0.021 ms/轮。仅为短题诊断。|

![共同前缀、相同候选的验证时间线](timeline/timeline.svg)

下载 timeline/timeline.html 后可离线浏览 450 个共同起点。时间线按草稿完成时刻对齐。CPU 等待与 GPU 工作会重叠。末枚加判断仅作同轨迹成本诊断，不改变 single104 选深。

## 复算范围

各子目录保留原独立校验清单和报告。建议在副本中复算，部分脚本会重新生成相同名称的 CSV 或图。Python 3.10+，历史区间另需 NumPy。

```bash
(cd graph_pair && python3 -B decompose.py)
(cd timeline && python3 -B analyze.py && python3 -B figure.py && python3 -B detail.py)
```

历史主表的配对复核按照 [执行分析](execution/REPORT.zh.md) 末节设置 ORR 与 PC，可使用本仓库 [旧主表](../gdn_formal_4090_20261225_135850/GDN_Formal_4090_Results/) 和 [P0-C](../gdn_p0c_hibana_20261226_1132/P0_local_results/) 的脱敏回执。timeline/code 保留独立插桩与核验片段，采集端依赖原私有引擎。公开复算不启动 GPU。
