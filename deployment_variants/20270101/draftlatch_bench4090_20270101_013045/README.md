# DraftLatch 对 SVIP · 本地双 RTX 4090 三任务测速代码

[留题与初筛结果](../../../results/draftlatch_bench4090_20270101_013045/) · [完整中文报告](../../../results/draftlatch_bench4090_20270101_013045/实测复核.md) · [代码校验](RUNTIME.sha256)

## 先用 CPU 复算

用 Python 3.10 以上和 NumPy，原统计环境为 NumPy 2.3.5。在仓库根目录执行以下命令，无需 GPU、网络或模型。

```bash
python3 -B deployment_variants/20270101/draftlatch_bench4090_20270101_013045/verify_release.py
```

[复核入口](verify_release.py) 校验 ZIP、源码和冻结清单，调用原程序的 CPU 自检，逐行比对 2,124 条测速记录的题目、模型、方法与顺序。随后从脱敏时间和计数复算吞吐、区间及机制统计，并将两条同渲染的角色题绑定重抽。完整回答、逐 token 比对、CUDA Graph 分派和显卡身份检查依赖私有回执。公开检出只验证这些步骤的汇总计数和记录之间的一致性。

## 实际代码与运行边界

- [Bench4090](Bench4090/) 保存实际用于运行的脚本。入口为 [run_all.sh](Bench4090/run_all.sh)，冻结题目元数据与原始版本见 [manifest.csv](Bench4090/panel/manifest.csv) 和 [sources.json](Bench4090/panel/sources.json)。只收录公开来源的定位信息与摘要，不含问题和回答。
- [任务分派](Bench4090/suite.py) 先生成同卡 aligned AR，再按题交错 svip-tuned 与 [single104](Bench4090/controller104.py)。两模型的同题执行顺序相反。参见 [引擎接入](Bench4090/worker.py)、[轨迹检查](Bench4090/tracecheck.py)、[统计](Bench4090/report.py) 及 [原始核验](Bench4090/verify.py)。
- [staging.py](Bench4090/staging.py) 已包含正式运行前的唯一接入修正。[差异](../../../results/draftlatch_bench4090_20270101_013045/staging02.diff) 记录原版到实测版的变化，无需再应用。两条 RoleBench 留题仅差一个前导空白。脚本核对两条原消息摘要、同角色同阶段、逐字符差别、模板渲染和词元一致性，只允许这一对同输入。两条都按原队列计时。
- [实测包清单](RUNTIME.sha256) 与结果 protocol.json 的 package 匹配。原任务指令正文留在本地，公开版 [SHA256SUMS](Bench4090/SHA256SUMS) 相应少一项，其余 25 个条目与实测清单逐字节匹配。仓库内的版本可在 Linux 用 `bash launch.sh check` 进行自检。运行包的原始 ZIP 摘要为 `2cc85137aead8f4670137bc346b867fbf3a9ee856aa1cc97c4019d6d11b7e7b6`。
- 真机复现另需已授权的 r2 私有部署、模型及冻结参数、SpecDec++ 初始化资产、原 SGLang 0.5.19 和本地缓存。按 [运行说明](Bench4090/README.zh.md) 在新私有目录配置 [模板](Bench4090/site.env.example)。不得将公开清单替换到历史运行目录续跑。
