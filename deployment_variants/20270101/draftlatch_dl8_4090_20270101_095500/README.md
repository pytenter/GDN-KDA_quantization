# DL8 · 9B 和 4B 的八方法吞吐实验代码

[最终结果](../../../results/draftlatch_dl8_4090_20270101_095500/) · [运行说明](DL8_4090/README.zh.md) · [CPU 复算入口](verify_release.py)

## 在公开归档上复算

在仓库根目录使用 Python 3.10+ 和 NumPy 执行以下命令。归档时使用 NumPy 2.3.5。

```bash
python3 -B deployment_variants/20270101/draftlatch_dl8_4090_20270101_095500/verify_release.py
```

脚本在 CPU 上校验源码、原始结果 ZIP、协议和审计摘要，重建并核对 5,120 条正式请求顺序，从开发集重选四个固定深度。它在临时目录中运行包内的校验器和[独立复算脚本](validation/recheck_dl8.py)，核对解码、端到端吞吐和配对区间。无需联网或加载模型。请保留 Python 断言。

## 实验入口

- [run_all.sh](DL8_4090/run_all.sh) 负责资格、开发选深、留题测速和导出。实际推理依赖私有 r2 部署、项目版 SGLang 0.5.19、模型权重和启动资产。
- [suite.py](DL8_4090/suite.py) 生成队列并在留题前锁定深度。[controller104.py](DL8_4090/controller104.py) 与 [worker.py](DL8_4090/worker.py) 实现控制和请求执行。[report.py](DL8_4090/report.py) 生成统计结果。
- [post.py](validation/post.py) 使用私有回执生成额外审计记录和中文报告。公开数据可核对一致性标志和汇总，逐 token 对齐检查需在持有原始回执的授权环境执行。

## 版本对应关系

[原运行清单](../../../results/draftlatch_dl8_4090_20270101_095500/release/runner.SHA256SUMS) 记录 28 个文件。[公开清单](DL8_4090/SHA256SUMS) 保留 27 个。公开版省略任务提示文件，配置示例中旧批次目录名改为占位符。其余 26 个文件与运行清单逐字节一致，包括执行脚本、控制器和题单摘要。真实配置、输入正文、回答、模型与设备标识未随代码公开。
