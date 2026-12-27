# Qwen3.5 双卡任务质量复测 · 2,048 token

[实验结果](../../../results/gdn_quality_dual2048_20261226_2229/) · [验收与复算](verify_release.py) · [私有环境运行说明](code/README.md)

本轮基于 [P0-C 部署 7627b31](https://github.com/pytenter/GDN-KDA_quantization/tree/7627b313068bf1ca9ef1d60461238eaf2c0cf191/deployment_variants/20261226/gdn_p0c_hibana_20261226_1132)，两张 RTX 4090 各自 TP1、batch 1。GPU 0 跑 9B，GPU 1 跑 4B。每模型使用同卡 A0、A1、Fixed 和 TAU40，各测 GSM8K 1,319 题与 HumanEval 164 题。正式输出上限 2,048，旧批次计时与输出均未合并。

## 在公开仓库复算

在仓库根目录执行以下命令，使用 Python 3.11 和 NumPy 2.3.5 即可。

```bash
set -eu
venv=$(mktemp -d)
python3.11 -m venv "$venv"
"$venv/bin/python" -m pip install numpy==2.3.5
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$venv/bin/python" -B deployment_variants/20261226/gdn_quality_dual2048_20261226_2229/verify_release.py
```

复算入口先核验发布清单、原版程序和两个压缩包，再从逐题脱敏结果独立复算 16 个汇总格、4 个配对比较、中文报告及 A0/A1 差异清单。公开复算使用已记录的判分与摘要。原始 token 逐项核验和容器内重判需要私有运行区。

## 实验代码

- [双卡协调器](code/launch.py)、[资源检查](code/gpu_guard.py)、[实际生成](code/generate.py) 与 [工作进程](code/worker.sh) 负责显卡绑定、分支恢复、资格检查和输出。
- [输入与调度](code/inputs.py)、[冻结设置](code/design.py) 与 [原始审计](code/audit.py) 约束样本、模型、方法、图宽度、终止和状态。
- [评分](code/score.py) 调用 [隔离评测器](code/evaluator.py)。HumanEval 须先用受信任的 Python 3.11 容器核验 164 个官方参考解，禁止在宿主直接执行候选。此次使用禁网、无宿主挂载、只读根目录的 Podman 容器。
- [补充原始复核](../../../results/gdn_quality_dual2048_20261226_2229/delivered/review_raw.py) 仅在本次授权的私有 RUN 及配套运行记录上使用。

## 完整推理的私有依赖

此目录的 CHECKSUMS.sha256 核对公开版本。[原始清单](code/CHECKSUMS.sha256) 保留运行时的原始摘要。公开代码不包含原任务书、GSM8K 题面文件或 HumanEval 题面及测试文件。私有复跑需在独立副本中从原实验包恢复这三项并通过原清单验证，随后按 [原运行说明](code/README.md) 准备已授权的 P0-C、模型和运行环境。不要将原始回执、输入、模型输出或登录文件加入仓库。
