# DraftLatch P0 双 RTX 4090 实验代码

[本轮结果和 CPU 复算](../../../results/draftlatch_p0_20261229_183729/) · [主测及诊断计划](engine/plan.csv) · [实现](engine/dl_runtime.py) · [引擎适配](engine/adapt.py) · [逐轮审计](engine/audit.py)

本批次使用 [8cee6eda](https://github.com/pytenter/GDN-KDA_quantization/tree/8cee6eda6b91598b894d2e509201af7c1daf0707) 对应的实验材料。此处保留最终运行的分卡版本。物理 GPU 0 执行 Qwen3.5-9B，GPU 1 执行 4B。每个模型都跑原有两个题组。各组的 `shard` 仅用于排程和统计。每模型每个输入长度 32 题，主测每方法每题一次。两个模型均使用 TP1、batch 1。

## 代码和现场差异

- [engine](engine/) 保留核验过的 27 个文件和原校验清单。[设计和调度](engine/design.py) 与 [驱动](engine/run.py) 确定实际卡号和样本数。原包任务说明记录的是初始规划，本次采用按模型分卡的修订。复用 P1 中的 9B 开发轨迹，未启动补采。此版本要求已有 P1 或 P0-1 来源。
- [训练脚本](engine/fit.py) 仅生成 refit 对照。冻结头、重拟合头、截断和合图的实际路径见 [dl_runtime.py](engine/dl_runtime.py)。[私有验收](engine/verify.py) 会检查原始收据和部署摘要。[公开复算](../../../results/draftlatch_p0_20261229_183729/verify_public.py) 只用脱敏数据。
- GPU 1 曾有其他计算进程。初始 [cohost.py](engine/cohost.py) 使用预先登记的空闲进程。运行中协调器改为按显存和活动水平准入，原 worker 和已完成的请求保留。首轮交接遇到已占用的锁，后续成功接管。计时、推理、方法、审计和样本顺序保持原样。
- [ops/admission.py](ops/admission.py) 提取了接管后实际使用的准入函数和 CPU 测试。装载前要求 GPU 1 至少有 20 GiB 空闲且利用率不超过 2%，装载后要求至少保留 1 GiB。外部进程的各采样项超过 2% 或未找到相应进程采样行时，等待下一次检查。已进入计时的请求继续完成。一次性进程接管代码和私有绑定不随库分发。原始 `launch.sh` 不自动加载外部协调器。
- [按卡监控](ops/follow_model.py) 和 [GPU 1 重叠检查](ops/observe_4b.py) 在授权环境中使用。后者依据采样时间推算重叠，存在时间对齐误差。所有可能重叠的请求都保留在结果中。

## 本地自检

从此目录运行。需要 Python 3.10+、NumPy 和 Bash。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
(cd engine && shasum -a 256 -c CHECKSUMS.sha256 && python3 -B selftest.py)
python3 -B ops/admission.py
python3 -B ../../../results/draftlatch_p0_20261229_183729/verify_public.py
```

Linux 可将 `shasum -a 256` 换为 `sha256sum`。GPU 复跑另需 [私有依赖](engine/README.md)、本地项目版 SGLang 0.5.19、同摘要题单、模型、冻结参数和原 9B 训练轨迹。原驱动还需 `DL_IDLE_PID`、`DL_IDLE_START` 两个整数，分别为事先授权的空闲进程号和进程启动时钟。两卡独占且无例外时可将两值设为 -1。历史环境、权重、预测头、原始输入输出、日志及用户信息均未分发。
