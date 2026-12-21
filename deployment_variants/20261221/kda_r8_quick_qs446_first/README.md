# Ling-3.0-tiny R8 选深快测

[中文报告](../../../results/kda_r8_quick_qs446_first/REPORT.md) · [44 组实测速度](../../../results/kda_r8_quick_qs446_first/screen/SPEED.md) · [换题复核](../../../results/kda_r8_quick_qs446_first/confirm/summary.md)

在两张 RTX 4090 上按题分工，每张卡 TP1、batch 1。8K 和 32K 每档先选 4 题，每题跑 44 个方法各 1 遍，输出上限 512。排除固定基线和费用探针，按综合解码增益选出 S1a100 和 D。在每档另外 4 道题上与 Native3 对照，跑 2 遍，第二遍倒序，输出上限 1,024。两批均为开发题，遇 EOS 正常结束。

## CPU 复核

在仓库根目录使用 Python 3.11 及以上运行。无需模型、GPU 或网络。

```bash
python3 -B deployment_variants/20261221/kda_r8_quick_qs446_first/verify_public.py
```

程序检查 7 个父版本依赖、实验代码和结果文件摘要，从 P4.1/P4.2 已公开的请求表重建题单和两阶段顺序。随后核对计数、计时分母、入围名单，按卡和长度复算比值，在临时目录重新生成报告。模拟路径测试仅验证控制流程。原始 token 的 A1 逐枚核验在授权机完成，公开校验读取其汇总收据。

## 实现与运行条件

- [plan.py](plan.py) 固定抽题、折和顺序，[variants.json](variants.json) 列出 44 组设置。S 看完指定位置只判断一次，Strict 在决定继续后每多提一枚就重判。折扣只作用于选深，报告按实际时间结算。
- [offline.py](offline.py) 生成折外控制参数和 43 组历史分段时间回放。[public_proxy.py](public_proxy.py) 使用更早的原生分支时钟，单独存放。二者都不能当作本轮自然生成速度。
- [stage.py](stage.py) 从已核验的父部署组装隔离副本。[qs_policy.py](qs_policy.py) 处理单判、逐枚重判、判断费探针和跨轮反馈。D、D0 与固定方法沿用[父实现](../kda_r8_p43_p44_20261221_1515/)。
- [serve_eval.py](serve_eval.py) 核验执行路径和提交，[report.py](report.py) 要求完整配对。私有环境后处理和公开复算脚本位于[结果目录](../../../results/kda_r8_quick_qs446_first/scripts/)。

原运行使用 [f551a5b](https://github.com/pytenter/GDN-KDA_quantization/commit/f551a5bc99e45fb1fe2ac614b3a105ab95852e5c) 的 P4.3/P4.4 私有部署及其同级 P4.1/P4.2 数据、冻结 R8、校准参数和 A1。公开代码、配置、题号与任务清单的 16 个文件逐字节保留。原始清单 [original.sha256](original.sha256) 还记录两份未发布的任务说明文档。公开入口用精简的 [SHA256SUMS](SHA256SUMS)，因此重新执行时请使用全新 ID，避免与原运行清单混用。

## 在已有私有部署中复跑

先配置 NX 指向原私有目录 kda_r8_p43_p44_20261221_1515。若有完整历史诊断，可将 SINGLE_PATHS 指向 single_paths.csv 的绝对路径。使用父环境中的 Python，保持原有设备映射和单卡锁。以下命令在独立会话里执行。

```bash
set -euo pipefail
umask 077
cd deployment_variants/20261221/kda_r8_quick_qs446_first
test -f "${NX:?}/bundle/ready.json"
sha256sum --quiet -c SHA256SUMS
python3 -B checks.py
id=qs446_reproduction
bash run.sh "$NX" "$id" all
```

查看进度用 `bash run.sh "$NX" "$id" status`。中断后先确认原进程已退出，再以同一个复跑 ID 续跑。原始运行标识为 `qs446_first`。复核阶段仅复用了同卡同槽的 Triton 编译缓存，引擎、CUDA Graph 和预热均独立。运行时间包含启动与校验，吞吐分母仅计对应请求窗口。
