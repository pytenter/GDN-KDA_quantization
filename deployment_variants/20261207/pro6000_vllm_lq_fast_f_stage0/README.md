# GDN F2048 的首阶段候选共享原型

`stage0_adapter.py` 将原型接到现有快版 F 的第一个草稿前向。每个请求的四个打包位置与四个同组查询头组成 16 行。一个 Triton 程序加载该 KV 组的一份 K/V 分块，再用每个位置各自的绝对坐标做因果掩码。其余两个草稿前向沿用已测速的分组路径。2K 预算、刷新规则、完整目标历史、NEXTN 提交和 W16 写回沿用快版 F。

在 GDN batch 32 的四路 split 下，首阶段部分结果的程序网格从 2,048 个缩到 512 个。按 2,048 个位置、256 维 BF16 K/V 推算，三次草稿前向的 K/V 逻辑读取量约从 1.50 降到 0.75 GiB/轮。实际显存流量受缓存、布局和编译影响。

## PRO 6000 复现

在已配置 vLLM 0.30.0、TileLang 0.1.12 和作者 LeapQuant 权重环境的 PRO 6000 上，从仓库根目录运行。

```bash
runner=deployment_variants/20261207/pro6000_vllm_lq_fast_f_stage0/launch.sh
stage0_run="$PWD/run/pro6000_gdn_8k_stage0_20261207"
(
  rc=0
  bash "$runner" "$stage0_run" || rc=$?
  printf '%s\n' "$rc" > "$stage0_run/logs/formal.exit"
  exit "$rc"
)
```

资格检查覆盖 batch 2 和 32 的分组注意力与位置索引、真实 8K 双请求逐轮提交和接受长度，以及 W16 越界后的状态回滚。正式只跑 8,192-token、batch 32 的完整草稿 B、快版 F 和候选共享 F，每组交错计时三次。每次计入 64 个满批引擎轮，记录实提交 token、实回放次数和 W16 路径所用的源码哈希。启动器使用单卡互斥，并复用同目录内已经核验的计时记录。

## 叠加生成期刷新优化

`refresh_one_scan.py` 把每条待刷新请求的分页目标 K 一次读入临时缓冲，复用归一化期间算出的整块 logits。跨近期窗口边界的尾块从缓冲重算，保留原 GEMM 形状和稳定排序。8K 历史的缓冲为 16 MiB。当前实现沿用快 F 的主机刷新调度、首次选块与每 128 个已提交位置的刷新间隔。

完成上面的共享 KV 实验后运行。

```bash
refresh_run="$PWD/run/pro6000_gdn_8k_refresh_20261207"
(
  rc=0
  bash "$runner" "$refresh_run" "$stage0_run" || rc=$?
  printf '%s\n' "$rc" > "$refresh_run/logs/formal.exit"
  exit "$rc"
)
```

该命令先单独核对实卡排序和真实双请求每次生成期选块，再在 batch 32 上交错复测 B、候选共享 F 和候选共享加刷新优化 F。资格检查中的 rank-only 计时独立于整模型计时。

`check_refresh_math.py` 保存了先前的 CPU 公式试验。
