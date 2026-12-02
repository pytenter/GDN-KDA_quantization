# 代码统计

统计范围为本次发布的 Git 文件树。每个跟踪路径计一次，物理行含注释、文档字符串和空行。非空行只扣除空白行。补丁、配置、说明文档另计。

| 语言 | 文件数 | 物理行 | 非空行 |
|---|---:|---:|---:|
| Python（含 Triton 内核） | 110 | 14,306 | 12,954 |
| Shell | 15 | 276 | 275 |
| CUDA C++ | 1 | 33 | 31 |
| C++ | 1 | 28 | 28 |
| **合计** | 127 | 14,643 | 13,288 |

## 按用途

| 代码位置 | 文件数 | 物理行 | 非空行 |
|---|---:|---:|---:|
| 根目录 · 写回、校准、回放、运行和评分 | 40 | 4,148 | 3,788 |
| GDN / KDA CUDA Graph | 8 | 1,361 | 1,217 |
| 解码加速 A/B 候选与验证 | 15 | 1,783 | 1,614 |
| KDA Canonical60 与租用节点工具 | 19 | 1,941 | 1,766 |
| 多机调度、硬件适配与采样器 | 26 | 2,815 | 2,555 |
| 运行目录中的维护源码、诊断与回归工具 | 18 | 2,522 | 2,283 |
| 公开部署模板工具 | 1 | 73 | 65 |

补丁共 13 份、1,069 行补丁文本。其中 6 份用于实验实现和候选构建，7 份保留服务器间的调度版本差异。

总数包含可由补丁再生的 GDN 图模式入口（1 个文件、228 行），以及发布时加入的站点模板工具（1 个文件、73 行）。扣除这两项，实验维护与诊断源码为 **125 个文件、14,342 行**。按所有发布源码的字节内容去重，共 126 份不同内容。

## 本次核验

- 全部 Python 文件通过编译语法检查，全部 Shell 文件通过 bash -n，配置 JSON 均能解析。
- 在临时目录使用发布的三份文件 check.py、mixed.py、study.py 和 PyTorch 2.9.1+cu128 执行 CPU 校验。GDN 通过 24 组编解码对照与 15 个实存字节检查项，KDA 通过 24 组与 10 项。
- 与实机快照逐字节比对了 GDN 和 KDA 两个正式 Triton 内核。已用公开补丁重新生成完整的 GDN CUDA Graph 入口和四个 A/B 候选，匹配原文件。
- 原站点参数在临时目录还原后的 139 份实验源码和补丁与归档 SHA-256 一致。7 份调度差异补丁能从底本逐字节重建对应节点脚本。

权重、校准张量、逐题输入与作答、标准答案和运行日志均留在实验存储。这里的 CPU 校验覆盖写回实现，模型准确率和 GPU 吞吐应以对应正式作答与计时记录为准。

## 复算

从仓库根目录运行。

```bash
python3 - <<'PY'
from pathlib import Path
from subprocess import check_output
files = [Path(s.decode()) for s in check_output(["git", "ls-files", "-z"]).split(b"\0") if s]
for ext in (".py", ".sh", ".cu", ".cpp", ".patch"):
    group = [p for p in files if p.suffix == ext]
    lines = [line for p in group for line in p.read_bytes().splitlines()]
    print(ext, len(group), len(lines), sum(bool(line.strip()) for line in lines))
PY
```

## 逐文件

| 路径 | 物理行 | 非空行 |
|---|---:|---:|
| [capture.py](capture.py) | 96 | 87 |
| [check.py](check.py) | 90 | 82 |
| [close_panel.sh](close_panel.sh) | 10 | 10 |
| [decode_ab/banks.py](decode_ab/banks.py) | 64 | 55 |
| [decode_ab/benchmark.py](decode_ab/benchmark.py) | 384 | 348 |
| [decode_ab/build.py](decode_ab/build.py) | 38 | 33 |
| [decode_ab/fold.py](decode_ab/fold.py) | 93 | 82 |
| [decode_ab/long_followup.py](decode_ab/long_followup.py) | 189 | 169 |
| [decode_ab/long_prefix.py](decode_ab/long_prefix.py) | 60 | 56 |
| [decode_ab/plot.py](decode_ab/plot.py) | 60 | 53 |
| [decode_ab/preflight.py](decode_ab/preflight.py) | 166 | 154 |
| [decode_ab/report.py](decode_ab/report.py) | 193 | 177 |
| [decode_ab/run_bench.sh](decode_ab/run_bench.sh) | 36 | 36 |
| [decode_ab/select_trials.py](decode_ab/select_trials.py) | 69 | 61 |
| [decode_ab/sr_diagnosis.py](decode_ab/sr_diagnosis.py) | 64 | 60 |
| [decode_ab/task_answer.py](decode_ab/task_answer.py) | 103 | 95 |
| [decode_ab/verify_results.py](decode_ab/verify_results.py) | 130 | 114 |
| [decode_ab/window.py](decode_ab/window.py) | 134 | 121 |
| [endpoint_protocol.py](endpoint_protocol.py) | 77 | 66 |
| [export_masks.py](export_masks.py) | 35 | 33 |
| [fit.py](fit.py) | 134 | 120 |
| [fleet_swap_20261202/dispatch_seed2_slot0.py](fleet_swap_20261202/dispatch_seed2_slot0.py) | 106 | 97 |
| [fleet_swap_20261202/drain.py](fleet_swap_20261202/drain.py) | 159 | 139 |
| [fleet_swap_20261202/gdn_boundary.py](fleet_swap_20261202/gdn_boundary.py) | 94 | 87 |
| [fleet_swap_20261202/gdn_close.py](fleet_swap_20261202/gdn_close.py) | 159 | 148 |
| [fleet_swap_20261202/gdn_return.py](fleet_swap_20261202/gdn_return.py) | 249 | 229 |
| [fleet_swap_20261202/gdn_sampler_4090/build.sh](fleet_swap_20261202/gdn_sampler_4090/build.sh) | 13 | 13 |
| [fleet_swap_20261202/gdn_sampler_4090/compare.py](fleet_swap_20261202/gdn_sampler_4090/compare.py) | 85 | 75 |
| [fleet_swap_20261202/gdn_sampler_4090/install.py](fleet_swap_20261202/gdn_sampler_4090/install.py) | 104 | 93 |
| [fleet_swap_20261202/gdn_sampler_4090/noise.cu](fleet_swap_20261202/gdn_sampler_4090/noise.cu) | 33 | 31 |
| [fleet_swap_20261202/gdn_sampler_4090/qwen_rng.py](fleet_swap_20261202/gdn_sampler_4090/qwen_rng.py) | 71 | 58 |
| [fleet_swap_20261202/host55.py](fleet_swap_20261202/host55.py) | 111 | 101 |
| [fleet_swap_20261202/host55_graph_probe.py](fleet_swap_20261202/host55_graph_probe.py) | 84 | 76 |
| [fleet_swap_20261202/host55_graph_start.py](fleet_swap_20261202/host55_graph_start.py) | 92 | 79 |
| [fleet_swap_20261202/host55_prefill_tiles.py](fleet_swap_20261202/host55_prefill_tiles.py) | 44 | 39 |
| [fleet_swap_20261202/host55_return.py](fleet_swap_20261202/host55_return.py) | 168 | 157 |
| [fleet_swap_20261202/host55_router.py](fleet_swap_20261202/host55_router.py) | 36 | 31 |
| [fleet_swap_20261202/host55_router_check.py](fleet_swap_20261202/host55_router_check.py) | 76 | 69 |
| [fleet_swap_20261202/kda_collect.py](fleet_swap_20261202/kda_collect.py) | 173 | 164 |
| [fleet_swap_20261202/kda_worker.py](fleet_swap_20261202/kda_worker.py) | 68 | 62 |
| [fleet_swap_20261202/origin_recovery.py](fleet_swap_20261202/origin_recovery.py) | 69 | 63 |
| [fleet_swap_20261202/placement.py](fleet_swap_20261202/placement.py) | 74 | 68 |
| [fleet_swap_20261202/prepare.py](fleet_swap_20261202/prepare.py) | 154 | 134 |
| [fleet_swap_20261202/run_slot.py](fleet_swap_20261202/run_slot.py) | 222 | 210 |
| [fleet_swap_20261202/status.py](fleet_swap_20261202/status.py) | 83 | 76 |
| [fleet_swap_20261202/storage.py](fleet_swap_20261202/storage.py) | 208 | 186 |
| [fleet_swap_20261202/weights.py](fleet_swap_20261202/weights.py) | 80 | 70 |
| [gdn_cuda_graph/gdn_graph.py](gdn_cuda_graph/gdn_graph.py) | 269 | 240 |
| [gdn_cuda_graph/gdn_sglang_graph.py](gdn_cuda_graph/gdn_sglang_graph.py) | 228 | 208 |
| [gdn_cuda_graph/observe.py](gdn_cuda_graph/observe.py) | 78 | 70 |
| [gdn_cuda_graph/switch.py](gdn_cuda_graph/switch.py) | 219 | 192 |
| [gdn_fast_state.py](gdn_fast_state.py) | 152 | 140 |
| [gdn_kernel_check.py](gdn_kernel_check.py) | 61 | 57 |
| [gdn_real_audit.py](gdn_real_audit.py) | 117 | 111 |
| [gdn_sglang.py](gdn_sglang.py) | 264 | 244 |
| [gdn_sglang.sh](gdn_sglang.sh) | 20 | 20 |
| [gdn_sglang_panel.sh](gdn_sglang_panel.sh) | 18 | 18 |
| [gdn_sglang_summary.py](gdn_sglang_summary.py) | 69 | 65 |
| [gdn_speed_fixture.py](gdn_speed_fixture.py) | 102 | 89 |
| [generate.py](generate.py) | 141 | 128 |
| [historical_panel.sh](historical_panel.sh) | 17 | 17 |
| [kda_176k.py](kda_176k.py) | 199 | 180 |
| [kda_canonical60/canon_panel.py](kda_canonical60/canon_panel.py) | 140 | 102 |
| [kda_canonical60/collect.py](kda_canonical60/collect.py) | 175 | 159 |
| [kda_canonical60/prepare.py](kda_canonical60/prepare.py) | 123 | 116 |
| [kda_canonical60/serve.py](kda_canonical60/serve.py) | 97 | 90 |
| [kda_canonical60/worker.py](kda_canonical60/worker.py) | 69 | 64 |
| [kda_cuda_graph/graph_run.py](kda_cuda_graph/graph_run.py) | 154 | 141 |
| [kda_cuda_graph/observe.py](kda_cuda_graph/observe.py) | 87 | 79 |
| [kda_cuda_graph/runtime.py](kda_cuda_graph/runtime.py) | 136 | 118 |
| [kda_cuda_graph/switch.py](kda_cuda_graph/switch.py) | 190 | 169 |
| [kda_fast_state.py](kda_fast_state.py) | 193 | 178 |
| [kda_fused.sh](kda_fused.sh) | 27 | 27 |
| [kda_fused_audit.py](kda_fused_audit.py) | 201 | 183 |
| [kda_fused_run.py](kda_fused_run.py) | 115 | 103 |
| [kda_handover.py](kda_handover.py) | 106 | 91 |
| [kda_kernel_check.py](kda_kernel_check.py) | 119 | 104 |
| [kda_rental/compiler.sh](kda_rental/compiler.sh) | 12 | 12 |
| [kda_rental/deployment.py](kda_rental/deployment.py) | 125 | 116 |
| [kda_rental/fleet_health.py](kda_rental/fleet_health.py) | 153 | 141 |
| [kda_rental/graph_admission.py](kda_rental/graph_admission.py) | 47 | 45 |
| [kda_rental/hardware_summary.py](kda_rental/hardware_summary.py) | 46 | 42 |
| [kda_rental/pack_runtime.sh](kda_rental/pack_runtime.sh) | 13 | 13 |
| [kda_rental/prefill_probe.py](kda_rental/prefill_probe.py) | 131 | 123 |
| [kda_rental/probe.sh](kda_rental/probe.sh) | 24 | 24 |
| [kda_rental/results.py](kda_rental/results.py) | 273 | 256 |
| [kda_rental/runtime_files.py](kda_rental/runtime_files.py) | 156 | 142 |
| [kda_rental/send_base_parts.sh](kda_rental/send_base_parts.sh) | 12 | 12 |
| [kda_rental/send_model.sh](kda_rental/send_model.sh) | 5 | 5 |
| [kda_rental/send_runtime.sh](kda_rental/send_runtime.sh) | 8 | 8 |
| [kda_rental/shards.py](kda_rental/shards.py) | 332 | 296 |
| [kda_token_layer.py](kda_token_layer.py) | 149 | 141 |
| [ling_bench.py](ling_bench.py) | 199 | 190 |
| [manifest.py](manifest.py) | 43 | 40 |
| [mechanism.py](mechanism.py) | 158 | 131 |
| [mixed.py](mixed.py) | 122 | 99 |
| [models.py](models.py) | 209 | 194 |
| [offline.py](offline.py) | 93 | 84 |
| [paired_readouts.py](paired_readouts.py) | 58 | 56 |
| [plans.py](plans.py) | 76 | 62 |
| [qualify.py](qualify.py) | 108 | 102 |
| [replay.py](replay.py) | 118 | 112 |
| [report_zh.py](report_zh.py) | 98 | 94 |
| [run.sh](run.sh) | 39 | 39 |
| [run/gdn_sglang/continuation_20261129/continue_formal.py](run/gdn_sglang/continuation_20261129/continue_formal.py) | 147 | 128 |
| [run/gdn_sglang/incidents/20261129_q10_s1_H_row_c_16/continue.sh](run/gdn_sglang/incidents/20261129_q10_s1_H_row_c_16/continue.sh) | 22 | 21 |
| [run/gdn_sglang/incidents/20261129_q10_s1_H_row_c_16/diagnostic/gdn_sglang.py](run/gdn_sglang/incidents/20261129_q10_s1_H_row_c_16/diagnostic/gdn_sglang.py) | 98 | 88 |
| [run/gdn_sglang/overflow_reference_20261129/gdn_sglang.py](run/gdn_sglang/overflow_reference_20261129/gdn_sglang.py) | 317 | 285 |
| [run/gdn_sglang/overflow_reference_20261129/handover.py](run/gdn_sglang/overflow_reference_20261129/handover.py) | 89 | 81 |
| [run/gdn_sglang/overflow_reference_20261129/plot_column.py](run/gdn_sglang/overflow_reference_20261129/plot_column.py) | 69 | 63 |
| [run/gdn_sglang/overflow_reference_20261129/reference.py](run/gdn_sglang/overflow_reference_20261129/reference.py) | 340 | 303 |
| [run/gdn_sglang/overflow_reference_20261129_followup/gdn_sglang.py](run/gdn_sglang/overflow_reference_20261129_followup/gdn_sglang.py) | 346 | 314 |
| [run/gdn_sglang/overflow_reference_20261129_followup/handover.py](run/gdn_sglang/overflow_reference_20261129_followup/handover.py) | 89 | 81 |
| [run/gdn_sglang/overflow_reference_20261129_followup/plot_column.py](run/gdn_sglang/overflow_reference_20261129_followup/plot_column.py) | 69 | 63 |
| [run/gdn_sglang/overflow_reference_20261129_followup/reference.py](run/gdn_sglang/overflow_reference_20261129_followup/reference.py) | 340 | 303 |
| [run/gdn_sglang/overflow_reference_20261129_followup/rounding_detail.py](run/gdn_sglang/overflow_reference_20261129_followup/rounding_detail.py) | 54 | 48 |
| [run/gdn_sglang/overflow_reference_20261129_followup/verify.py](run/gdn_sglang/overflow_reference_20261129_followup/verify.py) | 76 | 67 |
| [run/health_monitor_3h_20261129T1203Z/check_once.py](run/health_monitor_3h_20261129T1203Z/check_once.py) | 87 | 78 |
| [run/health_monitor_3h_20261129T1203Z/monitor.py](run/health_monitor_3h_20261129T1203Z/monitor.py) | 212 | 193 |
| [run/kda_fused/qualification/ir/order_probe.cpp](run/kda_fused/qualification/ir/order_probe.cpp) | 28 | 28 |
| [run/kda_fused/qualification/preflight/all_methods.py](run/kda_fused/qualification/preflight/all_methods.py) | 70 | 70 |
| [run/kda_fused/qualification/preflight/residency_check.py](run/kda_fused/qualification/preflight/residency_check.py) | 69 | 69 |
| [score.py](score.py) | 63 | 61 |
| [seal.py](seal.py) | 23 | 23 |
| [study.py](study.py) | 59 | 50 |
| [summarize.py](summarize.py) | 170 | 157 |
| [tools/render_site.py](tools/render_site.py) | 73 | 65 |
