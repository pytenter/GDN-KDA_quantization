# Qwen3.5-9B 高熵开发集组件消融

使用 8231a1e 的 R0 私有收据和部署树，独立封存本轮配置。受控变量为停止判断、预测头与价格表。训练侧和开发侧来源与选择规则见 [预注册](PROTOCOL.md) 和 [论文对照](PAPERS.md)。本轮没有访问独立测试题。

[结果和 CPU 复核](../../../results/gdn_mtp_component_selection_20261217_2025/README.md) · [重复率与数值分叉审计](../../../results/gdn_mtp_component_selection_20261217_2025/repetition_audit/AUDIT.md) · [审计代码](repetition_audit/README.md)

`src/` 保存实际运行的七个变更模块和五个关键依赖，逐文件与原运行清单对齐，见 `source_map.json`。部署构建器以私有 R0 源树为输入。`run.sh` 是运行目录模板。传输脚本需设置个人 SSH 配置别名 `GDN_SSH_HOST` 和远端工作目录 `J`，远端通过 `GDN_RUNTIME_ROOT` 指定已有运行时，保持原有 GPU 锁。公开版不含登录信息和运行时。预检的合成成本样本按实际 DV 和 SpecDec++ 的缺省事件设为空。原始预注册和原脚本指纹保留在结果的清单中，公开摘编与模板有独立校验值。

## CPU 复算

在仓库内对应 results 子目录执行以下命令。使用 Python 3.12，数值复算依赖 NumPy，制图另需 Matplotlib。verify_public 在隔离目录按原题复算全部主表单元格，同时验证文件哈希、物理请求、状态摘要、重复动作与原始轮数。

```bash
python3 -B verify_public.py .
python3 -B analysis.py . rebuilt
```

- receipts 中 natural 保存实际请求，rounds 保存每个产生用户输出的投机轮，segments 按轮的首尾两种方式分段。milestones 保存流式边界，包含 AR。跨界时取首次达到或超过指定长度的整包。自然吞吐计时从第一个非空包开始，分母为对应时间总和。
- prefix 保存同前缀计时，coverage 给出每个预定起点是否可达，flags 给出两种方法候选和输出重合情况。主口径为三来源共同到达的前四个位置。先按重复、来源和计划位置、原题分别平均交付量与耗时，再相除。终止轮使用真实交付量。strict_pct 另限制候选与交付的公共部分相同且没有终止符。
- cost 中只有重复 0–2 是无 GPU 事件的正式时间，重复 3 用作诊断。每个控制器固定本来会选择的 k，分别运行整段、分段、空回读、仅设备计算与在线规则，核对候选、交付和状态。固定深度基线无判断，不做五种控制器干预。
- T1、T2、T3 是动作、计价和成本，T4、T5、T6、T7 是同前缀、自然、稳定性、候选。主表百分比均为左项相对右项，读回含显式执行的反馈同步。费用表已计入每档价格。启动、捕图与预热不计。四元重复为总四元组中重复出现的比例，局部连续重复为相邻两段相等且片段长度 4 至 32 的覆盖率。
- 训练标签中的位置是生成当前草稿的目标预测行。原生 MTP 会将输入 token 前移一位，读入第 j 枚草稿、复用该预测行的位置、输出预测第 j+1 枚的隐藏向量。以此隐藏向量预测第 j 枚是否被接受，保留到首拒。第 1 枚没有回读，首次可能停止为 2。只有独立接受头参与反向传播。

## 私有部署重建与恢复

原始根目录名以组件选型 ID 结尾。私有文件、GPU 标识、训练权重和日志仅留在授权机。复现需要 R0 完整 run、训练折外工件、原始 token 资源和已核准的 SGLang 运行环境。独立包提供 CPU 复算，不包含模型或推理数据。部署脚本由脚本目录中的构建器从 R0 对应源码复制修改。脚本必须从新的空目录构建，已有结果先校验再用。

```bash
# 本机仓库，使用带有 numpy、torch、scipy 的分析 Python
export I=gdn_mtp_component_selection_20261217_2025
export ROOT="$PWD" N="$PWD/deployment_variants/20261217/$I" B="$PWD/run/$I" A="$PWD/results/$I" J="${GDN_REMOTE_BASE:?set remote base}/$I"
cd "$N"
python3 -B test_selection.py
python3 -B paper_test.py
python3 -B preflight.py
# 新环境从训练题采集和定参
python3 -B collect.py tr3
# 远端校验 frozen.sha256 后，在 tr3 中执行 bash go.sh
# 远端 fit2 目录内有独立 train.py、paper.py、fit.sh、p1_kernel.py、training_price.json 及校验单
# bash fit.sh ../tr3
# 将定参 summary.json 拉回 run/<ID>/trained/，权重保存在服务器
python3 -B release.py main1
# 远端独立运行目录内放置指定 SHA 的 selected.pt 与已封存代码
# tmux new-session -d -s selmain1 'python3 -Bu controller.py >>control.log 2>&1'
# 只在原控制器退出后用同一命令续跑，锁与有效收据检查保持开启
# 收回 run/<ID>/main1 的观测后
python3 -B prepare_results.py main1
python3 -B extract.py main1
python3 -B analysis.py "$A" "$A/tables"
python3 -B report.py "$A"
python3 -B package.py main1
```

每次恢复都读取 controller.py 实际等待的退出状态并复验方法、题、设备、模型状态和动作，已核验的整块直接跳过。若进程在请求中断，保留旧日志和孤立轮记录，按输入与输出摘要跳过已完成的请求。设备不足会等待，未运行或核验不通过的记录不参加分析。每轮 19 个投机方法在同一个引擎按题交错，AR 需要独立的普通引擎，安排在同一设备同一重复相邻阶段。
