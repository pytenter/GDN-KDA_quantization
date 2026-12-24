# 离线复核

归档根目录下使用 Python 3.11 或 3.12、NumPy 2.x。执行以下命令，不需要访问模型、题面或 GPU。

    OPENBLAS_NUM_THREADS=1 python3 -B src/recompute.py

按两个阶段分别复算相对计时、轨迹交付、六个 k、逐项及综合区间。原始逐 token 校验和设备身份只在授权机完成，公开记录可复核计数、摘要和统计。私有 protocol.json 的 SHA256 随阶段收据保留。原始输入、输出和部署不随归档分发。

先导代码基于 890393652f7d963938d89ccada4faa2122c38b5c 的 deployment_variants/20261223/gdn_tau40_cross_task_20261223_2145。P1 和 P2 的 deployment.patch 记录相对先导的逐文件适配。src 目录保留队列、统计和现场脚本。相同批次的授权恢复须先检查 tmux、设备和锁，确认没有在跑的进程后在私有批次根目录执行 bash site/launch.sh。制表失败单独执行 source site/env.sh 和 bash site/report.sh "$RUNROOT"，不分派 GPU。

在有 LaTeX 的环境可运行两次 pdflatex tables.tex。P1 和 P2 图分开存为 SVG。
