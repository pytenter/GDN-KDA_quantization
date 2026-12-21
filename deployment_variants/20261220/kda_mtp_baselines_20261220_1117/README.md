# Ling 七方法对照与共享运行环境

[公开结果](../../../results/kda_mtp_baselines_20261220_1117/README.md) · [复算入口](../README.md)

该轮已暂停。1,243 条封存记录中有 1,192 条具备完整退出凭证。复算只在可比较的 168 组上对照七方法。仓库保留原始执行代码，未在本轮恢复队列。

在准备好的私有副本中，env.sh 从环境读取模型、Python 和工具链路径。setup.sh 另需 P27_PRIVATE、原 private/model_paths.json、MTP 目录和已审核的 42 份权重。其余实验可直接使用已完成检查的私有 SOURCE_RUN。采集与历史方法还依赖原 P2_REF_TOKENIZER、TRAIN_Q 和 EVAL_Q。请在使用前检查具体脚本的输入。

[初始化](setup.sh) · [运行环境](env.sh) · [调度](orchestrate.py) · [导出](export_results.py) · [完整队列的复核](independent.py)

完整队列检查依赖私有原始记录。暂停时的公开结果使用上级 verify_release.py 单独检查。
