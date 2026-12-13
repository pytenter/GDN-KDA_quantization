# Table 1 的 FP32 LiveCodeBench 续跑与核验

[原协议和判题环境](../../20261208/table1_gpqa_livecodebench/README.md) · [GDN 逐题结果](../../../results/table1_gpqa_livecodebench/gdn_fp_20261213/README.md)

`fp_lane.py` 和 `runner.py` 在原有表一运行目录的 `monitor/fp-only/` 内调用冻结版本。站点需提供 `TABLE1_LOCK_ROOT`、`TABLE1_GDN_GPU_INDEX`、`TABLE1_GDN_GPU_UUID` 和 `GDN_MODEL_PATH`。接续旧任务时 `PRIOR_FP_PID` 与 `PRIOR_FP_START_TICKS` 用于匹配原进程。原站点任务的校验、锁和已有题次跳过规则保留。隔离判题由 `score_gdn_fp.py` 通过已有严格校验的 SSH 路由调用原判题器，需站点私有连接配置。

保留完整运行目录时，在该目录中使用下列命令重新导出精简收据。变量 `PUBLIC_REPO` 指向本仓库根目录。

```bash
python3 -B "$PUBLIC_REPO/deployment_variants/20261212/table1_fp_livecodebench/extract_lcb.py" > cases.jsonl
```

只需核对公开分数时，从本仓库根目录运行 `python3 -B results/check_20261213.py`。
