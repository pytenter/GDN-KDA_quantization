# TAU40 跨任务实验代码

[两轮结果](../../../results/gdn_tau40_cross_task_20261223_2145/) · [复算说明](../../../results/gdn_tau40_cross_task_20261223_2145/REPRODUCE.md) · [P1 / P2 冻结配置来源](../gdn_p1_p2_20261223_1846_r2/)

实验基于 `25e46afb49af9af87717ec143e9a1fe70e2c0f1e`。两次运行分别为 `gdn_tau40_cross_task_20261223_2145` 和 `gdn_tau40_cross_task_20261223_2257_rep2`。在仓库根目录执行下列命令即可离线复算两份公开结果。

```bash
python3 -B deployment_variants/20261223/gdn_tau40_cross_task_20261223_2145/verify_release.py
```

## 代码入口

- [题单与队列](GDN_TAU40_CrossTask/prepare.py)固定数据版本、抽样、四折和分卡。每轮 15 种方法包括 AR、原生 Fixed-1～8、Draft & Verify、SpecDec++、SVIP、S-fast、Utility-V3 和 TAU40。折外固定深度由已有计时组合得到，不额外发请求。
- [构建](code/build.py)在隔离部署中沿用 P2 预测器和 `linearTau11`，检查 4B、9B 分类头及阈值。[第二轮对话](code/turn2.py)将同卡 AR 的首轮输出绑定为所有方法的对话历史。`speed8` 是继承的参数组名，本次仅使用 MT-Bench、GSM8K、HumanEval。
- [协议冻结](code/freeze.py)、[资格检查](code/audit.py)、[双卡适配](code/adapter.py)和[调度](GDN_TAU40_CrossTask/supervise.py)负责检查权重、缓存、决策、图宽度、输出及计时。采用 SGLang 0.5.19，单卡 TP1、batch 1，关闭思考，贪心生成至 EOS 或 1,024 枚。两个模型共享 FP32 GDN、32 槽 ReplaySSM、完整 BF16 KV 和 32 路 Split-KV 设置。
- [主统计](GDN_TAU40_CrossTask/score.py)在授权环境核对私有输入和协议。[独立复算](code/independent.py)、[各方法与折外固定的对比](against_cv.py)、[顺序审计](audit_rank.py)、[跨轮检查](replicate.py)、[汇总](review.py)和[论文表](paper.py)可在公开记录上运行。
- [跨轮配置核验](identity.py)及[原始轨迹核验](trace_check.py)依赖授权环境，核验摘要随两轮结果发布。

## 私有部署的依赖与发布差异

GPU 复跑需要原 P2 运行目录、`manifest.private.json`、两套已冻结部署、原模型和 MTP、分类头、SGLang、Triton 缓存及私有 `base.sh`。公开仓库不包含这些材料。新建隔离运行目录，把 `GDN_TAU40_CrossTask/`、`code/` 和 `ops/` 放在其下。将 `PREVIOUS` 导出为原 P2 运行目录绝对路径，`ops/origin` 指向包含 `base.sh` 的原部署目录。环境需提供 PY、V、M、W、O 等原配置。

在私有环境用 `prepare.py --cache "$CACHE" --out "$PWD"` 和固定来源缓存生成题单，核对原始任务摘要。预先创建 checks 和 deploy，保留已核对的历史交集记录 history.json。依次运行 `bash ops/verify.sh >ops/weights.log`、`bash code/startqual.sh`、`bash code/gate.sh`。门控通过后由 tmux 执行 `code/execute.sh`。已完成的原始目录只用于读取。复测使用全新的目录，将首轮路径写入 `ops/first`，把 second.sh、replicate.py 和 identity.py 放入 ops 后运行 `bash ops/second.sh`。finalize.sh 为私有归档入口，依赖 ops/review 下的分析脚本及 comparison.tex。

发布版将启动脚本的机器路径参数化为 PREVIOUS，预建 deploy 父目录，另附等价的权重校验脚本。未更改控制器或测量口径。原运行文件的摘要见每轮 public/parameters.json，发布文件的摘要见本目录 CHECKSUMS.sha256。原实验异常和恢复记录见两轮 public/ANOMALIES.md。
