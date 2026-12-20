# Ling 近期结果的 CPU 复算

从仓库根目录执行。已使用 Python 3.12 和 NumPy 1.26.4 验证。命令默认只读，不调用 GPU，不下载权重，也不访问私有语料。

```bash
python3 -B deployment_variants/20261220/verify_release.py
```

脚本检查 P3.3a 的离线追加决策、七方法的共同配对、四种草稿头的质量、首轮 FastMTP 与训练消融。它对照仓库中 P2.7 的原始公开 CSV 字节、起点与 A1 哈希，独立重算按题分层的置信区间、训练排序和速度表。原始候选生成、私有权重映射及回滚在实验机核验，公共脚本只能检查发布的证据。发布文件不含私有题面、输出 token、隐藏层特征、权重或主机身份。

可在临时工作树用下列命令重建派生表。该命令只改写七方法 common.csv、首轮 speed_reps.csv 和 speed_summary.csv，以及消融 native_progress.csv。

```bash
python3 -B deployment_variants/20261220/verify_release.py --write
python3 -B deployment_variants/20261220/verify_release.py
```

[结果索引](../../results/README.md)
