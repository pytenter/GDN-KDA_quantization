# P0-C 单卡 Hibana-style 与 TAU40 复验代码

[结果与汇总](../../../results/gdn_p0c_hibana_20261226_1132/) · [逐请求记录](../../../results/gdn_p0c_hibana_20261226_1132/P0_local_results/requests.csv) · [核验入口](verify_release.py)

本目录发布 2026 年 12 月 26 日在单张 RTX 4090 上完成的 P0-C。运行基线为 [1a8b1a7](https://github.com/pytenter/GDN-KDA_quantization/tree/1a8b1a713a327bfa47b5356f184cdaacecff4d1e)。[选深与反馈](code/hibana.py) 按轮维护接受比例，[引擎适配](code/overlay.py) 与 [路由](code/route_p0.py) 接入现有部署。[实验设计](code/design.py) 定义题单、固定深度、分组和校准，[验收](code/audit.py) 检查逐 token 输出、接受、状态与时钟。

## 无 GPU 复算

在仓库根目录创建隔离环境。复算只使用此仓库里的脱敏记录，无需权重或私有题面。

```bash
set -eu
venv=$(mktemp -d)
python3.11 -m venv "$venv"
"$venv/bin/python" -m pip install numpy==2.3.5
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd deployment_variants/20261226/gdn_p0c_hibana_20261226_1132
"$venv/bin/python" -B verify_release.py
```

可另运行 `env -u PREVIOUS "$venv/bin/python" -B code/selftest.py --full` 做 CPU 合成自检。自检覆盖共享运行包中的两条调度路径，合成记录不进入统计。

服务器使用 CPython 3.11.16，本地以 3.11.17 和 NumPy 2.3.5 复核。3.12.14 的浮点求和顺序使 9B 的 c 与冻结值相差约 2.78 × 10⁻¹⁷，原始精确比较会报错。请使用 3.11 并保留全部断言。程序根据分包与逐轮数据复核控制动作、提交和耗时，再重建统计表。逐 token 一致性由原服务器验收，公开复算使用摘要与收据。

## 原环境中的复跑边界

[启动入口](code/start.sh) 的 `local` 模式只使用物理 GPU 0。原项目版 SGLang 0.5.19、模型权重、冻结控制器、旧 r2 部署及原始输入仅存在于授权环境。复跑前在该环境设置以下变量。

| 变量 | 要求 |
|---|---|
| `PREVIOUS` | 私有 r2 部署，含原始 manifest、两模型 P2 代码和冻结清单 |
| `CT_ORIGIN` | 原部署的 base.sh 所在目录 |
| `PANEL` | 同批正式题单的私有根目录或校验过的导出文件。使用文件时还需设置 `PANEL_SHA` |
| `RUN` | 位于旧部署与源码目录以外、尚未使用的私有绝对路径 |

仅在具备这些资产并获准重新测量时，在本目录使用以下入口。

```bash
set -eu
umask 077
export PREVIOUS CT_ORIGIN PANEL RUN
export GDN_COMPACT=1
bash code/start.sh local --prepare
bash code/start.sh local --resume
```

[原运行包清单](ORIGINAL.sha256) 的 SHA-256 对应结果中 `run.json` 的 `package`。发布的 [源码清单](code/CHECKSUMS.sha256) 保留原 23 份代码、公开清单和占位模板，排除原任务书与双机操作说明。因此新运行的包摘要会变化。原始源码文件与公开清单逐字节核对。共享代码包含其他站点的分支，本次仅发布 local 批次实测结果。
