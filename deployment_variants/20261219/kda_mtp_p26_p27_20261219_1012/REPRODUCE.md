# Ling KDA P2.6 与 P2.7

本目录是独立运行副本。沿用 ead4813f242b34080ccc6c12b7b7e7493914d5c2 的 KDA P2 代码及同一台空闲普通 4090。只在提交后草稿延伸替换 MLA，目标保留 16 路，草稿预填充、逐枚提议、验证和 FP32 KDA 语义不改。源文件对应关系见 source_map.json，差异见 overlay.patch。

## 公开数据复算

解压后在副本中运行。Python 3.11 或 3.12 与 NumPy 即可，不需要 GPU。

```bash
python3 -B src/seal.py check .
bash recompute.sh
```

查看 results/REPORT.html 和 results/REPORT.md，P26.html 单独列出微测。natural.csv 与 natural_rounds.jsonl.gz 为精简收据，strict_branches.csv 为主筛选后的墙钟，all_branches.csv 保留近尾样本。各类方法统计不可直接互换。公开数据保留哈希和计数。逐 token 复查需要私有目录。

## 私有环境复跑

需原版 SGLang 0.5.19 补丁、模型、分词器与编译环境。将 src 放入全新运行目录，创建 ops、raw、results、private、cache 和 frozen。提供已授权的原 P2 路径 OLD、独立的 private/env，设置 P2_HOST、P2_TOOLCHAIN_ROOT、P2_GPU_UUID、P2_REF_TOKENIZER、P2_TARGET、P2_DRAFT、PY、P2_NUMERIC=aligned，配置 CUDA_VISIBLE_DEVICES 为空。single.sh 只向单个推理进程组开放指定卡，使用同一块互斥锁。先验证 GPU 可用，勿复用旧资格文件。下列命令从全新私有工作目录执行。

```bash
set -eu
source private/env
export CUDA_VISIBLE_DEVICES= RESULTS=results
mkdir -p ops raw results private/reference cache frozen
cp "$OLD"/frozen/panel.csv frozen/
cp "$OLD"/private/{selected.json,weights.sha} private/
(cd "$P2_TARGET"; sha256sum -c -) < private/weights.sha > private/checks.log
test "$(grep -c ': OK$' private/checks.log)" = 42
echo 0 > private/weights.rc
"$PY" src/inputs.py
cmp results/inputs.csv "$OLD/results/inputs.csv"
"$PY" src/split_plan.py plan "$OLD/raw"
"$PY" -B - "$OLD" <<'PY'
from pathlib import Path
import csv,sys,json,hashlib,shutil
for row in csv.DictReader(open('frozen/panel.csv')):
    p=Path(sys.argv[1])/'raw'/('r1-'+row['key']+'-A1.json')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(p.with_suffix('.sha').read_bytes())['sha']
    shutil.copyfile(p,Path('private/reference')/(row['key']+'.json'))
PY
P26_ROUTE=ar bash src/single.sh ar01 A1 qual
keys="v3-speed32-096 v3-speed8-089 he-speed32-02 he-speed8-01"
P26_ROUTE=old bash src/single.sh loc01 B locate $keys
"$PY" src/prereg.py loc01
"$PY" src/cpu_cases.py
bash src/single.sh cross01 B cross v3-speed32-096 he-speed8-01
bash src/single.sh fit01 B micro $keys
bash src/finish.sh control01 cross01 fit01
```

原位观察使用 `"$PY" src/observe.py`。仅在控制器确已退出、错误原因已处理且冻结签名未变时，以新标签执行 `bash src/finish.sh control02 cross01 fit01`。已通过签名与 SHA 的题次跳过。遇到输出分叉或校验异常必须保留失败目录并先诊断。单独核验原始数据可用 `"$PY" src/compare_private.py .`。脚本和结果分别由运行控制器和离线归档器生成，零退出与独立复算通过后才视为交付完成。

未使用封存题，未训练或部署任何自适应策略。
