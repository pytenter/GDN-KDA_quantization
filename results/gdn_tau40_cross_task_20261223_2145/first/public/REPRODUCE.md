# 短输入迁移实验复核

## 离线核验

在脱敏输出目录中，使用 Python 3.11 或 3.12 和 NumPy。在 Linux 执行下列命令，macOS 可将 sha256sum 替换为 shasum -a 256。

    sha256sum -c CHECKSUMS.sha256
    OPENBLAS_NUM_THREADS=1 python3 -B independent.py .

此命令根据原始流式包的相对时钟、逐轮交付、同卡同题哈希和任务队列复算。GPU 端额外逐 token 验证同卡 A1、实际控制器、图宽度与 MT 输入，私有模型及完整文本不外发。192 个 A1 和 2,688 个投机请求按任务、卡和折进行统计，MT 以两轮为一单位。切勿把虚拟折外组合计作额外请求。

## 已授权的原机器

基于提交 25e46afb49af9af87717ec143e9a1fe70e2c0f1e 与原 P2 部署。先核验现有 tmux 会话、status.json 和 DONE.json。执行完毕禁止重新分派。只有未完成且无存活任务时，才在原运行根目录使用以下恢复命令。

    tmux new-session -d -s x446main "cd $PWD && bash code/execute.sh >>ops/master.log 2>&1"
    cat ops/progress.json

执行入口先检查身份摘要，使用原任务包的 supervise.py 和 score.py。若有输出分叉，保留现场并停止对应分片。独立完整性检查可执行 python3 -B code/audit.py，仅检查资格批次。正式逐 token 复核使用 code/adapter.py audit，从原始输入和输出重建统计。普通解码与投机分别加载，模型顺序为 9B 后 4B。每张卡的正式顺序见 jobs.csv。
