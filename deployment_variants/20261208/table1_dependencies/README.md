# 表一服务端依赖

| 目录 | 原始运行角色 |
|---|---|
| gdn_ordinary | Qwen 表一普通解码及原分工 |
| gdn_guide | Qwen 草稿预算和目标引导的选位与实际索引 |
| kda_ordinary | Ling 的逐 token INT8、DAMP16、普通解码和评分 |
| kda_guide | Ling 的 NEXTN 草稿、压缩态验证适配与预算 |

部分文件的站点路径和 GPU 绑定改为环境变量。GDN 验证工具分别读取 GDN_TABLE1_GPU_UUIDS 与 GDN_BUDGET_GPU_UUID，Ling 的归档入口读取 LING_CAMPAIGN_ROOT。
[冻结配置](../table1_leapquant_bf/TABLE1_CONFIG.lock.json)还依赖原站点的 checkpoint、历史运行依赖、自定义 SGLang、校准及题集清单。复跑前用原站点清单和 [源文件与发布版 SHA 对照](../../../results/release-20261208-provenance.json)核对所用副本。
