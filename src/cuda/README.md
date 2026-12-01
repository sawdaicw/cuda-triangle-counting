# CUDA实现导航

最终冻结方案为 `tc_gpu_query_v2 --query-mode hash-queue`；实现位于 `query_v2_kernels.cuh`，共享runner位于 `edge_baseline.cu`。

- 基线：每条边一个线程，短表遍历与二分。
- 查询均分：32条边的查询通过前缀索引分配。
- 查询复用：共享实际共同长表的范围。
- 哈希：合作建表后复用查找；最终版将合适批次交独立kernel。
- CUB：块内与设备级64位归约。

[版本与参数对应](../../docs/code_map.md) · [最终设计](../../docs/final_design.md) · [450份冻结结果](../../results/final_poster_v1/README.md)。

serial、warp、split及其他训练/评分原型保留作历史对照；此次收尾不改计算内核。
