# 代码导航（最终冻结版）

最后整理：2026-12-01。最终入口是 `tc_gpu_query_v2 --query-mode hash-queue`。本轮只整理文档与证据，不改动已测计算源码。

## 建议阅读顺序

1. `src/common/preprocess.hpp/.cpp`、`graph.hpp`：输入、清洗、映射、定向与向前CSR。
2. `src/common/edge_binary.hpp`：一条边如何转化为短表查询。
3. `src/cuda/edge_baseline.cu`：共享runner；CLI、内存、内核启动、CUB归约、计时和核验。
4. `src/cuda/query_v2_kernels.cuh`：`query_v2_pool` → `query_v2_reuse` → `count_query_v2` Mode9 → `count_queued_hash_batches`。
5. `scripts/benchmark_poster.py`、`benchmark_hash_queue.py`：统一独立进程编排、最后三版对照。
6. [冻结结果](../results/final_poster_v1/README.md)与[计时协议](final_experiment_protocol.md)。

## 海报版本与代码对应

| 海报名称 | 可执行文件/参数 | 核心差别 | 定位 |
|---|---|---|---|
| 边并行基线 | `tc_gpu_edge_baseline` | 每条边一个线程，独立二分，grid-stride | 同GPU基线 |
| 长短任务分流 | `tc_gpu_split --threshold 33` | 查询数>32的边入重队列，每边一个warp | 探索 |
| 查询均分 | `tc_gpu_query_v2 --query-mode pool` | warp取32条边，前缀索引分配查询 | 探索 |
| 查询复用 | `--query-mode reuse` | 实际长表相同则共享其范围，否则查询均分 | 探索 |
| 哈希查询 | `--query-mode hash` | 共同目标且16≤b≤512、Q≥2b时合作建表 | 早期探索；有二分回退 |
| 自适应查询复用 | `--query-mode reuse-gated --small 8 --bypass-edges 262144` | 图级和短批次绕过，其余查询复用 | 最终同轮对照 |
| 融合哈希 | `--query-mode hash-gated --small 8 --bypass-edges 262144` | 同一kernel中选择二分或严格哈希，预留哈希共享内存 | 探索 |
| **最终选择器** | `--query-mode hash-queue --small 8 --bypass-edges 262144` | 普通路径不预留大表，严格哈希批次交独立consumer | **冻结方案** |

未写可执行文件名的参数均属于 `tc_gpu_query_v2`。所有性能对照还需统一预处理、blocks、warmup与repeat，见README命令。每边一个warp的 `tc_gpu_warp` 及GPU单线程 `tc_gpu_serial` 保留用于早期对照，不是最终选择器。

## 文件职责

| 路径 | 职责 |
|---|---|
| `src/common/graph.hpp` | Graph/CSR、legacy预处理与CPU双指针参考 |
| `src/common/preprocess.*` | fast/OpenMP解析、并行映射、排序去重及共享入口 |
| `src/common/edge_binary.hpp` | 二分交集与定向边源点数组 |
| `src/common/query_v2_policy.hpp` | 单查询二分及早期评分结构 |
| `src/cuda/query_v2_kernels.cuh` | 查询均分、范围复用、融合哈希、独立哈希队列 |
| `src/cuda/edge_baseline.cu` | edge/warp/split/query-v1/query-v2/global共用runner |
| `src/cuda/warp_kernels.cuh` | 每边一个warp、长短边分流 |
| `src/cpu/serial.cpp`、`src/cuda/serial.cu` | 串行参考；预处理可选择OpenMP |
| `scripts/prepare_benchmark.py` | 下载、解压、确定性合成与数据路径清单 |
| `scripts/benchmark_preprocess.py` | 历史预处理消融和线程扫描 |
| `scripts/benchmark_poster.py` | 六版本统一探索编排、样本校验与统计 |
| `scripts/benchmark_hash_queue.py` | 最后三版本编排，默认14core，15图需显式加入Orkut |
| `scripts/hash_queue_diagnostics.py` | 正式样本外的队列与资源诊断 |
| `tests/check_hash_queue.py` | GPU小图oracle、路由、空队列、碰撞与绕过检查 |
| `python/reference.py`、`tests/` | 独立小图参考、CSR等价性及各方案检查 |
| `results/final_poster_v1/` | 正式冻结证据、复算脚本、论文用CSV/LaTeX表 |
| `paper/` | 更新后的LaTeX初稿与写作提纲 |

## 保留但不作为最终路线的内容

`query_kernels.cuh`/`tc_gpu_query`、v2的budget/score/gated、`global_query_kernels.cuh`、`schedule_*.cu/.cuh`及生成训练集/拟合脚本属于历史探索。它们不参与最终选择器，不需要再标定模型，也不应当被当作最终结果来源。

保留旧代码和文档有助于复现实验，不为缩短目录删除对照。早期设计中的“待验证”“下一阶段”仅描述当时状态，以本页和[最终设计](final_design.md)为当前入口。
