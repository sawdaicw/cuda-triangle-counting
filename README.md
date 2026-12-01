# 单 GPU 精确三角形计数

并行计算课程 P09 项目：**OpenMP 图预处理 + CUDA 查询协作 + 自适应哈希选择**。

**2026-12-01 收尾：代码与海报结果冻结，不再增加优化方案，后续转入论文整理。** 最终方案是 `tc_gpu_query_v2 --query-mode hash-queue`，文中统一称为“最终选择器”。其他版本保留作探索过程与对照，不再将成本模型训练原型作为当前研究路线。

## 从哪里开始

| 想了解什么 | 入口 |
|---|---|
| 最终代码怎么组织、各版本有什么区别 | [代码导航](docs/code_map.md) |
| 查询均分、目标复用、哈希与最终选择器的原理 | [最终方案说明](docs/final_design.md) |
| 输入、编号、定向、CSR与唯一计数证明 | [输入与算法](docs/input_and_algorithm.md) |
| 海报结果、原始记录与统计复算 | [冻结结果](results/final_poster_v1/README.md) |
| GPU计时与完整流程计时的区别 | [最终实验口径](docs/final_experiment_protocol.md) |
| 论文结构、LaTeX入口与已有材料 | [论文说明](paper/README.md) |
| 此前探索记录 | [收尾前README](docs/archive/readme_before_final_freeze.md) |

## 共同流程

输入边表 → 去自环、合并重边、忽略输入方向 → 编号映射、无向度数 → 按 `(度数, 编号)` 定向 → 构建行内按编号排序的向前 CSR → GPU 精确计数与 CUB 归约。

对于定向边 `(u,v)`，令 `F(u)` 为向前邻居，累加 `|F(u) ∩ F(v)|`。每个三角形恰好计入一次，不再除以3或6。基本查询是遍历短表，在长表中二分；优化版改变查询的分配方式，或用可复用哈希表替代二分。点号32位、CSR偏移和计数64位。

OpenMP并行化解析、编号映射和排序去重；度数累加、定向及CSR构造中的部分步骤仍串行。所有GPU版本使用同一套预处理规则。

## 编译与运行

依赖 Linux、C++17编译器、OpenMP、CMake及带 `nvcc` 的CUDA Toolkit。Python3用于数据准备、核验与实验编排。以下是本轮A100（计算能力8.0）的命令；其他显卡应调整架构参数。

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build --target tc_gpu_edge_baseline tc_gpu_query_v2 -j 4

python3 tests/check_hash_queue.py ./build/tc_gpu_query_v2

# 最终选择器：参数与海报最后一轮相同
./build/tc_gpu_query_v2 data/com-amazon.ungraph.txt \
  --query-mode hash-queue --small 8 --bypass-edges 262144 \
  --parser omp --mapping omp --sort omp --threads 12 \
  --blocks 864 --verify --warmup 5 --repeat 30

# 同轮基线：使用同样的预处理与启动配置
./build/tc_gpu_edge_baseline data/com-amazon.ungraph.txt \
  --parser omp --mapping omp --sort omp --threads 12 \
  --blocks 864 --verify --warmup 5 --repeat 30
```

输入为**解压后的两列整数边表**，每行一条边，支持 `#` / `%` 注释行，无 `n m` 数据头。原始编号不必连续；有向数据任一方向有边即保留相应无向边。例如：

```text
# triangle
10 20
20 30
30 10
```

程序输出一行JSON。`triangles`是精确总数；`verified`表示与CPU参考一致；`count_reduce_ms_samples`为GPU计数和归约样本；`first_total_ms`包含本次读图至首次结果回传的完整流程。完整字段解释见[计时说明](docs/final_experiment_protocol.md)。

## 最终结果摘要

NVIDIA A100 PCIe 40GB，OpenMP 12线程，864块×256线程。最后一轮比较基线、自适应查询复用和最终选择器，共15图×3版×10个独立进程，**450份记录全部通过CPU计数核验**。

| 图 | 基线GPU计数+归约(ms) | 最终选择器(ms) | 加速比 |
|---|---:|---:|---:|
| Patents | 4.188 | 3.443 | 1.22× |
| S4 | 1.743 | 1.479 | 1.18× |
| S5 | 15.028 | 10.236 | 1.47× |
| S7 | 3.354 | 1.842 | 1.82× |
| Orkut | 702.450 | 164.577 | 4.27× |

基线GPU耗时≥1ms的5图均加速；<1ms的10图均有额外耗时，范围约5.4–114.5μs，其中8图低于50μs。结论是**在本评测中改善重任务，并将轻任务的额外成本控制在微秒量级**，不声称所有图都更快。

上述加速比只对应GPU阶段。完整流程另行报告：例如Orkut约从22012ms降至21215ms，约1.04×，不能把4.27×写成端到端加速。历史多版本比较各用同轮基线，不能跨轮直接排名。

## 目录

- `src/common/`：图、预处理、二分查询和共享策略。
- `src/cpu/`、`src/cuda/`：CPU参考与各GPU版本；[各入口说明](docs/code_map.md)。
- `data/`：数据清单与构造说明，真实大图不提交Git。
- `scripts/`：数据准备、实验编排及历史探索脚本。
- `tests/`：独立小图答案、非法输入、CSR一致性和GPU边界核验。
- `results/`：按批次保存的证据；[最终结果入口](results/final_poster_v1/README.md)。
- `docs/`：设计、协议、历史记录；`paper/`：LaTeX初稿与写作结构。

保留旧实现用于追溯，不删除已发表实验所依赖的源码。此次收尾不改变CUDA内核、门控阈值、预处理逻辑或既有性能结果。
