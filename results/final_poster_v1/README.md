# 海报最终结果（冻结于2026-12-01）

采用用户最后回传的2026-11-28评测，**不重新优化、不重跑、不替换海报数值**。最终版本统一命名“最终选择器”，对应 `hash-queue`。

## 证据与文件

- `raw/hash_queue_15graphs_results.tar.gz`：用户原包，原样保存；包含源码快照、metadata、命令、450份正式JSON、汇总、stderr与独立诊断。
- `metadata.json`：原包元数据副本，记录输入/可执行文件/源码哈希及机器快照。
- `recompute.py`：只用Python标准库，从原包读取450份JSON，核对样本与计数，重算CSV、Markdown和论文LaTeX表。
- `summary.csv` / `summary.json`：三方案45组统计，含GPU中位数/IQR和首次完整时间。
- `processes.csv`：450个进程代表值；GPU中位数按30样本复算，不取JSON均值。
- `results.md`：最终三版本时间、绝对差、加速比及完整流程对照。
- `graphs.csv`：15图实际V/E/T。
- `poster_comparison.csv`：海报7方法矩阵的精确复算，每条记录保留轮次和同轮基线。
- `historical_hash_medians.json`、`historical_poster_summary.json`：早期哈希与六版本结果的聚合来源，不冒充最后一轮原始样本。
- `provenance.json`：原包SHA256、冻结源码内容哈希、统计来源说明。

```bash
python3 results/final_poster_v1/recompute.py
```

所有输出可直接由原包复算。复算不需要CUDA、numpy或matplotlib，也不解压执行原包里的源码。

## 配置与统计

NVIDIA A100 PCIe 40GB，统一OpenMP12线程，864块×256线程。15图×3方案×10进程=450份正式结果，全部 `verified=true`。每进程预热5次、计时30次，先取30样本中位数，再取10进程中位数。

最后三版：边并行基线 `edge`、自适应查询复用 `gate_reuse`、最终选择器 `hash_queue`。固定参数 `--small 8 --bypass-edges 262144`；哈希要求共同实际长表、64≤b≤512、Q≥8b。

GPU时间包含路由、清零、建表、查询及全部归约；完整流程时间另外保存。详见[计时口径](../../docs/final_experiment_protocol.md)。

## 核心结论

- 基线≥1ms的5图全部GPU加速：Patents约1.22×、S4约1.18×、S5约1.47×、S7约1.82×、Orkut约4.27×。
- 基线<1ms的10图全部增加耗时，约5.4–114.5μs；其中8图低于50μs，最大为S6。
- Orkut由702.450ms降至164.577ms；自适应查询复用已为164.535ms，不能把收益全归哈希。
- S5由15.028ms降至10.236ms；相对自适应查询复用18.786ms约1.84×。
- 完整任务Orkut约22012ms→21215ms，约1.04×；GPU局部4.27×不能替代端到端指标。

完整精确数值见 [results.md](results.md)。

## 历史方法矩阵与限制

海报历史7列分为三轮：早期哈希（每组3进程）、六方案探索（每组10进程）、最终三方案（每组10进程）。每列只用本轮基线计算加速比或时间差。海报移除了A/B/C字母，但仓库保留来源；不对跨轮绝对时间严格排名。六方案原始证据还在 `results/poster_v1_20261126/`，早期哈希这里只保存聚合结果，不能由聚合值补造误差线。

450份核验使用同一CSR的CPU参考；预处理独立等价性需另看测试。正式计时后的diagnostics单独保存，Orkut诊断不完整，不把缺失内容算成零或声称所有诊断完成。没有独立留出图验证或跨GPU证据，阈值只作为本轮经验设置。

## 复现本轮15图配置

原评测脚本默认14张core图；本轮额外加入Orkut。数据准备后，在仓库根目录运行：

```bash
python3 scripts/benchmark_hash_queue.py \
  --build build --out results/reproduce_final_v1 \
  --runs 10 --threads 12 --blocks 864 --warmup 5 --repeat 30 \
  --timeout 1800 --inputs \
  data/com-amazon.ungraph.txt data/roadNet-CA.txt data/web-Google.txt \
  data/amazon0302.txt data/Wiki-Vote.txt data/soc-Epinions1.txt \
  data/cit-Patents.txt data/generated/S1.txt data/generated/S2.txt \
  data/generated/S3.txt data/generated/S4.txt data/generated/S5.txt \
  data/generated/S6.txt data/generated/S7.txt data/com-orkut.ungraph.txt
```

这是复现说明，不要求为论文重新跑或继续调参；跨机器运行绝对时间可能变化。
