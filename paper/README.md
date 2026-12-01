# LaTeX论文工作初稿

已在2026-12-01同步最终海报的算法与结果范围，入口 `main.tex`，XeLaTeX。论文尚未定稿，相关工作、准确引用和文字仍需完成；这次不再增加算法优化。

[写作提纲](outline.md) · [最终设计](../docs/final_design.md) · [实验协议](../docs/final_experiment_protocol.md) · [结果证据](../results/final_poster_v1/README.md)。

```bash
# 从450份归档JSON复算并生成两张最终LaTeX表
python3 results/final_poster_v1/recompute.py
cd paper
latexmk -xelatex -interaction=nonstopmode -halt-on-error -outdir=build main.tex
```

生成的 `tables/final_gpu.tex` 和 `tables/final_full.tex` 已提交，上传整个paper目录到Overleaf即可读取；本轮没有执行LaTeX编译。主文使用最终同轮三版结果，不再出现“查询CUDA尚未实现”等过时描述。

历史预处理和A100早期调度正文保留于 `sections/historical_results.tex` 与 `historical_experiments.tex`，默认不编入。旧 `generate_tables.py` 生成历史表格，不生成本轮最终表。需要引用历史OpenMP结果时单独注明A800/CPU配置、次数和来源，不与最终A100样本混合统计。

主张范围：5张长耗时图GPU加速，10张短耗时图微秒级额外成本；不是所有真实图都优于基线。完整流程时间也必须展示，不能用局部GPU收益替代课程整体时间要求。
