#!/usr/bin/env python3
"""Recompute frozen poster evidence; standard library only, no CUDA or extraction."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import statistics as st
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = HERE / 'raw/hash_queue_15graphs_results.tar.gz'
GRAPH_ORDER = ['com-amazon.ungraph','roadNet-CA','web-Google','amazon0302',
               'Wiki-Vote','soc-Epinions1','cit-Patents',*[f'S{i}' for i in range(1,8)],
               'com-orkut.ungraph']
VARIANTS = ['edge','gate_reuse','hash_queue']
RAW = re.compile(r'^results/hash_queue_15graphs_v1/([^/]+)\.(edge|gate_reuse|hash_queue)\.(\d\d)\.json$')


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n',encoding='utf-8')


def write_csv(path, rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    groups={}; processes=[]
    with tarfile.open(ARCHIVE, 'r:gz') as tar:
        metadata=json.load(tar.extractfile('results/hash_queue_15graphs_v1/metadata.json'))
        original=json.load(tar.extractfile('results/hash_queue_15graphs_v1/summary.json'))
        for member in tar.getmembers():
            match=RAW.fullmatch(member.name)
            if not match: continue
            graph,variant,run=match.groups();run=int(run)
            assert graph in GRAPH_ORDER and 1<=run<=10
            row=json.load(tar.extractfile(member)); samples=row['count_reduce_ms_samples']
            assert row['verified'] is True and row['warmup']==5 and row['repeat']==30
            assert len(samples)==30 and all(math.isfinite(x) and x>0 for x in samples)
            assert row['blocks']==864 and row['threads_per_block']==256
            pp=row['preprocess_options']
            assert all(pp[k]=='omp' for k in ['parser','mapping','sort'])
            assert pp['threads_requested']==12
            assert math.isclose(st.median(samples),row['count_reduce_ms_median'],rel_tol=1e-7,abs_tol=1e-8)
            if variant=='edge': assert row['backend']=='gpu_edge_binary'
            else:
                assert row['query_mode']=={'gate_reuse':'reuse-gated','hash_queue':'hash-queue'}[variant]
                assert row['query_policy']['small']==8 and row['bypass_threshold_edges']==262144
                assert row['bypass_used']==(row['undirected_edges']<262144)
                assert not row['query_diagnostics_enabled']
            if variant=='hash_queue':
                assert (row['hash_gate_min_length'],row['hash_gate_max_length'],row['hash_gate_queries_per_key'])==(64,512,8)
                assert row['hash_queue_rebuilt_each_run'] and not row['hash_queue_host_readback_in_timing']
                assert row['hash_queue_batches']<=row['hash_queue_capacity_batches']
            groups.setdefault((graph,variant),[]).append((run,row))
            processes.append(dict(graph=graph,variant=variant,run=run,gpu_median_ms=st.median(samples),
                gpu_mean_ms=st.mean(samples),first_count_reduce_ms=row['first_count_reduce_ms'],
                first_total_ms=row['first_total_ms'],preprocess_ms=row['preprocess_ms'],
                verified=row['verified'],vertices=row['vertices'],edges=row['undirected_edges'],triangles=row['triangles']))
    assert len(processes)==450 and len(groups)==45
    processes.sort(key=lambda p:(GRAPH_ORDER.index(p['graph']),VARIANTS.index(p['variant']),p['run']))
    summary=[];graphs=[]
    for graph in GRAPH_ORDER:
        baseline=[r for _,r in sorted(groups[graph,'edge'])]
        t0=st.median(st.median(r['count_reduce_ms_samples']) for r in baseline)
        f0=st.median(r['first_total_ms'] for r in baseline)
        base=baseline[0]
        graphs.append(dict(graph=graph,vertices=base['vertices'],edges=base['undirected_edges'],triangles=base['triangles'],kind='synthetic' if re.fullmatch('S[1-7]',graph) else 'real'))
        for variant in VARIANTS:
            entries=sorted(groups[graph,variant]);assert [i for i,_ in entries]==list(range(1,11))
            rows=[r for _,r in entries]
            assert all((r['vertices'],r['undirected_edges'],r['triangles'])==(base['vertices'],base['undirected_edges'],base['triangles']) for r in rows)
            values=[st.median(r['count_reduce_ms_samples']) for r in rows]
            q=st.quantiles(values,n=4,method='inclusive');t=st.median(values);full=st.median(r['first_total_ms'] for r in rows)
            assert math.isclose(t,original[graph][variant]['gpu_count_reduce']['median_ms'],abs_tol=1e-10)
            summary.append(dict(graph=graph,variant=variant,n_processes=10,gpu_median_ms=t,
                gpu_q25_ms=q[0],gpu_q75_ms=q[2],gpu_min_ms=min(values),gpu_max_ms=max(values),
                baseline_gpu_ms=t0,gpu_delta_us=(t-t0)*1000,gpu_speedup=t0/t,
                first_full_median_ms=full,full_speedup=f0/full,display_group='short' if t0<1 else 'long'))
    write_csv(HERE/'processes.csv',processes);write_csv(HERE/'summary.csv',summary)
    write_json(HERE/'summary.json',summary);write_csv(HERE/'graphs.csv',graphs)
    lookup={(r['graph'],r['variant']):r for r in summary}
    md=['# 最终同轮结果','', '单位为ms。GPU时间为30样本中位数再跨10进程中位数；完整时间为10个首次完整流程的中位数。','',
        '| 图 | 基线GPU | 自适应复用GPU | 最终选择器GPU | 最终Δt(μs) | 最终加速比 |',
        '|---|---:|---:|---:|---:|---:|']
    for graph in GRAPH_ORDER:
        b,r,h=[lookup[graph,v] for v in VARIANTS]
        md.append(f'| {graph} | {b["gpu_median_ms"]:.6f} | {r["gpu_median_ms"]:.6f} | {h["gpu_median_ms"]:.6f} | {h["gpu_delta_us"]:+.3f} | {h["gpu_speedup"]:.4f} |')
    md+=['','## 完整流程（另行比较）','','| 图 | 基线完整(ms) | 自适应复用完整(ms) | 最终完整(ms) | 完整加速比 |','|---|---:|---:|---:|---:|']
    for graph in GRAPH_ORDER:
        b,r,h=[lookup[graph,v] for v in VARIANTS]
        md.append(f'| {graph} | {b["first_full_median_ms"]:.3f} | {r["first_full_median_ms"]:.3f} | {h["first_full_median_ms"]:.3f} | {h["full_speedup"]:.4f} |')
    short=[r for r in summary if r['variant']=='hash_queue' and r['display_group']=='short']
    long=[r for r in summary if r['variant']=='hash_queue' and r['display_group']=='long']
    assert len(short)==10 and all(r['gpu_delta_us']>0 for r in short)
    assert len(long)==5 and all(r['gpu_speedup']>1 for r in long)
    assert sum(r['gpu_delta_us']<50 for r in short)==8
    md+=['',f'短图10张额外成本范围：{min(r["gpu_delta_us"] for r in short):.3f}–{max(r["gpu_delta_us"] for r in short):.3f}μs；8张低于50μs。',
        '', '450份正式计数核验通过。早期其他方法不在本轮，跨轮趋势见poster_comparison.csv。']
    (HERE/'results.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    # Seven-column historical poster matrix, with explicit provenance per cell.
    old_hash=json.loads((HERE/'historical_hash_medians.json').read_text())
    old_poster=json.loads((HERE/'historical_poster_summary.json').read_text())
    comparisons=[]
    for graph in GRAPH_ORDER:
        for name,key,cohort in [('查询均分','pool','six_schedule'),('查询复用','reuse','six_schedule'),('哈希查询','hash','early_hash'),
                              ('自适应复用','gate_reuse','final_three'),('融合哈希','gate_hash','six_schedule'),('长短分流','split_gt32','six_schedule'),('最终选择器','hash_queue','final_three')]:
            if cohort=='final_three':
                item=lookup[graph,key];t=item['gpu_median_ms'];base=item['baseline_gpu_ms'];n=10
            elif cohort=='early_hash':
                if graph not in old_hash: continue
                t=old_hash[graph][key];base=old_hash[graph]['edge'];n=3
            else:
                if graph not in old_poster: continue
                t=old_poster[graph][key]['gpu_count_reduce']['median_ms'];base=old_poster[graph]['edge']['gpu_count_reduce']['median_ms'];n=10
            comparisons.append(dict(graph=graph,method=name,code=key,source_round=cohort,n_processes=n,
                same_round_baseline_ms=base,gpu_ms=t,delta_us=(t-base)*1000,speedup=base/t,
                display_group=lookup[graph,'edge']['display_group']))
    write_csv(HERE/'poster_comparison.csv',comparisons)
    # Standalone LaTeX tables: copy paper/ to Overleaf without result archives.
    def tex_table(filename,caption,columns,header,rows):
        text='\\begin{table}[htbp]\n\\centering\n\\small\n\\caption{'+caption+'}\n\\begin{tabular}{'+columns+'}\n\\toprule\n'+header+' \\\\\n\\midrule\n'
        text+='\n'.join(' & '.join(row)+' \\\\' for row in rows)
        text+='\n\\bottomrule\n\\end{tabular}\n\\end{table}\n'
        (ROOT/'paper/tables'/filename).write_text(text,encoding='utf-8')
    labels={'com-amazon.ungraph':'Amazon','roadNet-CA':'roadNet-CA','web-Google':'web-Google','soc-Epinions1':'Epinions','cit-Patents':'Patents','com-orkut.ungraph':'Orkut'}
    gpu=[];full=[]
    for graph in GRAPH_ORDER:
        b,r,h=[lookup[graph,v] for v in VARIANTS];label=labels.get(graph,graph)
        gpu.append([label,*[f'{x["gpu_median_ms"]:.3f}' for x in (b,r,h)],f'{h["gpu_delta_us"]:+.1f}',f'{h["gpu_speedup"]:.2f}'])
        full.append([label,*[f'{x["first_full_median_ms"]:.1f}' for x in (b,r,h)],f'{h["full_speedup"]:.2f}'])
    tex_table('final_gpu.tex','最终同轮GPU计数与归约。时间为ms，绝对变化为微秒；每组10进程。','lrrrrr','图 & 基线 & 自适应复用 & 最终选择器 & $\\Delta t$($\\mu$s) & 加速比',gpu)
    tex_table('final_full.tex','首次完整流程时间（ms）及最终选择器相对基线加速比。','lrrrr','图 & 基线 & 自适应复用 & 最终选择器 & 加速比',full)
    write_json(HERE/'provenance.json',dict(frozen_on='2026-12-01',experiment_round='hash_queue_15graphs_v1',
        archive_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
        algorithm_reference_commit='c68a06f4bdf096d927ed201d3ef1aa398af14d35',
        source_sha256=metadata['source_sha256'],original_archive_source_commit=metadata.get('archive_source_commit'),
        verified_processes=450,timed_gpu_samples=13500,formal_gpu_metric='median across 10 processes of per-process median of 30 CUDA-event samples',
        historical_rounds={'early_hash':'3-process medians preserved as aggregates; not final-round raw samples','six_schedule':'10-process prior poster experiment','final_three':'10-process final archive'},
        limitations=['same-CSR CPU counter does not independently validate preprocessing','Orkut diagnostics incomplete; formal samples complete','fixed empirical thresholds; no independent holdout or cross-GPU evidence']))
    print('PASS: 450 records, 45 groups, 13500 timed GPU samples; counts/settings/archived medians match.')
    print('WROTE: summary, process values, graphs, poster matrix, provenance, Markdown and two LaTeX tables.')


if __name__=='__main__': main()
