"""Exact retained aggregation functions; model/API execution imports omitted."""
from collections import Counter, defaultdict
import numpy as np

METRICS = ('faithfulness', 'ar', 'ar_without_question_lead', 'equal_unit_faithfulness', 'visible_context_faithfulness', 'csr', 'cvr')


def stats(values, groups):
    finite = [(float(v), str(g)) for v, g in zip(values, groups) if v is not None and np.isfinite(v)]
    if not finite:
        return {'n': 0, 'source_clusters': 0, 'mean': None, 'std': None, 'ci95': None}
    buckets = defaultdict(list)
    for value, group in finite:
        buckets[group].append(value)
    keys = sorted(buckets)
    sums = np.asarray([sum(buckets[k]) for k in keys])
    counts = np.asarray([len(buckets[k]) for k in keys])
    rng = np.random.default_rng(20261127)
    indices = rng.integers(0, len(keys), size=(2000, len(keys)))
    samples = sums[indices].sum(axis=1) / counts[indices].sum(axis=1)
    values = [v for v, _ in finite]
    return dict(n=len(values), source_clusters=len(keys), mean=float(np.mean(values)),
                std=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                ci95=[float(x) for x in np.quantile(samples, [.025, .975])] if len(keys) > 1 else None)


def aggregate(records):
    buckets = defaultdict(list)
    for row in records:
        buckets[(row['task'], row['arm'], row['condition'])].append(row)
    groups = []
    for (task, arm, condition), members in sorted(buckets.items()):
        group = dict(task=task, arm=arm, condition=condition, expected=len(members),
            output_records=sum(r['record_present'] for r in members),
            nonempty_answers=sum(bool(r['answer_nonempty']) for r in members),
            states=dict(Counter(r['record_status'] for r in members)),
            intended_route_count=sum(r['actual_task'] == r['task'] for r in members),
            fallback_count=sum(bool(r.get('fallback')) for r in members),
            source_marker_visible_count=sum(r['source_marker_visible'] for r in members),
            input_truncated_count=sum(r['input_truncated'] for r in members),
            output_budget_stop_count=sum(bool(r.get('output_truncated')) for r in members),
            final={}, raw={})
        for stage in ('final', 'raw'):
            for metric in METRICS:
                group[stage][metric] = stats([r[stage].get(metric) for r in members], [r['source_group'] for r in members])
        groups.append(group)
    indexed = {(r['task'], r['arm'], r['condition'], r['query_id']):r for r in records}
    pairs = []
    for task in ('task2', 'task3'):
        arms = sorted({r['arm'] for r in records if r['task'] == task})
        comparisons = [('oracle_task', a, 'available', 'available') for a in arms if a != 'oracle_task']
        comparisons += [(a, a, 'available', 'withheld') for a in arms if any(r['arm'] == a and r['condition'] == 'withheld' for r in records)]
        for left, right, lc, rc in comparisons:
            eligible = [(r, indexed.get((task,right,rc,r['query_id']))) for r in records
                        if r['task']==task and r['arm']==left and r['condition']==lc]
            eligible = [(l,r) for l,r in eligible if r is not None]
            if not eligible:
                continue
            row = dict(task=task, left=left, right=right, left_condition=lc, right_condition=rc,
                       expected_pairs=len(eligible), difference='left minus right', metrics={})
            for metric in METRICS:
                valid = [(l,r) for l,r in eligible if l['final'].get(metric) is not None and r['final'].get(metric) is not None]
                row['metrics'][metric] = stats([l['final'][metric]-r['final'][metric] for l,r in valid], [l['source_group'] for l,r in valid])
            pairs.append(row)
    return dict(expected_records=len(records), present_records=sum(r['record_present'] for r in records),
        all_expected_outputs_present=all(r['record_present'] for r in records),
        all_workers_successful=all(r['record_status'] not in ('missing','error','empty') for r in records),
        score_population='Conditional on nonempty answers; every excluded denominator explicitly reported',
        intervals='95% percentile bootstrap over source groups, 2000 replicates, fixed seed; descriptive, not multiplicity-adjusted',
        external_scope='Four external providers versus oracle_task with the same visible evidence, not versus routing end-to-end',
        groups=groups, paired_differences=pairs)


def budget_summary(records, outputs, baseline, packets):
    grouped=defaultdict(list)
    for row in records:
        grouped[(row['task'],row['arm'],row['cap'])].append(row)
    groups=[]
    for (task,arm,cap),items in sorted(grouped.items()):
        group=dict(task=task,arm=arm,cap=cap,n=len(items),fallback_count=sum(bool(r['fallback']) for r in items),
                   output_budget_stops=sum(r['output_budget_stop'] for r in items),
                   mean_output_tokens=float(np.mean([r['output_tokens'] for r in items])),raw={},final={})
        for stage in ('raw','final'):
            for metric in ('faithfulness','ar','ar_without_question_lead','equal_unit_faithfulness','visible_context_faithfulness','csr','cvr'):
                group[stage][metric]=stats([r[stage].get(metric) for r in items],[r['source_group'] for r in items])
        groups.append(group)
    indexed={(r['packet_id'],r['cap']):r for r in records}
    differences=[]
    for task in ('task2','task3'):
        for arm in ('oracle_task','oracle_no_adapter'):
            high=grouped[(task,arm,768)]
            low=[indexed[(r['packet_id'],220)] for r in high]
            delta=dict(task=task,arm=arm,n=len(high),difference='768 minus 220',raw={},final={})
            delta['fallback_reductions']=sum(bool(l['fallback']) and not h['fallback'] for l,h in zip(low,high))
            delta['new_fallbacks']=sum(not l['fallback'] and bool(h['fallback']) for l,h in zip(low,high))
            for stage in ('raw','final'):
                for metric in ('faithfulness','ar','ar_without_question_lead'):
                    pairs=[(l,h) for l,h in zip(low,high) if l[stage].get(metric) is not None and h[stage].get(metric) is not None]
                    delta[stage][metric]=stats([h[stage][metric]-l[stage][metric] for l,h in pairs],[h['source_group'] for l,h in pairs])
            differences.append(delta)
    identity=[]
    for task in ('task2','task3'):
        relevant=[p for p in packets if p['intended_task']==task and p['arm']=='oracle_task']
        for cap,answers in ((220,baseline),(768,outputs)):
            identity.append(dict(task=task,cap=cap,n=len(relevant),identical_final=sum(
                answers[p['packet_id']]['final_answer']==answers[p['packet_id'].replace('__oracle_task','__oracle_no_adapter')]['final_answer'] for p in relevant)))
    return dict(designation='Fixed-cap post-hoc diagnostic on exposed queries; not independent confirmation',
                groups=groups,paired_cap_differences=differences,adapter_final_identity=identity,
                all_220_prefixes_identical=all(r['original_220_token_prefix_identical'] for r in outputs.values()))
