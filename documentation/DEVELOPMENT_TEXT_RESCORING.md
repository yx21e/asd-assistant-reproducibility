# Development configurations: Table 3 text rescoring

## Scope

This package contains all 308 retained responses across the 13 Table 3
configurations. There are 68 distinct question strings. This is a replay of
the recorded evaluation, not a new or independent test set.

The available inputs support all 308 AR calculations and 306 Faithfulness
calculations. Two responses lack the original external retrieval-judge inputs:
Task 2 example task2_IRF2BPL_2 and Task 3 example task3_realistic_17, both in
the Reference consistency check configuration. Their AR inputs are complete.
The corresponding Faithfulness cells remain unavailable in text replay; no
saved score is inserted in place of a recomputation.

Selected contexts are deterministic reconstructions using run-bound restored
code and retained indices. The prediction files did not record original
selected-context hashes. Code restoration was verified by replaying recorded
edits forward to the retained snapshot. Matching scores are a consistency
check, not a substitute for the missing original context logs.

The Task 3 initial-synthesis configuration uses MiniLM-L6-v2. Other
configurations use BGE-base-en-v1.5. The scorer checks the exact retained
encoder files, configuration-specific function bodies and scoring modes.
It does not apply one current evaluator indiscriminately to all configurations.

## Source access

There are 272 distinct selected contexts for the verified responses. Their
source-offset recipes and answer recipes depend on 264 base records: 40
reviewed numeric templates or previously cleared excerpts, and 224 records
obtained locally from PubMed. Acquisition accepts only exact SHA256 matches.
Missing or changed text is not substituted with a similar source.

No new article prose, full article, OMIM prose, private session transcript,
credential or model weight is distributed. Most responses contain copied
source spans; these spans are represented as offsets rather than public text.
RIGHTS_REVIEW.json records the numeric-template, generated-wrapper and indexing
metadata checks. Copied-text screening is limited to known supplied and cited
sources; it is not a guarantee about every possible external source.

## Commands

Use the metric environment in TEXT_RESCORING.md and the two snapshots pinned
in paper_results/development_scoring.json. Each output directory must be new.
Download the encoder snapshots separately; this package does not distribute
model weights. Both encoder directories are required, even for a GPU run.

    python -B scripts/acquire_primary_evidence.py --inputs text_inputs/development --out development_inputs --allow-network
    python -B scripts/rescore_development_text.py --inputs development_inputs --bge-dir /path/to/bge/snapshot --minilm-dir /path/to/minilm/snapshot --out development_scored --device cpu --available-only

Acquisition uses public NCBI records. Scoring is offline, calls no paid API,
and generates no replacement answer. The available-only flag acknowledges
the two unavailable Faithfulness inputs; it does not redefine the scope as
complete. Without this flag, the command returns a failing exit status after
writing the detailed incomplete-scope report.

## Outputs

RESCORED.jsonl contains calculated values, with null Faithfulness for the two
unresolved responses. TABLE_3.json contains all 13 AR means and 11 complete
Faithfulness means. The remaining two Faithfulness means are null, not means
over a smaller denominator. REPORT.json records all 614 available metric
comparisons and 24 printed metric-cell checks at 1e-6 floating-point tolerance.

The source record label Primary outcome scoring maps to the paper label
Retained reporting configuration. Concise evidence summary A maps to Concise
evidence summary. These are display-label mappings only; data and scoring
remain unchanged. CSR/CVR, other experiment scopes, fresh model execution and
whole-paper completeness are not certified by this Table 3 increment.
