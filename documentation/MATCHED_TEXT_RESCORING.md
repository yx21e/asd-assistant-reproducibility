# Matched retrieval comparison: exact text replay

## Scope and inputs

This command chain recomputes the Table 1 metrics from 594 saved responses:
100 Task 2 queries and 98 Task 3 queries, each evaluated under three retrieval
configurations. It uses the original answers, selected contexts and task-scoped
citation lookup precedence. It does not generate replacement answers.

The package accounts for 1,183 selected contexts and 440 citation records.
There are 686 title/abstract source representations from 684 PMIDs and 203
project-generated numeric templates. The numeric templates match exact index
rows and contain no article prose or OMIM entry text. Article titles/abstracts
are acquired locally, not redistributed. Generated wrappers and bibliographic
indexing fields remain separate from the source prose.

Source-offset recipes reconstruct the exact answers and citation fields.
Every reconstructed string is hash checked. Citation lookup keys preserve the
original task-specific records rather than silently resolving a title or PMID
against a different corpus. No missing evidence is replaced by similar text.

## Commands

Use the pinned BGE snapshot and the metric environment described in
TEXT_RESCORING.md. Each output directory must be new.

    python -B scripts/acquire_matched_evidence.py --inputs text_inputs/matched --out matched_inputs --allow-network
    python -B scripts/rescore_matched_text.py --inputs matched_inputs --embedding-dir /path/to/pinned/snapshot --out matched_scored --device cpu
    python -B scripts/replay_matched_bootstrap.py --text-scores matched_scored/RESCORED.jsonl

Acquisition uses NCBI public records. Scoring is offline, does not call a model
provider API, and checks all pinned encoder files before execution. The scorer
recomputes Faithfulness, AR, AR without the question restatement, equal-unit
Faithfulness, grounding, context similarity, CSR and CVR. Citation metrics use
the retained paper_proxy configuration; these are automated measures, not
expert-adjudicated scientific validity labels.

## Outputs and verification

RESCORED.jsonl contains recomputed per-response values. TABLE_1.json contains
the six group means checked against the printed table. REPORT.json records
5,940 metric/count comparisons and 594 citation-diagnostic comparisons. The
observed maximum metric difference is below 0.0000003, with tolerance 1e-6.
CSR and CVR match exactly. Empty observed values are not invented or imputed.

The last command feeds all recomputed metrics into the retained bootstrap
analysis: 148 intervals and 832 numerical summary checks. Request/grouping
metadata and the seed, draw order, 5,000 resamples and quantile method stay
fixed. Float32 text rescoring is checked at 1e-6; the saved-score replay command
without --text-scores retains its original tighter tolerance. Printed paired
intervals must still agree exactly at the reported precision.

DISTRIBUTION.json, RIGHTS_REVIEW.json and ACQUISITION_VERIFICATION.json describe
the released fields and source access. This closes the matched comparison's
saved-answer text-scoring path, including CSR/CVR. It does not by itself provide
every other experiment's raw inputs or reproduce model training/inference.
