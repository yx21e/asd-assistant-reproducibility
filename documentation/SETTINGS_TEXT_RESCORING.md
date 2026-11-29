# Evidence-settings text rescoring

## Evaluation scope

This package covers the eight Task 3 evidence settings used in Supplement
Table 12 and the corresponding plotted values. Each setting uses the same
28 questions. These are development diagnostics, not eight independent test
sets or a new 224-question benchmark.

Two retained evaluation streams are kept separate. Faithfulness and AR use
224 paper-evaluation responses. Grounding and topic-anchor recall use 224
lexical-evaluation responses with recorded selected contexts and topic inputs.
The two streams have matching answers, but that fact alone does not establish
the paper stream's selected evidence. Its contexts were independently replayed
using the original setting-specific retrieval code, index and environment flags.

The seven additional runtime source states were restored from recorded edits
and checked by forward replay to a retained source snapshot. The baseline
reuses the verified development configuration. Original batch loops were
resolved by their explicit variables and flag dictionaries; no new launch
parameters were guessed. Paper-scoring contexts are run-bound reconstructions,
not original context-log hashes, which those prediction files did not save.

## Commands

Use the metric environment and pinned BGE encoder described in
TEXT_RESCORING.md. Every output directory must be new.

    python -B scripts/acquire_primary_evidence.py --inputs text_inputs/settings --out settings_inputs --allow-network
    python -B scripts/rescore_settings_text.py --inputs settings_inputs --embedding-dir /path/to/pinned/bge/snapshot --out settings_scored --device cpu

Acquisition accepts exact source hashes only. Scoring is offline and uses
configuration-bound, AST-identical function bodies. It does not train models,
generate replacement responses, call paid APIs or optimize the scores.

The public package contains authorized generated output and reviewed source
recipes. Restricted or uncleared source prose stays in locally acquired
records. Recipes reconstruct quoted spans at exact offsets. No full articles,
private session transcripts, credentials or model weights are distributed.
The known-source quote screen is not a guarantee about unknown external sources.

## Verification outputs

RESCORED.jsonl preserves each record's stream. TABLE_S12.json computes eight
setting summaries using the original 28-response denominator for each stream.
REPORT.json verifies 448 Faithfulness/AR values, 896 lexical sufficient counts,
448 lexical ratios, 32 printed table cells and 32 corresponding plot values.
Missing evidence or changed inputs cause a failure rather than imputation.

This increment concerns the evidence-settings diagnostics. It does not close
the two unresolved development retrieval-judge cases, other experiment input
requirements, numerical-prose coverage or fresh training/inference reproduction.
Whole-paper completeness remains a separate requirement.
