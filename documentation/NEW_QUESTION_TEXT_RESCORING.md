# New-question diagnostic text replay

Supplement Table 24 contains 32 questions, 16 per intended task, each evaluated
under two retrieval policies and two source conditions. The resulting 128
response records are not 128 independent questions. All attempts remain in the
same scope, including 48 condition records whose actual route disagrees with
the intended task. They are scored using the intended-task definition.

## Inputs and sources

The retained output logs contain the exact selected contexts, final answers
and questions. SOURCE_PROVENANCE.json binds those strings and their order to
the original file hashes. The published scoring function is AST-identical to
the frozen source; all evaluator dependency hashes match the diagnostic's
runtime freeze. No answers, model parameters or scoring definitions change.

The package provides 15 reviewed source records, 35 screened model answers
and source-offset recipes for 93 answers. Other source text is acquired
locally through the supplied scripts. It is not redistributed as article prose.
The inputs require 176 acquisition roots and restore 209 selected contexts.
The query and answer recipes must reproduce their exact SHA256 identifiers.

One retained preprint abstract differs from its current PubMed representation.
Its acquisition recipe uses the explicit medRxiv version and linked PMC keyword
metadata. Source offsets recover the original formatting; inserted literals
contain only punctuation or whitespace, not source words. PMID/DOI linkage,
version and exact text hashes are checked. A changed source is not accepted
because it is semantically similar. PREPRINT_SOURCE_RECONSTRUCTION.json records
this representation check. It is not a new scientific result or score change.

## Run

Use the dependency environment described in TEXT_RESCORING.md and the exact
BGE snapshot listed in paper_results/text_scoring_model.json. Choose new output
directories. The acquisition command requires network access, but no API key.
It does not confer redistribution rights to downloaded source material.

    python scripts/acquire_primary_evidence.py --inputs text_inputs/new_question --out acquired_new_question --allow-network
    python scripts/rescore_new_question_text.py --inputs acquired_new_question --embedding-dir /path/to/pinned-bge --out scored_new_question --device cpu

Scoring runs offline and uses no generative-model or paid API calls. It
recomputes Faithfulness, AR, content-only AR, equal-unit Faithfulness, grounded
ratio and context similarity, for 768 comparisons. Stored values are assertions,
never substitutes for missing inputs. The float32 tolerance is 1e-6.

The recomputed scores feed all eight printed table rows, means, standard
deviations and 24 paired-bootstrap intervals (2,000 resamples per interval).
The table reports Faithfulness and content-only AR. Route/source-visibility
diagnostics are checked from retained logs, not inferred from text scores.

## Verification boundaries

REPORT.json and TABLE_S24.json record text-scoring and statistical checks.
verify_new_question_release.py checks the published package bindings without
claiming to execute live scoring. Unit tests reject altered input identities,
context order, scoring code, missing values and incorrect preprint linkage.
This closes this diagnostic's text-scoring scope, not fresh model inference,
retraining, expert validation or the separate remaining whole-paper gates.
