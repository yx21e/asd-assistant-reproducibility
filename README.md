# ASD-Assistant: paper reproduction

This repository provides one paper-indexed entry point for the computational
results of ASD-Assistant. Navigation is organized by experiment purpose:
structured lookup, retrieval controls, source-bound model comparisons, evidence
settings, query-bank diagnostics, and figures.

## Run the paper check

Use Python 3.13 for the tested locked environment.
All replay runs are offline and need no model API key or GPU.

    python -m pip install -r requirements-paper-lock.txt
    python -B scripts/reproduce_paper.py --out reproduced --render

Choose a new output directory for every run. The command checks current-paper
numbering and numerical table parity, runs the component regression tests,
reaggregates supplied records, renders the four numerical figures, and restores
the exact vector system diagram. Logs,
computed tables and REPORT.json are written to the output directory.

**Full-paper coverage is not yet complete. The command intentionally exits with
failure while an item remains unresolved.** It must not be described as a
successful end-to-end reproduction. To inspect the verified available subset:

    python -B scripts/reproduce_paper.py --out reproduced_subset --render --available-only

This explicit subset option does not change full_paper_complete in the report.
See documentation/PAPER_REPRODUCTION.md and paper_results/inventory.json for
current coverage: 39 tables and five figures, including nonexperimental items.

## Experiment inputs

The external structured-query results also have a text-only replay:

    python scripts/rescore_external_task1.py --out task1_text_check

It recomputes 720 metric values from 240 answers and 60 reference queries,
preserving the six provider/request-regime rows in the reviewer response.
See documentation/EXTERNAL_TASK1_TEXT_RESCORING.md. No API or model is needed.

| Purpose | Inputs and implementation |
| --- | --- |
| Structured lookup | paper_results/data/task1/ contains all 1,200 logged verification rows |
| Expert assessment | expert_assessment/ contains de-identified numerical ratings and replay for Supplementary Tables 30-36 |
| Retrieval controls | evidence/matched/ contains 594 paired configuration records |
| Source-bound model comparison | prospective_20261126/ contains 1,416 primary outcome records and the output-cap diagnostic |
| Evidence settings | paper_results/data/evidence_settings.json contains 224 score rows and 224 lexical-count rows |
| Query banks and diagnostic analyses | evidence/historical/ and evidence/new_question/ retain their existing identifiers |
| Training/query overlap | paper_results/data/overlap/ contains 51,855 row identities from the declared banks |
| Configuration records | paper_results/data/configuration/ contains trainer-summary projections and metadata-line digests |
| Paired output identity | paper_results/data/output_identities.json contains exact-string fingerprints, not answer text |
| Numerical prose checks | scripts/replay_result_claims.py checks named statements against computed results |
| Narrative records | scripts/replay_narrative_records.py recounts corpus, routing, output-identity and prompt-retention records |
| Parameter checks | scripts/replay_method_records.py checks recorded settings, 748 actual API requests and evaluator expressions |
| Assertion locations | paper_results/prose_coverage.json links paper locations and paragraph hashes to executed checks |
| Text rescoring | scripts/rescore_primary_text.py uses exact retained answers/evidence and the pinned embedding assets |
| Matched text rescoring | scripts/rescore_matched_text.py recomputes Table 1 metrics, including CSR/CVR, from exact acquired inputs |
| Plot calculations | scripts/derive_plot_values.py computes plotted scores, threshold rates and topic-hit rates from query records |
| Runtime inspection | code_inspection/ contains the retained generation, retrieval and evaluator code |
| Paper assertions | paper_results/inventory.json maps each compiled table/figure to its inputs and expected cells |

Stable underlying paths are retained so existing scripts and citations keep
working. The unified entry point uses purpose-based names rather than treating
these datasets as interchangeable versions of one experiment. Actual task,
scoring, evidence-access, and configuration differences remain documented.

## What is and is not reproduced

Statistical replay calculates reported summaries from saved query-level scores,
counts and decisions. Structured-lookup aggregates now come from the complete
logged verification trace, not just the reported summary. For the eight evidence
settings, grounding and topic-anchor sufficient counts were recomputed locally
from retained answers and contexts; the distributed artifacts contain only
numeric fields. Their Faithfulness and AR fields are retained per-query scores.
Expected paper cells are assertions, not inputs for generating outputs.

This is distinct from recomputing every metric from answer/source text or
rerunning all model training and inference. Full context/answer text, weights,
indexes and some original execution records are not distributed. Query/ID
overlap is recalculated from identity sets, and all six recorded index counts
are checked against per-row digests. Configuration verification is not training
or index reconstruction. A complete executable mapping of numerical prose is
also unfinished, although named result assertions now cover source-bound means,
paired intervals, output-identity comparisons, cap diagnostics, development means,
routing and source-withholding diagnostics (126 result assertions, 50 record
assertions and 39 parameter/source assertions). The paragraph ledger is an
explicit mapping aid, not a claim that every sentence is fully verified.
These gaps remain
visible and keep the full-paper gate closed. Unavailable data are not replaced
with fabricated rows or reconstructed requests presented as originals.

The expert-assessment replay uses the completed human ratings, not inferred
labels from automated checks. Existing data and
provenance files retain their scientific meanings and checksums. No permission
to redistribute third-party text or model assets is inferred; see
RIGHTS_AND_SCOPE.md. Manuscript drafts, reviewer correspondence, credentials
and private configuration are not included.

The system diagram is a retained vector asset, copied with exact checksum
verification rather than presented as a newly generated experimental result.
The original editable drawing script is not supplied.

## Recompute metrics from text

See documentation/TEXT_RESCORING.md. The complete local primary-comparison
bundle has passed 11,328 metric comparisons across 1,416 raw/final answer
records with maximum absolute difference below 0.00000024. This validates
saved-answer scoring, not fresh training or answer generation.

Public text availability is a separate question. text_inputs/primary/ contains
only source-reviewed excerpts and authorized model outputs that pass the
documented copied-text screen. Its DISTRIBUTION.json states exact availability.
Other evidence is represented by identifiers, hashes and a local acquisition
tool. No absent answer or changed source is silently replaced to force a pass.

The verified acquisition run restores all 651 primary contexts. Together with
the released answer/query recipes, this enables exact text rescoring of all
1,416 primary response records without importing private evidence. All 11,328
metric comparisons passed. Other experiment text scopes, citation-metric raw
inputs and fresh execution remain separate completion requirements.

For the matched retrieval comparison, documentation/MATCHED_TEXT_RESCORING.md
provides the acquisition, text-scoring and bootstrap commands. They cover all
594 responses for 198 queries, including exact task-scoped citation records.
The recomputed metrics generate Table 1 and feed its paired intervals and
weight-sensitivity summaries without substituting stored scores.

For Table 3 development configurations, see
documentation/DEVELOPMENT_TEXT_RESCORING.md. Exact acquired inputs support
all 308 AR and 308 Faithfulness calculations across 13 configurations. All
26 printed metric cells are checked against recomputed values. The two
Reference consistency check configurations have complete, hash-bound
router/retrieval/generation logs and verified offline pipeline replays;
PIPELINE_VERIFICATION.json links their 48 records to the distributed inputs.

For the eight evidence settings in Supplement Table 12, see
documentation/SETTINGS_TEXT_RESCORING.md. The text-scoring command preserves
the separate paper and lexical evaluation streams: 224 responses each over
the same 28 questions. It recomputes Faithfulness/AR, grounding and topic-anchor
recall, then verifies all 32 table cells and the corresponding plot values.
These diagnostics are not a new independent test set.

For the four synthesis analysis banks (20/100 Task 2 and 28/98 Task 3), see
documentation/SYNTHESIS_BANK_RESCORING.md. Exact input links reuse the matched
and development evidence packages, with 103 source-offset bibliography
records for the curated sets. The scorer recomputes all four metrics and
feeds the statistical checks from its own outputs, including citation-unit
counts, bootstrap summaries, subgroups, thresholds and error rates.
paper_results/replay_coverage.json maps all 44 table/figure items to their
actual verification level; a numeric count check is not labeled as fresh
model execution.

For Supplement Table 10's eleven additional configurations, see
documentation/ADDITIONAL_DEVELOPMENT_RESCORING.md. The explicit supplement
scope restores 252 responses and checks all 504 Faithfulness/AR values and
22 printed metric cells from acquired text. It preserves the separate main
development scope and uses configuration-bound scoring functions, not current
defaults. This diagnostic set is not a new independent benchmark.

For Supplement Table 24, documentation/NEW_QUESTION_TEXT_RESCORING.md provides
the public acquisition and scoring commands for 32 questions across four
conditions (128 responses). Original selected-context logs bind every answer
to its evidence. The scorer retains misroutes, recomputes six metric fields
per response, and verifies all eight table rows and 24 paired intervals.

For Supplement Table 29, documentation/EXTERNAL_DIRECT_TEXT_RESCORING.md
provides text rescoring of 650 synthesis responses over 130 questions. The
four diagnostics generate all ten table rows and 64 paired intervals from
computed scores. External answers are scored against retrospective local
reference contexts, not contexts supplied to those providers during generation.
The separate request index preserves 362 saved system/user prompt pairs and
explicitly identifies 398 missing pairs. It does not claim complete original
HTTP payloads or fresh inference. External Task 1 text replay is provided
separately by scripts/rescore_external_task1.py, as described above.

## Expert-assessment replay

    python scripts/replay_expert_assessment.py --out expert_check

This checks the 600 anonymous expert ratings, answer-level fractions,
three-expert and method means, and 144 rank correlations, then reproduces all
150 rows of Supplementary Tables 30-36. Published confidence intervals remain
frozen rather than being re-estimated by this command. No expert identities,
timing records, private annotation text or manuscript prose are distributed.
See expert_assessment/README.md for the exact numerical scope.
