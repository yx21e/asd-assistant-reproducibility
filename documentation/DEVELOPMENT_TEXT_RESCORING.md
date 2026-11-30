# Development configurations: Table 3 text rescoring

## Scope

This package contains all 308 retained responses across the 13 Table 3
configurations. There are 68 distinct question strings. This is a replay of
the recorded evaluation, not a new or independent test set.

The available inputs support all 308 AR and 308 Faithfulness calculations.
Every metric is recomputed from the answer, question and selected evidence;
stored scores are comparison targets, not substitutes for computation.

The Reference consistency check configurations contain all 20 Task 2 and
28 Task 3 queries. Full runs capture routing, retrieval, judge requests and
responses, generator input token IDs, raw generation, final answers and scores.
Offline replays with recorded judge responses regenerate identical traces,
answers, evidence and scores. PIPELINE_VERIFICATION.json links each distributed
answer and context hash to these runs. Full-pipeline verification was performed
locally; the public commands below recompute saved-answer metrics, not training.

These two complete configurations replace configurations whose original judge
traces were incomplete. They do not reconstruct the missing original requests.
The other 260 Table 3 responses and all additional development configurations
are unchanged. Query membership, ordering, runtime and scoring functions remain
fixed; no observation is selected or dropped based on its score. Earlier result
versions remain in repository history.

The other selected contexts are deterministic reconstructions using run-bound restored
code and retained indices. The prediction files did not record original
selected-context hashes. Code restoration was verified by replaying recorded
edits forward to the retained snapshot. Matching scores are a consistency
check, not a substitute for the missing original context logs.

The Task 3 initial-synthesis configuration uses MiniLM-L6-v2. Other
configurations use BGE-base-en-v1.5. The scorer checks the exact retained
encoder files, configuration-specific function bodies and scoring modes.
It does not apply one current evaluator indiscriminately to all configurations.

## Source access

DISTRIBUTION.json records the selected-context and source-root counts.
Reviewed numeric templates and previously cleared excerpts are distributed
directly; other source records are obtained locally from PubMed through exact
source-offset and answer recipes. Acquisition accepts only exact SHA256 matches.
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
    python -B scripts/rescore_development_text.py --inputs development_inputs --bge-dir /path/to/bge/snapshot --minilm-dir /path/to/minilm/snapshot --out development_scored --device cpu

Acquisition uses public NCBI records. Scoring is offline, calls no paid API,
and generates no replacement answer. The default command requires complete
inputs. The compatibility flag --available-only never fills missing values
or converts a partial mean into a full-configuration mean.

## Outputs

RESCORED.jsonl contains all 616 calculated metric values. TABLE_3.json contains
13 complete Faithfulness/AR mean pairs. REPORT.json checks all 26 printed
metric cells and records exact input hashes and differences at 1e-6 tolerance.
Missing contexts, changed answers or scorers, duplicate identities, incomplete
configurations and score disagreements cause failing checks.

The source record label Primary outcome scoring maps to the paper label
Retained reporting configuration. Concise evidence summary A maps to Concise
evidence summary. These are display-label mappings only; data and scoring
remain unchanged. CSR/CVR, other experiment scopes, fresh model execution and
whole-paper completeness are not certified by this Table 3 increment.
