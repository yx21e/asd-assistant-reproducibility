# Direct-answer synthesis diagnostics

## Scope

Supplement Table 29 contains five systems over 60 Task 2 and 70 Task 3 questions:
650 responses in total. Its ten rows report retrospective reference support,
question-lead relevance and relevance with the question lead removed. The
additional equal-unit support diagnostic and paired intervals are also checked.
This is not an evidence-matched generation experiment. Reference contexts were
used retrospectively to score external direct answers; the external providers
did not receive those contexts. System, model, returned-model and origin fields
remain separate, and incomplete or mixed inference regimes are not pooled.

## Run

Install the text-scoring dependencies described in TEXT_RESCORING.md and acquire
the pinned embedding model described in paper_results/text_scoring_model.json.
Use a new output directory for every command.

    python -B scripts/acquire_primary_evidence.py --inputs text_inputs/external_direct --out acquired_external --allow-network
    python -B scripts/rescore_external_direct.py --inputs acquired_external --embedding-dir /path/to/pinned/bge --device cpu --out rescored_external

The first command retrieves 474 exact source representations. The scorer
reconstructs 405 selected contexts, 149 source-offset answers and 501 screened
literal model answers. There are 120 unchanged, previously reviewed source
roots distributed with this scope. Other article text remains acquisition-only;
missing or changed text is not silently substituted. Copied-text screening
checks 12-token overlap against the acquired matched evidence, not unknown
sources. See RIGHTS_REVIEW.json and answer_review.json.gz for the audit scope.

The scoring closure retains the exact function ASTs recorded in
SOURCE_PROVENANCE.json. Its bootstrap uses 5,000 resamples and seed 20261113.
Normalized BGE embeddings are pre-encoded in batches of 16. The computed scores,
not stored target scores, feed every summary and paired interval.

REPORT.json reports 2,600 metric and 1,300 diagnostic comparisons.
TABLE_S29.json contains computed means and 32 paired contrasts, including 64
query-level and macro-cluster intervals. All 30 printed metric cells and 262
summary/table/statistic assertions are checked. Floating-point comparisons use
absolute tolerance 1e-6. CSR and CVR are not part of this diagnostic.

## Saved Prompt Availability

The full external record index contains 760 responses, including 240 Task 1
responses outside the text-scoring scope above. original_requests.json.gz holds
362 saved system/user prompt pairs. The remaining 398 pairs are absent and are
not reconstructed. These prompt pairs are not evidence that complete original
HTTP payloads, generation settings or provider execution environments survive.
request_availability.json.gz binds every external record to its source, query,
answer and available-prompt hashes.

This increment performs no paid API calls, generates no new answers and does
not replay external Task 1 text scoring. It closes this synthesis diagnostic's
saved-text scoring scope, not full-paper training/inference reproducibility.
