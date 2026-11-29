# Supplementary development text rescoring

Supplement Table 10 contains eleven further configurations: seven Task 2
configurations with 20 responses each, and four Task 3 configurations with
28 responses each. Its 252 response records contain 86 distinct question
strings. These are development diagnostics, not 252 independent test questions
or controlled causal ablations. The thirteen Main Table 3 configurations
remain a separate scope.

The retained prediction files did not store selected-context logs. Runtime
source states and explicit launch settings were recovered from the recorded
edits and verified by a 137-transition forward/reverse roundtrip. Retrieval
replay stops before answer generation. The resulting 292 selected contexts
are deterministic run-bound reconstructions, not recovered original logs.
The scoring functions are AST-identical to their configuration-bound sources.

## Run

Use the scoring environment and pinned BGE-base-en-v1.5 snapshot described in
DEVELOPMENT_TEXT_RESCORING.md. MiniLM is not used in these eleven configurations.

    python scripts/acquire_primary_evidence.py \
      --inputs text_inputs/additional_development \
      --out /work/supplement_inputs --allow-network

    python scripts/rescore_development_text.py --scope supplement \
      --inputs /work/supplement_inputs \
      --bge-dir /models/bge-base-en-v1.5 \
      --out /work/supplement_scores

The acquisition step restores 255 source representations. The 72 distributed
roots comprise 57 unchanged previously reviewed records and 15 additional
project-generated numeric templates checked against a fixed grammar and
their original index rows. Other source text is fetched locally, hash-checked
and not redistributed. Every answer is represented as
a source-offset recipe with generated literals screened against indexed
evidence; source article prose and restricted database prose are not added.
Two NACC1 wrapper variants retain the exact project-added supplement annotation,
bound to the original index metadata in RIGHTS_REVIEW.json.

The scorer recomputes 252 Faithfulness and 252 AR values from the acquired
texts, then checks all eleven means and all 22 printed metric cells. Expected
scores are assertions, not replacement values. Outputs include RESCORED.jsonl,
TABLE_S10.json and REPORT.json. There is no answer generation, training or
paid model call. The default command without --scope still targets Main Table 3.

This completes the supplementary development scoring scope. It does not
resolve the two missing judge traces in Main Table 3, the separate external
direct-answer inputs, numerical-prose completeness or fresh end-to-end model
execution. The whole-paper completeness gate remains false.
