# Reproduction boundaries

| Component | Included/checked here | Not established by this release |
| --- | --- | --- |
| New main Table 2 | Reaggregate all five reported metrics and answer coverage from individual records | Fresh LLM generation or human scientific validity |
| Supplement Tables 26-27 | All configurations, both evidence conditions, raw/final statistics and paired intervals | Identical budgets across providers or complete evidence removal |
| Supplement Table 28 | Fixed-cap paired scores, fallback/stop counts and answer/token fingerprints | An independent test bank or an optimized recommended cap |
| Query bank | 147 IDs with task/source-group/stratum and withheld-condition membership | Full question text, expert gold or foundation-pretraining independence |
| Confidence intervals | Original source-cluster bootstrap: 2,000 draws, fixed seed 20261127 | Expert uncertainty or multiplicity-adjusted significance |
| Training | Source-hashed reports of completed primary/repeat training | Training runs in this package, cross-hardware identity or original historical optimizer logs |
| Per-answer metrics | Stored scores and source hashes retained | Fresh rescoring without answers, evidence and the fixed encoder |
| Source data and model access | Source-group identifiers and checksums | Redistribution clearance or delivery of complete text corpora/model assets |

All numerical generation is deterministic aggregation, not a substitute for
blinded expert assessment. Public access to this companion closes the numerical
replay subset only; it must not be described as publication of all new artifacts.

## Reconciliation

The primary export keeps all non-OpenAI rows from the original completed scoring
file and replaces every OpenAI row with its corresponding completed recovery
row. Keys are checked for exact one-to-one coverage. There is no selection by
score, no duplicate successful API call and no mixing of evaluator versions.
Source SHA256 values are recorded using project-relative artifact identifiers.

The cap diagnostic retains its own original rescoring values. Its full-unit
baseline comparison recorded a maximum absolute difference of approximately
2.38e-7, within the original 1e-6 tolerance. This release does not replace those
values with primary-run values. Per-record archived full-check maxima include
numeric diagnostic leaves whose answer/source text is not distributed; their
maximum is metadata replay, while the seven exported metrics are directly compared.

## Model names and conditions

Model identifiers in the records are the identifiers returned or recorded during
these runs, not claims about current model availability. Null local-model metadata
is preserved. Available versus withheld conditions, supplied-task versus inferred
task, and adapted versus base-generator configurations retain separate keys.
