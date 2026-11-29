# New-study numerical replay access

The prospective_20261126 companion is additive. Historical files, results and
their original provenance are retained. The root historical replay entrypoint
and the companion entrypoint have separate scopes; neither certifies complete
historical or end-to-end reproduction.

## Included

- 1,416 expected primary outcomes from 47 Task 2 and 100 Task 3 questions.
- All available/withheld evidence conditions and recorded local/external arms.
- The one empty Claude response, included in coverage and excluded from means.
- 80 fixed-cap diagnostic records: 40 reused outputs and 40 additional outputs.
- Seven scalar scores for each raw/final output, exact retained aggregation
  functions, source-group identifiers, and source SHA256 values.
- Source-cluster bootstrap statistics, paired contrasts, four table-row references
  and 14 tests. Archived training/rescoring reports are identified as such.

The numerical reference tables correspond to the revised main Table 2 and
Supplement Tables 26-28. Old latex/tables files retain their historical numbering
and are not replaced with different studies under the same filenames.

## Not included or claimed

The companion does not distribute questions, answers, article passages, full
request traces, model weights, indexes, optimizer artifacts, reviewer letters,
manuscripts or credentials. Query identifiers are not full question-bank access.
Full new-study source artifacts remain separate; this release makes the numeric
replay subset accessible, not the entire experimental pipeline.

The seven scalar metrics retain their original task-specific definitions.
AR_content excludes the question restatement. Scientific entailment, expert
agreement, validated real conflicting-study pairs and foundation-pretraining
independence are not established by numerical replay.

The diagnostic's baseline rescoring uses the original 1e-6 agreement tolerance;
the archived maximum difference is about 2.38e-7. Reaggregation of each fixed
saved-score set uses a separate 1e-12 tolerance and was verified with zero
arithmetic difference. No values were changed to make the checks pass.

## Verification and reuse

Run the commands in the root README or the companion README. The companion
manifest checks its complete sealed inventory; the root manifest also covers
the added files. Output goes to an ignored replay directory. Use --output with
an unused directory for another replay; existing outputs are not overwritten.

Public visibility does not create a new open-source license. Existing
RIGHTS_AND_SCOPE.md continues to apply, including third-party rights and the
distinction between inspection access and unrestricted reuse permission.
