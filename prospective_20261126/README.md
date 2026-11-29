# Prospective-study numerical replay

This companion artifact covers the new study reported in manuscript round_0023
and reviewer response v011 for Quantitative Biology QB-2026-0086. It is separate
from the repository's historical results. No historical file or result is replaced.

## What is reproduced

- All 1,416 expected primary outcomes for 47 Task 2 and 100 Task 3 questions,
  across available/withheld evidence and the recorded configurations.
- All 28 configuration/condition summaries and 26 paired contrasts, including
  raw/final scores, source-cluster bootstrap intervals and explicit coverage.
- Eight rows of the fixed output-cap diagnostic: 40 reused 220-token outputs
  and 40 additional 768-token outputs, not 80 independent new questions.
- The numerical rows of main Table 2 and Supplement Tables 26, 27 and 28.

The single empty Claude response remains in the expected-outcome denominator
and is excluded from score means. No value is imputed. The four external models
share the visible input of the supplied-task local arm, not the end-to-end arm;
native generation budgets differ. Withholding removes designated sources, not
all possibly related evidence. The diagnostic is post-hoc on exposed questions.

## Run

Use Python 3.10+ and NumPy 2.1.3 (the tested NumPy version). No GPU, API key,
network access or model weights are needed. From this directory:

    python -B scripts/reproduce.py
    python -B -m unittest discover -s tests -v

The first command checks the sealed file hashes and schema, recomputes summaries
and paired intervals with the retained aggregation functions, verifies every
reported table row and writes CSV tables plus a verification report under replay/.
Use --output with an unused directory to keep separate replay attempts. Original
data and expected summaries are not overwritten.

## Interpretation and scope

This is aggregation of saved numerical scores, not fresh answer generation or
recomputation of Faithfulness, AR, CSR or CVR from text. The scores keep their
original within-task definitions; they are not silently harmonized across tasks.
AR_content excludes the question restatement. Automatic evidence/citation checks
do not establish expert scientific support or human agreement.

The exported data omit questions, answers, source passages, bibliography text,
credentials, machine paths, model weights and optimizer artifacts. Source groups
retain bibliographic identifiers so the original cluster bootstrap can be replayed.
The query index is an ID/configuration index, not the full question bank. Final-answer
hashes allow checking diagnostic identity without redistributing answer passages.

The diagnostic's 220-token outputs were rescored in the original study. Comparison
against their primary scores uses the retained 1e-6 tolerance, not bitwise identity.
The full-unit baseline-check maximum is included as an archived numerical check;
the package directly rechecks the seven exported scalar metrics. Summary replay
against the same exported records uses a separate 1e-12 arithmetic tolerance.

Training and fresh-encoder reports under provenance/ are archived verification
evidence, not executions performed by this package. Full local artifacts and
historical provenance limitations remain separate from this numeric release.
See documentation/COVERAGE.md. No new scientific outcome was generated here.
