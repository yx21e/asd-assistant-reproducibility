# External structured-query text scoring

Run from the repository root with standard-library Python 3.10 or newer:

    python scripts/rescore_external_task1.py --out /path/to/new/output

The replay scores 240 retained model answers on 60 structured queries, across
four providers. Six provider/request-regime rows remain separate. The eight
retained scoring functions are unchanged and AST-hash bound to their source.
All 720 Exact Match, token F1 and critical-token-recall values are recomputed
from answer/reference text. Saved values are comparison targets, not outputs.
Computed means reproduce the six response-table rows, 18 metric cells and six
sample counts in task1_external_summary.md.

Only the query and project-authored reference response are included from the
structured bank. Full source records and database prose are not distributed.
Any OMIM function: N/A. string is the existing empty-field marker, not an
OMIM entry. Model outputs are retained exactly; known-source overlap and
sensitive-content checks are documented in the input rights review.

This is output rescoring, not fresh provider inference, training reproduction
or expert validation. Original request availability is recorded separately in
the external-direct input index. Missing requests are not fabricated. No
network, embedding model, API account or paid call is needed for this replay.
