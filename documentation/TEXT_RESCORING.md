# Exact-text metric recomputation

## Scope

The primary-comparison scorer recomputes Faithfulness, AR, AR without the
question restatement, and equal-unit Faithfulness for raw and final outputs.
It calls the exact retained score_answer function and evaluator modules.
It does not retrain the generator, request new model answers, or recompute
CSR/CVR. The statistical paper command still replays those citation metrics
from the complete numerical records.

The complete local input set has 1,416 records. All 11,328 metric comparisons
passed at absolute tolerance 1e-6. The largest difference was approximately
2.3842e-7. Null scores for the observed empty response were preserved, not
converted to zero. This evidence is saved in LOCAL_RESCORING.json; it does
not prove all of those text inputs are publicly distributed.

## Inputs and rights

text_inputs/primary/DISTRIBUTION.json reports the actual released coverage.
answers.json.gz contains identifiers and exact output hashes for every row;
a withheld raw_answer/final_answer field is absent, not an empty response.
Copied spans instead have exact source-offset reconstruction recipes. These
recipes contain positions and case transformations, not the source passage.
Once exact evidence is obtained locally, the scorer reconstructs the original
answer and checks its hash before scoring. It does not generate another answer.
contexts.json.gz contains 59 cleared excerpts with article-specific attribution
and license URLs, plus 27 project-generated numerical evidence templates.
The templates were matched to exact index rows and a fixed numeric grammar;
they contain no article prose or OMIM entry text. INPUT_REVIEW_EXTENSION.json
records this separate content/provenance check. evidence_index.json.gz accounts
for every required context.

Source review requires an explicit CC BY or CC0 article license, matching PMID,
and title/abstract provenance. Other licenses are not automatically rejected
as unlawful; they are held for separate review. Composite evidence and text
that cannot be matched remain unpublished. Generated outputs are user-authorized
and screened for shared 12-token sequences with unreviewed supplied evidence.
This conservative screen is not a guarantee about every possible source.
It can also hold bibliographic or boilerplate phrases for further review.

The obsolete PMC OA Web Service is not used. Rights review follows current
PMC dataset guidance and retrieves article XML through E-Utilities. No
article full text, API credential, restricted database dump or model weight
is included in the release.

## Acquire exact evidence locally

    python -B scripts/acquire_primary_evidence.py --inputs text_inputs/primary --out local_inputs --allow-network

The command downloads PubMed records to the chosen local directory and fetches
PMC XML for one explicitly mapped abstract. It applies recorded context-format
variants and accepts a result only when its SHA256 matches the retained context.
It does not distribute those downloaded files. Frozen keyword/category metadata
for two records is separate from their locally acquired article prose.
Changed or unavailable abstracts, supplemental passages and composite contexts
remain listed as missing. Existing legally obtained contexts can instead be
supplied through --additional-contexts (a JSON gzip list of text/hash records).
The scorer can reconstruct held quoted spans after their exact source contexts
have been acquired; any remaining missing context still prevents that row.

The acquisition check restored all 651 exact contexts without a private context
import. All 147 questions and 2,832 raw/final answer strings match the retained
inputs exactly. Disjoint text-scoring checks cover all 1,416 response records
and 11,328 metric comparisons with no mismatch at tolerance 1e-6. The evaluator,
encoder revision and expected numerical results are unchanged.
ACQUISITION_VERIFICATION.json records the source requests and verification scope.
This completes primary saved-answer Faithfulness/AR rescoring access, not every
experiment's raw-text scoring or fresh model execution. Future source changes
remain detectable: a similar or edited source never substitutes for an exact one.

## Run exact scoring

Use the recorded metric environment in environment_versions.json with
platform-appropriate PyTorch. The pinned embedding model is
BAAI/bge-base-en-v1.5 at revision a5beb1e3e68b9ab74eb54cfd186867f64f240e1a.
Obtain it under its own terms and supply its local snapshot directory. Every
listed model file is checked against paper_results/text_scoring_model.json.

    python -B scripts/rescore_primary_text.py --inputs local_inputs --embedding-dir /path/to/pinned/snapshot --out text_recomputed --device cpu

Scoring is offline and makes no paid calls. By default, missing exact inputs
stop execution before scoring. --available-only permits a declared subset;
--limit is a technical smoke check. Neither can produce a full-coverage claim.
The output directory must be new, and scores are never substituted from the
expected results to obtain agreement.

Full paper rescoring additionally needs the other experiment-specific text
bundles and citation metadata. Complete fresh execution also needs the
training, model/index and request assets described in FRESH_RUN.md. These
requirements are not removed by the successful primary-comparison check.
