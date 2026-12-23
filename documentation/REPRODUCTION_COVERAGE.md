# Paper reproduction coverage

This index follows the current compiled paper, not an earlier table numbering.
It is aligned with manuscript round_0036: 39 tables and five figures.
Expected cells are validation targets only. Replay inputs are the recorded
query-level values/counts; a successful subset is not a full-paper pass.

| Paper item | Computational route | Scope |
| --- | --- | --- |
| main figure 1 | development_statistics | reconstructed numeric panels |
| main table 1 | development_statistics | saved score replay |
| main table 2 | source_bound_comparison | saved score replay |
| main table 3 | development_statistics | saved score replay |
| main figure 2 | development_statistics | rendered |
| main figure 3 | conceptual_diagram_asset | retained vector asset |
| supplement table 1 | development_statistics | synthesis count replay task1 summary only |
| supplement table 2 | overlap_and_configuration | hashed identity intersection |
| supplement table 3 | query_banks | counts and exclusions |
| supplement table 4 | overlap_and_configuration | configuration record verification |
| supplement table 5 | overlap_and_configuration | metadata row recount |
| supplement table 6 | development_statistics | saved score replay |
| supplement table 7 | development_statistics | saved score replay |
| supplement table 8 | development_statistics | saved score replay |
| supplement table 9 | development_statistics | saved score replay |
| supplement table 10 | development_statistics | saved score replay |
| supplement table 11 | development_statistics | saved score replay |
| supplement table 12 | evidence_settings | per record replay |
| supplement figure 1 | development_statistics | rendered |
| supplement table 13 | development_statistics | saved score replay |
| supplement table 14 | development_statistics | saved score replay |
| supplement table 15 | development_statistics | saved score replay |
| supplement figure 2 | development_statistics | rendered |
| supplement table 16 | development_statistics | saved score replay |
| supplement table 17 | development_statistics | saved score replay |
| supplement table 18 | development_statistics | saved score replay |
| supplement table 19 | development_statistics | saved score replay |
| supplement table 20 | development_statistics | saved score replay |
| supplement table 21 | development_statistics | saved score replay |
| supplement table 22 | development_statistics | saved score replay |
| supplement table 23 | Unresolved / nonexperimental | qualitative taxonomy |
| supplement table 24 | development_statistics | saved score replay |
| supplement table 25 | development_statistics | saved score replay |
| supplement table 26 | source_bound_comparison | saved score replay |
| supplement table 27 | source_bound_comparison | saved score replay |
| supplement table 28 | source_bound_comparison | saved score replay |
| supplement table 29 | development_statistics | saved score replay |
| supplement table 30 | expert_assessment | method means and frozen intervals |
| supplement table 31 | expert_assessment | per-rater means and frozen intervals |
| supplement table 32 | expert_assessment | recomputed rank correlations and frozen intervals |
| supplement table 33 | expert_assessment | retained agreement statistics |
| supplement table 34 | expert_assessment | retained section summaries |
| supplement table 35 | expert_assessment | recomputed relevance correlations and frozen intervals |
| supplement table 36 | expert_assessment | recomputed citation-summary means |

## Remaining completion gates

- Numerical prose: explicit assertions cover primary source-bound results and key diagnostics, but the complete statement-to-input mapping is unfinished.
- Text-based metric recomputation and fresh training/inference require additional answer/context, model/index and execution assets.

## Verified record checks

- Supplement Table 2: exact-question and ID overlap is recomputed by hash-set intersection across 51,855 declared-bank records.
- Supplement Table 4: saved trainer-summary fields and input limits are checked, not a training rerun.
- Supplement Table 5: six metadata inventories are recounted from line digests; this is not a vector-index rebuild.
- Main Figure 3: the exact conceptual vector PDF is restored and checksum-verified; it is not a numerical plot.
- Numerical prose: 126 result checks, 50 identity/count checks, 39 parameter/source checks and 590 expert count/mean/correlation assertions are executed. The paragraph index links relevant checks but does not certify every sentence.
- Expert assessment: 600 de-identified ratings cover 200 answers and 40 questions. Replay verifies 3,600 answer fractions, 2,200 three-expert means, 440 method means and 144 Spearman correlations, then regenerates all 150 rows in seven tables. Confidence intervals, agreement statistics and section summaries are retained outputs, not recomputed estimates. Human judgments are not regenerated.
- Source alignment: the index binds all 44 items and 141 candidate paragraph locations to 52 current LaTeX input files using hashes. No manuscript body text is distributed; the optional local-source check verifies the actual files when available.
- Primary text scoring: all 1,416 local response records passed 11,328 raw/final metric comparisons at tolerance 1e-6. Public text availability is separately rights-gated.

The 1,200-row structured-lookup trace and eight evidence-setting record sets
are included under paper_results/data. Query-bank sizes and curated-gene
exclusion are independently checked. Figure values are derived from the
numeric artifacts; exact pixel/font identity is not claimed.

Use scripts/reproduce_paper.py as the entry point. It always records the
remaining gates in REPORT.json and fails by default when any remain.
The explicit --available-only option is for inspecting the supported subset.
No missing observation is imputed and no evaluator or paper result is changed.

The numerical/configuration verification covers 38 tables. Supplement Table 23
is a qualitative taxonomy and is not counted as a numerical experiment. Four
figures are rendered from recorded numerical artifacts; the fifth is an exact
retained conceptual vector asset. This is separate from fresh model execution.

To validate a local copy of the current manuscript without distributing it:

    python scripts/verify_manuscript_alignment.py --paper-root /path/to/paper --out source_check

## Matched-comparison text replay

The separate command chain in MATCHED_TEXT_RESCORING.md now recomputes all
594 matched responses, including CSR/CVR, from acquired exact text inputs.
It generates Main Table 1 and feeds the related paired intervals and weight
sensitivity summaries. This availability is separate from the offline
statistical replay above; other experiment text scopes remain unfinished.
