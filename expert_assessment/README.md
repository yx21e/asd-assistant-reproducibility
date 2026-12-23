# Expert-assessment numerical replay

Run from the repository root:

    python scripts/replay_expert_assessment.py --out expert_check

The command checks 600 de-identified ratings for 200 answers on 40 questions,
recounts 6,700 scientific-claim ratings, recomputes answer fractions,
three-expert means, 440 method-summary means and 144 Spearman correlations,
and renders Supplementary Tables 30-36. All 150 table rows are compared with
the manuscript's frozen table targets. A new output directory is required.

The confidence intervals and agreement summaries are the frozen analysis
outputs. This command preserves their published values; it does not rerun
their bootstrap procedures or generate new expert judgments. Undefined
correlations remain undefined. Human support is not automated Faithfulness.

DATA_MANIFEST.json records the input projections and checksums. The published
records use anonymous rater codes. Private annotation workbooks, profiles,
timing fields, evidence prose, citation explanations and source-access requests
are excluded. Original local records are unchanged. EXPECTED_TABLES.json
provides assertions, not inputs for computing the table values.

The main paper-reproduction command includes these checks automatically.
