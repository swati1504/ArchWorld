# Final report review — 29 November 2026

Subsequent requested edit: all six proposal references are now cited in the paper,
with a brief related-work paragraph. The AI-assistance paragraph was removed from
the paper at the user's request. The report remains 13 pages. The checklist below
records the preceding review; this later edit supersedes its bibliography and
disclosure changes.

The user explicitly authorized factual corrections throughout the team report.
This supersedes the earlier instruction to preserve the supplied team sections.
The original section hashes remain in the delivery provenance, alongside the
reviewed section hashes. Experimental outputs have not been changed.

## Corrections

- Limit the abstract and conclusion to the tested cohorts and distinguish observed
  mean changes from evidence of a reliable improvement.
- Correct the Pass-1 entropy definition to normalized mean per-head entropy over
  sampled patch queries, matching `pass1_signals/features.py` and
  `pass1_signals/extract_features.py`. Explain the supplied anchor labels and the
  distinct attention conventions of feature extraction and the intervention hook.
- Distinguish the masked-query gradient objective from the all-query acceptance
  statistic in `intervention/models/vggt/loss.py`.
- Correct the drift filter to require valid depths in both predictions, the count
  of 13 displayed methods, the three-strength test sweep, and the reason one
  development landmark was excluded.
- Correct the development-summary contradiction: p75 has lower leave-one-out
  regret than the median (1.02304 versus 1.02587).
- Recompute drift results at full precision. The frozen rule raises mean error
  by 1.40508%. The post-hoc p90 and share-above-10% summaries lower it by only
  0.01425% and 0.00960%. Their four-decimal table entries round to 0.0632.
- Correct the two-choice oracle headroom to 1.33353%. Retrospective median-threshold
  optimization lowers mean error by 0.09397%; it uses test outcomes and is explicitly
  not an achieved held-out result.
- Replace causal interpretations of correlations with associations or labeled
  hypotheses. Remove the unqualified power estimate and claims that per-landmark
  scoring noise proves why a cohort-level selector failed.
- Define the reference for failure-concentration percentages and distinguish
  anchor-masked update norms from full-token norms.
- State the limits of bootstrap resampling a deliberately selected cohort, and
  acknowledge that the proposed layer-subset ablation and matched runtime/memory
  comparison are not reported.
- Remove unused bibliography entries from the rendered report, cite SAM 3 where
  used, shorten repetitive closing prose, and add factual AI-use attribution.

## Evidence and checks

`review_report_metrics.py` recomputes the drift audit from the two unchanged CSV
snapshots in `provenance/review_inputs/`. Its output is recorded in
`provenance/final_review_metrics.json`. These are analyses of existing results,
not new inference or new confirmation experiments.

The earlier full CPU check reproduced all 30 Point 3 analysis CSV tables and core
JSON summaries. Those analyses and their underlying scores are unchanged by this
review. The revised 13-page PDF compiles without undefined references/citations or
overfull boxes. All pages were visually reviewed. The final PDF and ZIP are
fingerprinted and checked by `verify_package.py`.

The original proposal was checked for scope. The course's general submission
guidance requests attribution of non-trivial GenAI use. The review added this
attribution, and the subsequent user edit removed it from the paper. A
project-specific final-report grading rubric and page limit were not
available in the reviewed materials; this review does not certify a grade or
replace checking the current assignment instructions.

Remaining research limitations are explicit: small/nonrandom cohorts, sparse
anchor groups, incomplete semantic mask review, a single structured-study split
and seed, and no demonstrated general superiority over unmodified VGGT.
