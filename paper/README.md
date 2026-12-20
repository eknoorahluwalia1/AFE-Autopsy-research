# Publication draft status

The [manuscript](manuscript.md) is the full internal report. The [short draft](submission.md) follows a provisional venue's length and figure limits. See [submission preparation](submission-notes.md). The
study models selected ECG acquisition effects. It does not report a built AFE,
clinical validation, or a measured complete-system cost.

## Review and release

The integration branch collects scripts, aggregate results, figures, and run
notes from the experiment PRs so the manuscript can be reviewed against one
tree. The original PRs still need review. The integration PR is a draft and
does not mean those PRs have been merged.

- Review the independent experiment PRs #30, #32, #33, and #36. Review #44
  with #32, #34 and #35 with #33, and #37–#39 and #41–#43 with #36.
- Review the completed independent Gaussian-field analysis (#46) and the shared classifier
  bootstrap (#47). The classifier draft includes the earlier experiment stack.
- The integration includes the stacked PR trigger from #45 and an artifact
  audit. Check the hosted CI result for the final integration revision.
- Freeze the merged code and aggregates, then verify the manuscript and figures
  against that revision. See [reproduction notes](reproducibility.md).
- Confirm author names and order, affiliations, funding, conflicts of interest,
  contributions, and the institution's ethics determination. Select a venue and
  apply its format and reporting requirements. Create a versioned archive and
  record its permanent identifier.
- Ask a technical mentor or statistician to review the engineering margin,
  exploratory comparisons, label mapping, and signal-chain assumptions.

PTB-XL provides recorded sex and age at recording, but no gender-identity field.
The subgroup analysis covers one contrast and does not test effect modification.
No experiment measures hardware power, area, total cost, or clinical utility.
