# Paper draft status

The first manuscript draft is in [manuscript.md](manuscript.md). It is written as a format-independent Markdown draft because the team has not selected a venue.

The manuscript is scoped as a simulation study because the project has no physical AFE measurements. It does not claim hardware or clinical performance.

Before submission, the team still needs to:

- Confirm author order, formal names, affiliations, funding, and contribution statements.
- Choose a venue and apply its format and reporting requirements.
- Review, merge, and freeze the open experiment PRs, then reconcile the result tables, figures, and run commands against that release. PR #29 is merged, along with PRs #20, #24, #25, #26, #27, and #28.
- Merge CI workflow PR #45 to enable checks on all base branches. Existing stacked PRs need a head update or reopen event after the workflow reaches main to get a run.
- Merge independent experiment branches (#30, #32, #33, and #36), then review stacked follow-ups: #32 → #44, #33 → #34 → #35, and #36 → #37 → #38 → #39 → #41 → #42 → #43. PR #44 reanalyzes PR #32 predictions and should be reviewed with that branch. PR #31 is the manuscript draft and should be synced after those results are integrated.
- Keep the paper explicitly simulation-only unless the project adds a separate hardware study. The current work does not measure system power, area, complete BOM cost, or the simulated analog response on hardware.
- Review the engineering margin, exploratory multiplicity, mapped Ningbo labels, and hardware-model assumptions with a technical mentor or statistician.
- Confirm the venue's age/sex reporting requirements. The manuscript reports aggregate PTB-XL demographics and an exploratory age/recorded-sex analysis of one 16-bit CMRR/mismatch contrast. This does not test demographic effect modification, and PTB-XL does not provide gender identity.
- Create a versioned code/data artifact and permanent repository archive for the submission.

The draft does not claim clinical validation or identify a cheapest complete AFE. PR #31 remains an internal manuscript draft until the team supplies the author and venue details, the experiment branches are reviewed and frozen, and a versioned archive is prepared.
