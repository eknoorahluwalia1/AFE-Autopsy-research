# Paper draft status

The first manuscript draft is in [manuscript.md](manuscript.md). It is written as a format-independent Markdown draft because the team has not selected a venue.

The manuscript is scoped as a simulation study because the project has no physical AFE measurements. It does not claim hardware or clinical performance.

Before submission, the team still needs to:

- Confirm author order, formal names, affiliations, funding, and contribution statements.
- Choose a venue and apply its format and reporting requirements.
- Review, merge, and freeze the open experiment PRs #30, #32–#39, and #41–#43, then reconcile the result tables, figures, and run commands against that release. Results from PRs #20, #24, #25, #26, #27, and #28 are already in main.
- Review the new recorded-noise follow-up stack in order: ADC range (#41), added input noise (#42), then classifier families (#43). These draft PRs are based on the preceding experiment branch.
- Keep the paper explicitly simulation-only unless the project adds a separate hardware study. The current work does not measure system power, area, complete BOM cost, or the simulated analog response on hardware.
- Review the engineering margin, exploratory multiplicity, mapped Ningbo labels, and hardware-model assumptions with a technical mentor or statistician.
- Create a versioned code/data artifact and permanent repository archive for the submission.

The draft does not claim clinical validation or identify a cheapest complete AFE. PR #31 remains an internal manuscript draft until the team supplies the author and venue details, the experiment branches are reviewed and frozen, and a versioned archive is prepared.
