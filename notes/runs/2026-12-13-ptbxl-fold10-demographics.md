# PTB-XL fold-10 demographic summary

This descriptive summary checks the age and recorded-sex fields for the same
PTB-XL v1.0.3 fold-10 records used by the primary classifier experiments. It
applies the repository's five diagnostic-superclass mapping and uses only the
dataset metadata; no waveforms or model predictions are read.

Reproduce it from the repository root with:

```powershell
python -m analysis.summarize_ptbxl_fold10_demographics
```

The run selected 2,158 records from 1,877 patients. The record-level sex codes
were male for 1,110 records and female for 1,048. Patient-level counts were
952 male and 925 female. Of the records with an age value other than the
dataset's privacy code 300, the median age at recording was 63 years (IQR
50–74); 32 records used the 300 code. The metadata has no gender-identity
field. The aggregate JSON is in
[`analysis/ptbxl_fold10_demographics.json`](../../analysis/ptbxl_fold10_demographics.json).

This is a descriptive cohort check. It does not estimate model performance by
age or recorded sex.
