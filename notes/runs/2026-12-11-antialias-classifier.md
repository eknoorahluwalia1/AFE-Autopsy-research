# Anti-alias classifier sweep

## Run
The successful inference ran in NRP namespace `cms-ml` on an NVIDIA GeForce RTX 2080 Ti using the pinned PyTorch image `pytorch/pytorch@sha256:77f17f843507062875ce8be2a6f76aa6aa3df7f9ef1e31d9d7432f4b0f563dee`. It used experiment commit `ecf5ac834abf8def9002fb5a3843e357e9771ea0`, started at 2026-12-11 09:19:24 UTC, finished at 09:21:12 UTC, and exited 0. The Kubernetes job took 4m58s including setup. The two earlier attempts did not reach inference: one had an import-path error, and one was rejected by the GPU device plugin on `ry-gpu-08.sdsc.optiputer.net` after it reported a lost GPU. The node is recorded in `infra/nrp/faulty_nodes.yaml` and excluded by the job manifest.

## Protocol
The experiment used fixed clean-trained 100 Hz ResNet checkpoints, seeds 0/1/2, and PTB-XL official fold 10. It checked exact record ID, patient ID, and label alignment between the 500 Hz and native 100 Hz caches. The test set had 2,158 records from 1,877 patient clusters.

The 500 Hz signals were raw-decimated by five or causally low-pass filtered first with Butterworth settings 35 Hz order 4; 40 Hz orders 2, 4, and 8; and 45 Hz order 4. Every condition was also evaluated with a synthetic 100 µV peak 60 Hz differential tone added before filtering. The input-equivalent amplitude corresponds to a synthetic 100 mV peak common-mode tone at 60 dB CMRR. It is not a measured AFE output. Native 100 Hz records plus the same sampled tone served as the tone reference. This does not make a claim about PhysioNet's resampling implementation.

Filtering uses the project's causal SOS implementation from a zero initial state. Each record therefore has a startup transient. Direct decimation uses sample indices `0, 5, 10, ...`, matching the integer-ratio phase of the simulator's resampler.

## Results
All 18 clean-condition comparisons versus the native 100 Hz reference had paired patient-cluster 95% intervals inside the relative 1% macro-AUROC margin. The 15 clean filtered-versus-raw-decimation intervals also stayed inside that margin. Clean-condition point changes versus native 100 Hz ranged from -0.249 to +0.168 AUROC points; filter-versus-raw clean changes ranged from -0.218 to +0.303 points.

The raw 60 Hz tone reduced macro AUROC versus raw clean decimation by 3.349, 3.411, and 4.734 points for seeds 0, 1, and 2. All three patient-cluster intervals excluded zero. The five filtered-tone conditions improved over tone-plus-raw decimation by 2.932 to 4.802 points across seeds, with all 15 intervals above zero. Relative to native 100 Hz plus tone, the filtered-tone improvements were 2.934 to 4.780 points, again with all 15 intervals above zero.

| Filter | Gain at 60 Hz | Gain at 10 Hz |
|---|---:|---:|
| 35 Hz, order 4 | -19.91 dB | -0.0002 dB |
| 40 Hz, order 2 | -8.23 dB | -0.0156 dB |
| 40 Hz, order 4 | -15.18 dB | -0.0001 dB |
| 40 Hz, order 8 | -30.10 dB | approximately 0 dB |
| 45 Hz, order 4 | -11.10 dB | approximately 0 dB |

There were 69 paired patient-cluster comparisons with 10,000 bootstrap draws each. Intervals are pointwise, unadjusted for multiple comparisons. Model seeds share the same patients, and seed-specific intervals are not independent. This digital simulation supports filtering before 100 Hz decimation for the tested synthetic tone, but does not establish physical analog-filter behavior or select a single hardware design.

## Artifacts and checks
`results/antialias_classifier/` contains all 42 prediction NPZs, their SHA-256 manifest, the inference CSV and summary, paired bootstrap CSV/JSON, resolved config, NRP environment metadata, and run log. All 42 local prediction hashes were checked against the PVC hashes. The figure is `figures/antialias_classifier.png`.

Ruff and Python syntax checks passed for the new analysis scripts, and `git diff --check` passed. No test suite was run. The import error and the GPU-node admission failure were both diagnosed from persisted cluster logs/events and are retained above.
