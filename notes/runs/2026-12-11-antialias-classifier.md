# Anti-alias classifier sweep

## Current status
The first two cluster attempts did not reach inference. The first exited immediately with `ModuleNotFoundError: No module named 'afe'` because the NRP command invoked an `analysis/` file directly. The runner now invokes it as a module from the repository root.

The second attempt was rejected during GPU allocation on `ry-gpu-08.sdsc.optiputer.net`; the pod event reported that the GPU was lost while the device plugin queried NVLink. That node is now excluded in the experiment job and recorded in `infra/nrp/faulty_nodes.yaml`.

## Protocol
Fixed clean-trained 100 Hz ResNet checkpoints, seeds 0/1/2, PTB-XL official fold 10. Compare matched native 100 Hz records with raw 500-to-100 Hz decimation and causal Butterworth filters (35 Hz order 4; 40 Hz orders 2, 4, and 8; 45 Hz order 4). Repeat each condition after adding a synthetic 100 µV peak, 60 Hz differential tone before filtering. Also evaluate native 100 Hz records plus the sampled tone as the tone-scenario reference.

The 60 Hz amplitude is the input-equivalent residual of a synthetic 100 mV peak common-mode tone at 60 dB CMRR. It is not a measured AFE output. Native 100 Hz PTB-XL is only a paired reference; this comparison does not attribute behavior to PhysioNet's resampling implementation. Filtering uses the existing causal SOS code from a zero initial state, so every record includes a startup transient.

## Results
Pending successful inference and 10,000-draw paired patient-cluster bootstrap. No test suite was run.
