# K7 Digital S2/S3: Frozen calibration crossover

This is a **read-only, zero-training** diagnostic for the already completed
\`runs/k7/multi_indicator_s2_s3_proxy_digital_seed42\` experiment.

## Question

Digital pseudo-zero-shot MSE rises from 3.654 (S2) to 5.186 (S3).
How much of that change follows from source-derived affine scale estimates
as opposed to the model's raw standardized outputs?

Compute a strictly paired **2×2** grid on the exact same 1,772 held-city
Digital rows:

| | S2 source-derived mean/std | S3 source-derived mean/std |
|---|---|---|
| Frozen S2 model | original S2 cell | S2 model with S3 affine scale |
| Frozen S3 model | S3 model with S2 affine scale | original S3 cell |

All four predictions use \`pred = source_mean + source_std * raw_model_output\`.
Source scales come only from the source-fit Population/Food statistics (S2)
or Population/Food/Nightlight statistics (S3), weighted by the same frozen
Qwen3 task-text embedding similarities as the original pseudo run.
**No Digital label** is fitted, used to compute scales, or used to select
hyperparameters. Held Digital labels are used **only after prediction** for
evaluation and the bias / centered error diagnostics.

Every cell reports MSE, Pearson, bias, bias², centered-error MSE,
predicted mean/std and MAE. MSE = bias² + centered-error MSE.
Pearson is invariant under the positive affine output scaling: it should
remain identical for each model across calibration columns. If S3 remains
worse under the **same S2 calibration**, the additional error cannot be
attributed solely to changes in the affine scale.

## Run on a CPU-allocated node

\`\`\`bash
cd /scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2
git pull --ff-only origin main
python -m unittest discover -s tests -p 'test_k7_multi_indicator_calibration_crossover.py' -v

python -u scripts/run_k7_multi_indicator_calibration_crossover.py \
  --full-dir runs/k7/m62_full_seed42 \
  --dev-dir runs/k7/m65_neighborhood_dev_seed42 \
  --neighbor-cache runs/k7/m65_neighbors_k8.pt \
  --text-cache-dir runs/ktrans_text \
  --pseudo-dir runs/k7/multi_indicator_s2_s3_proxy_digital_seed42 \
  --output runs/k7/multi_indicator_digital_calibration_crossover_v1 \
  --device cpu --batch-size 256

cat runs/k7/multi_indicator_digital_calibration_crossover_v1/REPORT.md
cat runs/k7/multi_indicator_digital_calibration_crossover_v1/SUMMARY.csv
\`\`\`

The runner validates the original pseudo-run config, source-city split,
frozen tensor/neighbor/text-cache fingerprints and completed epoch-20
checkpoint signatures. Its **diagonal cells must reproduce the existing
Digital metrics** to serialization tolerance, otherwise it fails closed.
It writes only to the new output folder, never overwriting S2/S3
checkpoints or the official frozen M6.5 Final v1.

This is a source-held-city development analysis and *not independent*
Education test evidence. The two-factor decomposition is descriptive,
not a causal estimate: model and calibration factors may interact.
