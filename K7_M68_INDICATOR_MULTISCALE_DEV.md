# M6.8 Indicator-Conditioned Multi-Scale Spatial Encoder (DEV)

## Research question and controlled baseline

Does conditioning spatial context on the **indicator's cached Qwen2.5-VL
Definition+Relation hidden tokens** improve held-source-city Population
and Food generalization, compared with the original fixed K=8 M6.5
spatial branch?

**This is a new DEV research candidate. DO NOT overwrite or alter the
already frozen M6.5 Final v1.** Never use Education outcome labels for
training, model selection or scoring here. Official test is sealed.

Three arms, each independently trained for 20 epochs:

- \`fixed_k8\`: **exact original M6.5** computation, with unchanged K8
  neighbor slice and original visual-only frozen anchor.
- \`semantic_multiscale\`: keeps all original M6.5 elements, including
  Qwen token group handling, two residual experts, bounded residual
  and all five source-only training loss terms, but replaces only
  the spatial branch with semantic selection among K=1,4,8 and NULL.

Both use the exact same original DEV source training rows and held cities,
batch permutations, source train moments, loss weights, checkpoint
frequency, 256 batch size, seed 42, original frozen DEV visual anchor
and initial values for every parameter present in both architectures.

The new multi-scale branch has **additional trainable parameters**
relative to fixed K8, so the fixed-versus-multiscale contrast is a
combined module intervention. Importantly, `multiscale_blind` and
`semantic_multiscale` have **identical parameters and input tensors**:
the only difference is whether task semantics are exposed to the
spatial scale gate. All other semantic modules remain active.

## Module

For each physical tile (deduplicated across indicators), use geographic
same-city nearest-neighbor RemoteCLIP aggregates at scales 1,4,8.
Each has mean neighbor RemoteCLIP, dispersion, tile-minus-neighbor
contrast, geographic distance and neighbor-count information. The
audited original K8 cache is reused **bitwise unchanged**.

Qwen2.5-VL Definition and Relation tokens generate task embedding
\`q_t\`, which is fed into the spatial scoring network together with
local RemoteCLIP/geography and each scale's embedded context:

\`\`\`text
e_k = original_M65_neighborhood_encoder(neighbor_k)
score_k = spatial_scale_score([local, q_t, e_k])
score_null = spatial_null_score([local, q_t])
weights = softmax([score_1, score_4, score_8, score_null])
nearby = sum_k weights_k * e_k
city = original_M65_neighborhood_norm(
           local + original_M65_neighborhood_gate([local,nearby]) * nearby)
\`\`\`

Everything downstream, including City×Indicator cross-attention,
two-expert routing, source-only task separation, target-image
feature alignment (NO Education labels), visual-only anchor and
bounded residual, is preserved.

The null branch means the model may learn to ignore spatial context
when it is not helpful. The scales are **nearest-tile counts**, not
road-network distances or known facility service catchments.

## Run on an allocated ROCm/GPU node

1. Pull and run CPU unit tests:

\`\`\`bash
cd /scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2
git pull --ff-only origin main
python -m unittest discover -s tests -p 'test_k7_m68_indicator_multiscale.py' -v
\`\`\`

2. Start the fixed-K8 versus semantic-multiscale paired run:

\`\`\`bash
python -u scripts/run_k7_m68_semantic_multiscale_dev.py \
  --full-dir runs/k7/m62_full_seed42 \
  --dev-dir runs/k7/m65_neighborhood_dev_seed42 \
  --neighbor-cache runs/k7/m65_neighbors_k8.pt \
  --multiscale-cache runs/k7/m68_multiscale_neighbors_k1_k4_k8.pt \
  --output runs/k7/m68_semantic_multiscale_dev_seed42 \
  --epochs 20 --batch-size 256 --device cuda
\`\`\`

K1 and K4 are calculated exactly once from source-CSV physical-tile
coordinates and frozen visual features; K8 is read from existing cache.
The new multi-scale context tensor is saved to a **new path** with
manifest SHA256 and original K8 cache SHA256. Building it may consume
several GiB of RAM and require a substantial one-time file write.
Subsequent reruns reuse this cache.

This training script never reads unseen Education outcomes. It
explicitly replaces them with NaN after source-only split verification.
It evaluates only Population/Food source-city-held rows.

The script checkpoints each arm at the end of every epoch. On restart
use the exact same command/output folder; completed arms are skipped,
partial arms resume from the last saved epoch.

3. Report:

\`\`\`bash
cat runs/k7/m68_semantic_multiscale_dev_seed42/REPORT.md
cat runs/k7/m68_semantic_multiscale_dev_seed42/SUMMARY.csv
\`\`\`

## Interpretation and caveats

- The fixed arm should reproduce the existing fixed-K8 Pop/Food DEV
  metrics (approximately Population 3.340/.725, Food .617/.654). Small
  device/backend differences can exist. Unit tests check exact tensor
  equality with the original M6.5 forward computation when parameters
  and inputs match.
- Compare MSE, Pearson and bias separately for Population and Food;
  do **not** optimize architecture or hyperparameters on Education.
- The neighbors for both arms are **transductive unlabeled imagery**
  from the complete source CSV (not labels). Benchmark acceptance of
  transductive target-city imagery must be documented. This experiment
  does not support strict inductive claims.
- The old M6.5 Final is frozen and untouched. Source-held city scores
  are development evidence, not independent test results. Earlier
  Education development results were already seen, so later target
  claims must disclose that history.
