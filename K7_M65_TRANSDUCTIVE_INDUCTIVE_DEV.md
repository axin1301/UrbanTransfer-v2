# M6.5 source-city transductive / restricted-inductive experiment

This is a **new source-only DEV ablation**. It does NOT change frozen
M6.5 Final v1, cached RemoteCLIP vectors, Qwen tokens, old project files,
or official test. All results and checkpoints write to the NEW project.

## Hypothesis and three matched arms

- `transductive`: original K=8 same-city spatial context from all
  SOURCE-CSV physical tiles, including unlabeled images for Education
  and held-source-city images. No neighbor outcome labels.
- `restricted_inductive`: train/reference neighbors only from the
  source-fit training city tiles, deduplicated by physical image and
  excluding own tile. Held cities have no same-city reference donors;
  their neighborhood vector is **all zero**. Own target tile
  RemoteCLIP vector, geo and Qwen tokens are retained.
- `no_neighborhood`: zero context during BOTH training and held-city
  evaluation. Own-image, geo and Qwen inputs unchanged.

**Important distinction:** strict held-city inductive cannot fetch
same-city neighbors from the source-fit city set. Hence restricted
and no-neighborhood give the SAME held-city neighborhood input, but
differ in the training-time neighbor input. Differences between those
two arms are a training-domain-shift effect, NOT a direct measure of
held-city neighbor benefit. This is intentionally reported to avoid
misleading claims about inductive spatial generalization.

All three arms train separately for 20 epochs, batch size 256,
seed 42, same initialization / frozen source-city DEV visual anchor,
same losses and shuffle order. Uses source-fit city Population/Food
labels only. **Single seed and single city split:** exploratory, not
statistical evidence of robustness.

## Run

```bash
cd /scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2
git pull --ff-only origin main
python -m unittest discover -s tests -p 'test_k7_m65_transductive_inductive.py' -v
python -u scripts/run_k7_m65_transductive_inductive_dev.py \
  --full-dir runs/k7/m62_full_seed42 \
  --dev-dir runs/k7/m65_neighborhood_dev_seed42 \
  --neighbor-cache runs/k7/m65_neighbors_k8.pt \
  --output runs/k7/m65_transductive_inductive_dev_seed42 \
  --epochs 20 --batch-size 256 --device cuda
```

If ROCm's PyTorch sees the MI250 GPUs, `--device cuda` is correct.
CPU supported via `--device cpu`, but much slower. Checkpoints
are saved per epoch per arm and resumed automatically on rerun.
The new output directory must be under the NEW repository root,
never the old read-only project.

## Read results

```bash
cat runs/k7/m65_transductive_inductive_dev_seed42/REPORT.md
cat runs/k7/m65_transductive_inductive_dev_seed42/SUMMARY.csv
```

The report covers the source-held Population and Food metrics, MSE,
Pearson and bias (3 decimals). No Education outcome is evaluated.

## Interpretation guide

- Transductive > no-neighborhood: target-city unlabeled spatial
  context might be useful under source-city development; does not
  automatically prove transfer to Education.
- Restricted-inductive vs no-neighborhood: these are equal at held
  inference; differences reflect source-training-time spatial context
  / train-test representation shift.
- A claim about genuine inductive spatial assistance in unseen cities
  needs a different permitted auxiliary reference set or a
  zero-shot neighborhood estimator, which is **not** tested here.
- Transductive use remains conditional on benchmark permission.
- Qwen hidden provenance and target-development-informed model
  selection limitations are not resolved by this ablation.
