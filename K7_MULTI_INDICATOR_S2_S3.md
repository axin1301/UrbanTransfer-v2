# K7 S2 → S3: Multi-Source Indicator Pilot

**Independent, deliberately small task-conditioned baseline** (NOT a
three-expert M6.5 upgrade). It leaves frozen M6.5 Final v1 untouched.
This pilot tests the effect of adding Nighttime Light supervised source
indicators without touching Education labels.

## Dataset and matching

- S2 supervision: Population + Food.
- S3 supervision: the **same** Population/Food samples in the **same**
  minibatch order, plus Nighttime Light rows that belong to the exact
  source-fit physical tiles. No original source-val tile or held-city
  Nighttime Light may be used for training.
- Both models use the same source-held city split already used in M6.5
  DEV, exactly the same architecture and initial weights, 20 epochs
  and 256 core rows per minibatch. S3 adds approximately half a core
  batch of extra Nightlight labels and therefore uses more total samples
  and FLOPs; this is intentionally a *supervision expansion*, not
  compute-matched architecture comparison.
- Frozen RemoteCLIP vectors, K=8 transductive SOURCE-CSV neighborhood
  features, and *existing cached* Qwen3 task-text embeddings (read-only).
  No new Qwen inference and no Qwen image-hidden SQLite reads.
- The model uses a shared task-conditioned regression function:
  image, geography, spatial neighborhood and fixed task-text embedding
  map to a standardized task prediction. No task-specific learned head.
- Source task scales come strictly from the DEV source-fit training
  rows. Pseudo-hidden task scales are imputed by frozen task-text cosine
  similarity weighted source stats, temperature 0.2.
- Existing RemoteCLIP tensor cache contains Education label data as
  part of the old six-indicator dataset, but this script **sets those
  labels to NaN in memory immediately**, and never indexes them.
  All reported labels come only from Population/Food/Nightlight or
  the explicitly held-out *Digital proxy* source indicator.
- Official test is never loaded.

## 1. Run CPU unit checks

\`\`\`bash
cd /scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2
git pull --ff-only origin main
python -m unittest discover -s tests -p 'test_k7_multi_indicator_source_dev.py' -v
\`\`\`

## 2. Preflight on CPU (no new files)

```bash
python -u scripts/run_k7_multi_indicator_source_dev.py \
  --preflight --stage source --device cpu \
  --full-dir runs/k7/m62_full_seed42 \
  --dev-dir runs/k7/m65_neighborhood_dev_seed42 \
  --neighbor-cache runs/k7/m65_neighbors_k8.pt \
  --text-cache-dir runs/ktrans_text \
  --output runs/k7/multi_indicator_s2_s3_source_seed42
```

This checks existing data/cache/text paths and the source-fit/held-city
Nightlight row counts without training, creating outputs or reading
Education outcomes. Stop if preflight fails; do not regenerate any
read-only old caches.

## 3. First GPU run: S2 versus S3 on source-city held tasks

Run this in an allocated GPU terminal (on ROCm PyTorch, \`cuda\` is correct).

\`\`\`bash
python -u scripts/run_k7_multi_indicator_source_dev.py \
  --stage source \
  --full-dir runs/k7/m62_full_seed42 \
  --dev-dir runs/k7/m65_neighborhood_dev_seed42 \
  --neighbor-cache runs/k7/m65_neighbors_k8.pt \
  --text-cache-dir runs/ktrans_text \
  --output runs/k7/multi_indicator_s2_s3_source_seed42 \
  --epochs 20 --batch-size 256 --device cuda
\`\`\`

If \`runs/ktrans_text\` is absent, the tool checks the original read-only
project's \`runs/ktrans_text\` before failing. An alternative existing
frozen task-embedding directory can be passed explicitly.

Output:
- \`runs/k7/multi_indicator_s2_s3_source_seed42/REPORT.md\`
- \`runs/k7/multi_indicator_s2_s3_source_seed42/SUMMARY.csv\`
- \`runs/k7/multi_indicator_s2_s3_source_seed42/config.json\`
- \`.../s2/checkpoint_last.pt\`, \`.../s3/checkpoint_last.pt\`.

Each arm saves a checkpoint every epoch, automatically resumes from
the last completed epoch and skips completed arms.

## 4. Second run: pseudo-zero-shot Digital indicator (optional, later)

This runs the same source-supervised S2 and S3 setup but additionally
treats \`digital_total_cell_intensity\` as a **held proxy indicator**:
none of its labels are ever used in fitting or calibration. Its labels
in held source cities are read only for *post-training evaluation*.
This uses a **separate versioned output**.

\`\`\`bash
python -u scripts/run_k7_multi_indicator_source_dev.py \
  --stage pseudo \
  --proxy-held digital_total_cell_intensity \
  --full-dir runs/k7/m62_full_seed42 \
  --dev-dir runs/k7/m65_neighborhood_dev_seed42 \
  --neighbor-cache runs/k7/m65_neighbors_k8.pt \
  --text-cache-dir runs/ktrans_text \
  --output runs/k7/multi_indicator_s2_s3_proxy_digital_seed42 \
  --epochs 20 --batch-size 256 --device cuda
\`\`\`

The other proxy option is \`digital_modernization_tmi\`. This pilot does
not yet perform a full leave-one-out evaluation for all five non-Education
indicators: that would require additional sources and predeclared
protocols. Choose the Digital proxy *before inspecting its score*.

## Interpretation

Source-held Population/Food metrics examine the effect of added source
supervision. Proxy Digital metrics examine **cross-indicator** behavior,
but are not Education performance. This is a new lightweight model;
do not pool its raw scores into the M6.5 ablation as if it were the same
architecture. Full transductive neighbors are permitted only under a
source-CSV unlabeled-imagery protocol. Previous exposure to Education
development metrics is a known limitation; official independent
Education test remains sealed.
