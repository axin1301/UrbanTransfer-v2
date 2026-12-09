# M6.5 hidden-cache and neighborhood provenance: CPU read-only audit

Run from the NEW writable repository. Old project and raw satellite images
are treated as READ-ONLY. No model evaluation, target Education outcome
access, official-test reads, image decoding, or new Qwen inference.

## Run

```bash
cd /scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2
git pull --ff-only origin main
python -u scripts/run_k7_m65_cache_provenance_audit.py \
  --workspace /scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2 \
  --old-root /pfs/lustrep4/scratch/project_462001163/xiyanxin/UrbanMoE/UrbanTransfer-v2 \
  --full-dir runs/k7/m62_full_seed42 \
  --neighbor-cache runs/k7/m65_neighbors_k8.pt \
  --output runs/k7/m65_cache_provenance_audit \
  --samples-per-task 3
```

Reports (only in NEW root):
- `runs/k7/m65_cache_provenance_audit/CACHE_PROVENANCE_REPORT.md`
- `runs/k7/m65_cache_provenance_audit/CACHE_PROVENANCE_CHECKS.csv`

## What is actually checked

1. Manifest refers to the source `train.csv`, expected row count,
   fixed seed, Population/Food source fit task names.
2. Prompt string from the current source for each task contains no
   outcome field or numerical ground-truth request.
3. SQLite opened in strict read-only immutable mode; table schema,
   per-task token and dimension distributions; multiple reproducible
   source image+task structured keys checked against actual rows.
4. Saved K=8 spatial neighborhood cache matches manifest SHA256,
   expected schema and shape, and has finite values.
5. The neighborhood is **transductive** within source-CSV images:
   held-city tiles and target-indicator images can be used as
   **unlabeled** spatial context. Whether this is permitted in a
   particular benchmark must be reviewed separately.
6. Existing frozen checkpoint fingerprints remain in the v1
   freeze package; this audit never overwrites them.

A `PASS` verifies the checks above, not authenticity of hidden
embeddings: a SQLite key can be fabricated, and a sample cannot
prove every entry's origin. Independent manual verification of the
original model weights/extraction logs and acceptable transductive
conditions is still required. Education dev labels were previously
inspected and cannot become independent evidence.

If there are missing keys or metadata mismatches, the script returns
exit code 2 and preserves its report. **Do not regenerate the old
cache in place or alter frozen M6.5 artifacts to force a PASS.**
