# M6.5 Source-only Zero-label Protocol & Storage Audit

**Run only on CPU, from the NEW writable repository**. No Slurm,
no training, no scoring Education, no test files, no modifications to
existing image/data/model caches. This is a conservative automated
audit, NOT proof of independent Education generalization.

## One Python command

```bash
cd /scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2
git pull --ff-only origin main
python -u scripts/run_k7_m65_protocol_audit.py \
  --workspace /scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2 \
  --old-root /pfs/lustrep4/scratch/project_462001163/xiyanxin/UrbanMoE/UrbanTransfer-v2 \
  --full-dir runs/k7/m62_full_seed42 \
  --reference-dir runs/k7/m62_full_models_seed42 \
  --dev-dir runs/k7/m65_neighborhood_dev_seed42 \
  --final-dir runs/k7/m65_neighborhood_final_seed42 \
  --output runs/k7/m65_protocol_audit
```

All NEW reports are written under the NEW repository:
- `runs/k7/m65_protocol_audit/AUDIT_REPORT.md`
- `runs/k7/m65_protocol_audit/checks.csv`

The historical (old) project is treated as **read-only**. The script
never writes to that directory, and refuses an output path inside it.
The existing manifest may point to old source images, source CSV, or
pre-existing caches; existence is checked by read-only stat.

## Automated checks

- Full source CSV manifest indices partition into nonoverlapping
  source train/source val/SCUI/UCSI/UCUI.
- Training and source validation use only Population/Food.
- Heldout Education excluded from supervised source fit.
- Final M6.5 signature and source train SHA256 match manifest.
- Final M6.5 frozen `base.` parameter tensors equal original
  Visual-only source-only anchor exactly.
- Saved Visual-only and M6.5 source task statistics equal *training*
  Population/Food log1p moments (not validation moments).
- Education output moments in final M6.5 match frozen
  Visual-only `unseen_stats`; the original implementation computes
  unseen moments by semantic similarity weighted *source* moments.
- Source-city M6.5 DEV checkpoint split signature and fit/held
  city disjointness.
- Old data/cache read path existence; new report path inside new
  writable repository.

If a checkpoint is missing from the new root, the audit stops and
tells you which one. Do not copy model files into the old read-only
directory. Existing finalized checkpoints may be copied *from* old
to new, or their file paths can be exposed through the corresponding
new read-only symbolic links if your site permits them.

## Not automatically proved

- No human/developer used previously inspected Education dev scores
  for choosing M6.5: that history is known and must be disclosed.
- Source CSV imagery used as transductive neighborhood context
  qualifies only if the independent test protocol permits it.
- Cached hidden embeddings have authentic prompt/image provenance.
- Official test CSV remains sealed.
- An automated PASS is not a claim of independent UCUI generalization.

If any check fails, audit reports exit code 2 and preserve the report.
Inspect the specific row; do not make test/evaluation data changes
just to produce a PASS.
