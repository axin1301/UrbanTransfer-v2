# M6.5 Final frozen candidate v1 — reproducibility bundle

This is a **paper-preparation baseline freeze**, not a new experiment
or an independent Education evaluation. It consumes the existing PASS
audit and saved checkpoints, computes SHA256 fingerprints, and inventories
**source-city-held Population/Food DEV metrics only**.

## Run on CPU, inside the NEW writable project

```bash
cd /scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2
git pull --ff-only origin main
python -u scripts/freeze_k7_m65_candidate.py \
  --workspace /scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2 \
  --old-root /pfs/lustrep4/scratch/project_462001163/xiyanxin/UrbanMoE/UrbanTransfer-v2 \
  --full-dir runs/k7/m62_full_seed42 \
  --reference-dir runs/k7/m62_full_models_seed42 \
  --dev-dir runs/k7/m65_neighborhood_dev_seed42 \
  --final-dir runs/k7/m65_neighborhood_final_seed42 \
  --audit-dir runs/k7/m65_protocol_audit \
  --m66-dir runs/k7/m66_cross_indicator_dev_seed42 \
  --m67-dir runs/k7/m67_predictive_cross_dev_seed42 \
  --output runs/k7/m65_frozen_candidate_v1
```

If your M6.6 output directory has a different name, change only
`--m66-dir` to match its location. Missing optional source-only
result tables are reported, not invented.

## Output (NEW project only)

- `runs/k7/m65_frozen_candidate_v1/FROZEN_IDENTITY.json`:
  identity-critical hashes. A rerun refuses to replace this file if
  any critical input has changed. For deliberate refreezing, choose
  a *different versioned output path*, never delete/modify v1 silently.
- `FREEZE_RECORD.json`: hashes, sizes, saved run configuration,
  current Git commit and dirty status, storage policy, and limitations.
- `MODEL_CARD.md`: readable model identity, source-only study
  results and interpretation caveats.
- `SOURCE_DEV_RESULTS.csv`: extracted numeric *Population/Food
  source-city-held* records. No Education outcomes.

## Source boundaries

- Old project and raw image repositories are READ-ONLY.
- Every output path must be in the new writable project.
- Model source is the existing saved M6.5 Final checkpoint;
  no optimization, model inference, label scoring or image encoding.
- No sealed official test is opened.
- Education dev scores have been viewed historically; M6.5 is
  therefore a **development-informed candidate**, not blind
  target-selected independent evidence.
- The script does not read target Education evaluation metric tables.
  Only source task names from optional source-dev tables are imported.
- No numerical results are fabricated if a source-dev table is missing.

## Next steps

1. Inspect `MODEL_CARD.md` and `SOURCE_DEV_RESULTS.csv`.
2. Verify the frozen candidate and archive its identity SHA256.
3. Separately audit cached Qwen token provenance and neighborhood
   transductive protocol before independent testing.
4. Supplement only source-city multi-seed robustness checks.
5. Predeclare exactly one independent target evaluation after the
   complete protocol is fixed.
