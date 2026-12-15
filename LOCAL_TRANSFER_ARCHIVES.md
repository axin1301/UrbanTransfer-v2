# Transfer UrbanTransfer-v2 algorithm inputs and raw inputs separately

The read-only packaging script is
\`scripts/pack_local_transfer_archives.py\`. It never moves, deletes or
modifies HPC input files, cached tensors, trained checkpoints or images.
It writes archives and sidecar checksum/manifest files into a separate
new-project output directory (default: \`transfer_archives/\`).

## What goes where

### Direct algorithm inputs: \`direct_inputs.tar\`

Includes **Git-tracked code/docs/tests** (under \`code/\`; no Git history),
plus selected direct K7 model assets:

- Original RemoteCLIP tensor snapshot from the OLD project:
  \`cache/_source_tensors.pt\`
- The source-only manifest: \`cache/full_manifest.json\`
- Frozen structured Qwen2.5-VL token cache: \`cache/hidden.sqlite3\`
- Frozen K8 neighbor cache and optional M6.8 K1/K4/K8 cache
- Frozen M6.5 DEV anchor, DEV student and frozen Final checkpoint
- Optional M6.2 visual-only reference, experimental models and reports
  from M6.5 / M6.8 / S2/S3, if present
- Qwen3 task-text embedding folder, if present (NEW preferred to OLD)

**Important:** The tensor snapshot contains *all six task label arrays*,
including Education development labels. Keep Education excluded from
model training/selection, and store archives accordingly. Cached
Qwen2.5-VL keys and source tensor signature refer to original absolute
HPC paths, file sizes and mtimes. Running existing training scripts on
a different computer **requires a separate offline loader / path
migration validation**; merely unpacking this tar is not sufficient.

### Raw input backup: \`raw_inputs.tar\`

- \`original/satellite_images/\`: entire upstream \`output_files\` tree
- \`original/train.csv\`: upstream city-indicator training data
- \`upstream/remoteclip_features/\`: original RemoteCLIP SQLite and
  associated feature files in OLD \`runs/m3_features\`

Even source-CSV referenced imagery can still be large; inspect
`--dry-run` before deciding to download it. The original 1.5 TiB
estimate included the **whole** image tree and **whole** historical
feature directory; that is not the default anymore.

Optional experiment output directories are excluded from direct archive
by default; use `--include-experiments` to include them.

Tar archives are **uncompressed**
on purpose: source images may already be compressed and gzip would
add expensive HPC CPU time. The packer streams source bytes without
first copying them to a staging directory. Raw source directories are
not modified.

## Run on a login/data-transfer node

\`\`\`bash
cd /scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2
git pull --ff-only origin main

# First locate the size culprit without scanning every source-CSV image:
du -sh /pfs/lustref1/flash/project_462001391/xiyanxin/Urban_experience/output_files
du -sh /pfs/lustrep4/scratch/project_462001163/xiyanxin/UrbanMoE/UrbanTransfer-v2/runs/m3_features
ls -lh /pfs/lustrep4/scratch/project_462001163/xiyanxin/UrbanMoE/UrbanTransfer-v2/runs/m3_features/remoteclip_features.sqlite3

# Verify REVISED, more selective raw scope (resolves CSV image paths).
# Metadata-only; does not open image pixels or create archives.
python -u scripts/pack_local_transfer_archives.py --mode both --dry-run

# Package direct algorithm inputs first (one tar)
python -u scripts/pack_local_transfer_archives.py \
  --mode direct --out-dir transfer_archives

# Package raw backups as 20-GiB tar parts; stream directly into parts,
# no duplicate full-sized raw tar on disk.
python -u scripts/pack_local_transfer_archives.py \
  --mode raw --out-dir transfer_archives --split-gib 20

ls -lh transfer_archives/
\`\`\`

Files produced, for example:

\`\`\`text
transfer_archives/
├── direct_inputs.tar
├── direct_inputs.sha256
├── direct_inputs_manifest.json
├── raw_inputs.tar.part001
├── raw_inputs.tar.part002
├── ... (more parts if needed)
├── raw_inputs.sha256
└── raw_inputs_manifest.json
\`\`\`

For a single raw tar instead of 20-GiB parts, omit \`--split-gib 20\`.
The packer never overwrites existing output archives: use a new
\`--out-dir\` to generate another set.

## Download to local computer

Use your HPC transfer endpoint and your own credentials. For example,
execute on the LOCAL machine:

\`\`\`bash
mkdir -p ~/UrbanTransfer-local/downloads
rsync -avP USER@YOUR-HPC-TRANSFER-HOST:/scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2/transfer_archives/ \
  ~/UrbanTransfer-local/downloads/
\`\`\`

Check downloaded chunks separately:

\`\`\`bash
cd ~/UrbanTransfer-local/downloads
sha256sum -c direct_inputs.sha256
sha256sum -c raw_inputs.sha256
\`\`\`

On Linux/macOS, unpack:

\`\`\`bash
mkdir -p ../algorithm ../raw_backup
tar -xf direct_inputs.tar -C ../algorithm

# If raw was split:
cat raw_inputs.tar.part* | tar -xf - -C ../raw_backup

# If raw was NOT split:
# tar -xf raw_inputs.tar -C ../raw_backup
\`\`\`

For Windows, use an archive program supporting \`.tar\`; multipart raw
parts must be concatenated in numeric order before extraction.

**Precautions:** do not run two packers concurrently to the same
output directory. No source path should contain symlinked image entries;
the packer deliberately fails on symlinks rather than creating a
misleading partial raw backup. If that happens, inspect the reported
symlink and rerun into a new output directory after addressing the
source layout. No \`--delete\` or source \`mv\` operations are used.
