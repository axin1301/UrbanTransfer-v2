#!/usr/bin/env python3
"""Build separate portable UrbanTransfer-v2 algorithm and raw-input tar archives.

No source modification, no GPU, no re-encoding. Uses streaming tar output.
Run --dry-run before --mode direct / --mode raw. Optional --split-gib
emits a set of consecutive archive parts without ever storing a full tar.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

# This script is invoked as "python scripts/...", which otherwise sets
# sys.path[0] to scripts/ and hides the sibling urban_transfer package.
# Import from the selected project root, not the current shell directory.
SCRIPT_REPO_ROOT=Path(__file__).resolve().parents[1]
if str(SCRIPT_REPO_ROOT) not in sys.path:
    sys.path.insert(0,str(SCRIPT_REPO_ROOT))

NEW=Path("/scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2")
OLD=Path("/pfs/lustrep4/scratch/project_462001163/xiyanxin/UrbanMoE/UrbanTransfer-v2")
CSV=Path("/pfs/lustrep4/scratch/project_462001391/xiyanxin/Urban_experience/codes_BaseStation/city_indicator_splits/train.csv")
IMAGES=Path("/pfs/lustref1/flash/project_462001391/xiyanxin/Urban_experience/output_files")

DIRECT_REQUIRED=(
    ("cache/_source_tensors.pt", "old", "runs/k7/e1_e2_v1/_source_tensors.pt"),
    ("cache/full_manifest.json", "new", "runs/k7/m62_full_seed42/full_manifest.json"),
    ("cache/hidden.sqlite3", "new", "runs/k7/m62_full_seed42/hidden.sqlite3"),
    ("cache/m65_neighbors_k8.pt", "new", "runs/k7/m65_neighbors_k8.pt"),
    ("checkpoints/m65_dev/dev_visual_anchor.pt", "new", "runs/k7/m65_neighborhood_dev_seed42/dev_visual_anchor.pt"),
    ("checkpoints/m65_dev/m65.pt", "new", "runs/k7/m65_neighborhood_dev_seed42/m65.pt"),
    ("checkpoints/m65_final/m65.pt", "new", "runs/k7/m65_neighborhood_final_seed42/m65.pt"),
)
DIRECT_OPTIONAL=(
    ("cache/m68_multiscale_neighbors_k1_k4_k8.pt", "new", "runs/k7/m68_multiscale_neighbors_k1_k4_k8.pt"),
    ("checkpoints/m62_visual_only.pt", "new", "runs/k7/m62_full_models_seed42/visual_only.pt"),
    ("checkpoints/m65_frozen_candidate_v1", "new", "runs/k7/m65_frozen_candidate_v1"),
    ("experiments/m65_transductive_inductive", "new", "runs/k7/m65_transductive_inductive_dev_seed42"),
    ("experiments/m68_semantic_multiscale", "new", "runs/k7/m68_semantic_multiscale_dev_seed42"),
    ("experiments/multi_indicator_s2_s3_source", "new", "runs/k7/multi_indicator_s2_s3_source_seed42"),
    ("experiments/multi_indicator_s2_s3_proxy", "new", "runs/k7/multi_indicator_s2_s3_proxy_digital_seed42"),
    ("experiments/multi_indicator_digital_calibration", "new", "runs/k7/multi_indicator_digital_calibration_crossover_v1"),
)


def sha256_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def tracked_code(root):
    data=subprocess.check_output(
        ["git","-C",str(root),"ls-files","-z","--cached"])
    paths=[]
    for raw in data.split(b"\0"):
        if not raw:
            continue
        rel=Path(os.fsdecode(raw))
        if (rel.parts[0] in ("runs",".git","transfer_archives")
            or rel.is_absolute() or ".." in rel.parts):
            continue
        src=root/rel
        if src.is_file() and not src.is_symlink():
            paths.append(("code/"+rel.as_posix(),src))
    if not any(a.startswith("code/urban_transfer/") for a,_ in paths):
        raise RuntimeError("Cannot locate tracked algorithm source files")
    return sorted(paths)



def referenced_images(source_csv,image_root):
    """Only physical tiles referenced by train.csv; no full output_files tree.

    Reuse the production ImageUrbanDataset image resolver, deduplicate
    across indicators, preserve relative location under image_root.
    This is metadata traversal only; image pixels are never loaded.
    """
    from urban_transfer.data_m1 import ImageUrbanDataset
    dataset=ImageUrbanDataset(str(source_csv),str(image_root),
                              partition="eval")
    df=dataset.df
    used=set()
    entries=[]
    root=image_root.resolve()
    for i,row in enumerate(df.itertuples(index=False)):
        key=(str(row.city),str(row.image_name))
        if key in used:
            continue
        used.add(key)
        path=Path(dataset.find_image(row)).resolve()
        if not path.is_file():
            raise FileNotFoundError("Referenced source image missing: "+str(path))
        try:
            relative=path.relative_to(root)
        except ValueError as exc:
            raise ValueError(
                "Image referenced outside image_root; refuse to silently omit: "+
                str(path)) from exc
        entries.append(("original/satellite_images/"+relative.as_posix(),path))
        if i and i%20000==0:
            print(f"[pack] resolved {i} CSV rows; unique physical tiles "
                  f"{len(entries)}",flush=True)
    print(f"[pack] source-CSV referenced physical images={len(entries)}",
          flush=True)
    return entries


def make_entries(args,mode):
    roots={"new":args.new_root,"old":args.old_root}
    if mode=="hidden":
        src=args.new_root/"runs/k7/m62_full_seed42/hidden.sqlite3"
        if not src.is_file():
            raise FileNotFoundError("Qwen hidden cache missing: "+str(src))
        entries=[("cache/hidden.sqlite3",src)]
    elif mode=="direct":
        entries=[]
        missing=[]
        for arc,which,rel in DIRECT_REQUIRED:
            if args.exclude_hidden and arc=="cache/hidden.sqlite3":
                continue
            src=roots[which]/rel
            if src.is_file():
                entries.append((arc,src))
            else:
                missing.append(str(src))
        if missing:
            raise FileNotFoundError(
                "Missing REQUIRED algorithm input files:\n"+"\n".join(missing))
        for arc,which,rel in DIRECT_OPTIONAL:
            if arc.startswith("experiments/") and not args.include_experiments:
                continue
            src=roots[which]/rel
            if src.exists():
                entries.append((arc,src))
        # Prefer NEW frozen Qwen3 task-vector folder; fallback OLD.
        for root in (args.new_root,args.old_root):
            text=root/"runs/ktrans_text"
            if text.is_dir():
                entries.append(("cache/qwen3_text",text))
                break
        entries+=tracked_code(args.new_root)
    else:
        entries=[("original/train.csv",args.source_csv)]
        if args.raw_images=="all":
            entries.append(("original/satellite_images",args.image_root))
        elif args.raw_images=="referenced":
            entries.extend(referenced_images(args.source_csv,args.image_root))
        if args.raw_remoteclip=="all":
            entries.append(("upstream/remoteclip_features",
                            args.old_root/"runs/m3_features"))
        elif args.raw_remoteclip=="sqlite":
            entries.append(("upstream/remoteclip_features/remoteclip_features.sqlite3",
                            args.old_root/"runs/m3_features/remoteclip_features.sqlite3"))
        missing=[str(src) for _,src in entries if not src.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing raw input paths:\n"+"\n".join(missing))
    # Refuse symlink roots (a symlink stored in tar is not a real backup).
    for arc,src in entries:
        if src.is_symlink():
            raise ValueError(f"{arc} is a symlink: {src}")
        if (Path(arc).is_absolute() or ".." in Path(arc).parts
            or not src.is_file() and not src.is_dir()):
            raise ValueError(f"Invalid source/archive entry: {arc}, {src}")
        # A tar must never include its own output directory.
        if src.is_dir() and args.out_dir.is_relative_to(src.resolve()):
            raise ValueError(f"Output directory is inside archived source {src}")
    return entries


def estimate_bytes(entries):
    total=0
    for _,src in entries:
        if src.is_file():
            total+=src.stat().st_size
        else:
            # du is metadata-only; it does not copy/read image bytes.
            out=subprocess.check_output(["du","-sk",str(src)],text=True)
            total+=int(out.split()[0])*1024
    return total


def verify_tar_member(member):
    # Fail closed rather than silently store image links, devices etc.
    if member.issym() or member.islnk():
        raise ValueError(f"Symlink/hardlink encountered: {member.name} -> {member.linkname}")
    if member.isdev() or member.isfifo():
        raise ValueError("Special file in archive source: "+member.name)
    return member


def archive_stream(entries,output,split_gib):
    """Direct streaming; no data staging. Split is performed during tar writing."""
    process=None
    files=[]
    if split_gib:
        prefix=str(output)+".part"
        process=subprocess.Popen(
            ["split","--numeric-suffixes=1","--suffix-length=3",
             "--bytes="+str(split_gib*1024**3),"-",prefix],
            stdin=subprocess.PIPE)
        stream=process.stdin
    else:
        stream=output.open("xb")
        files=[output]
    try:
        # w| streams data sequentially, not accumulating tar in memory.
        with tarfile.open(fileobj=stream,mode="w|",format=tarfile.PAX_FORMAT,
                          dereference=False) as archive:
            for i,(arc,src) in enumerate(entries,1):
                if i<=12 or i%100==0 or i==len(entries):
                    print(f"[pack] {output.name}: entry {i}/{len(entries)} "
                          f"{arc}",flush=True)
                archive.add(src,arcname=arc,recursive=True,
                            filter=verify_tar_member)
        stream.close()
        if process is not None:
            code=process.wait()
            if code:
                raise RuntimeError(f"split failed, exit code {code}")
            files=sorted(output.parent.glob(output.name+".part[0-9][0-9][0-9]"))
            if not files:
                raise RuntimeError("Split produced no output files")
        return files
    except Exception:
        try:
            stream.close()
        except (OSError,ValueError):
            pass
        if process is not None:
            process.wait()
        raise


def build(args,mode):
    entries=make_entries(args,mode)
    estimated=estimate_bytes(entries)
    archive=args.out_dir/f"{mode}_inputs.tar"
    print(f"\n[{mode}] {len(entries)} entries, approx "
          f"{estimated/1024**3:.3f} GiB source bytes",flush=True)
    for arc,src in entries:
        if mode=="raw" or arc.startswith(("cache/","checkpoints/")):
            if mode=="raw" and arc.startswith("original/satellite_images/"):
                continue
            size=(src.stat().st_size if src.is_file()
                  else int(subprocess.check_output(
                       ["du","-sk",str(src)],text=True).split()[0])*1024)
            print(f"  {size/1024**3:9.3f} GiB  {arc} <- {src}")
    if mode=="raw":
        images=[src for arc,src in entries
                if arc.startswith("original/satellite_images/")]
        if images:
            image_bytes=sum(f.stat().st_size for f in images)
            print(f"  {image_bytes/1024**3:9.3f} GiB  "
                  f"source-CSV referenced images ({len(images)} files)")
        print(f"  raw selection: images={args.raw_images}, "
              f"remoteclip={args.raw_remoteclip}",flush=True)
    if args.dry_run:
        return
    args.out_dir.mkdir(parents=True,exist_ok=True)
    existing=[archive] if archive.exists() else []
    existing+=list(args.out_dir.glob(archive.name+".part*"))
    existing+=[args.out_dir/f"{mode}_inputs.sha256",
               args.out_dir/f"{mode}_inputs_manifest.json"]
    if any(f.exists() for f in existing):
        raise FileExistsError(f"Output for {mode} already exists. "
                              "Move/delete completed outputs manually or choose --out-dir.")
    free=shutil.disk_usage(args.out_dir).free
    if free < estimated+1024**3:
        raise OSError(
            f"Not enough free space for approx {estimated/1024**3:.3f} GiB "
            f"+ 1 GiB margin; available {free/1024**3:.3f} GiB")
    started=time.monotonic()
    files=archive_stream(entries,archive,args.split_gib)
    sha_path=args.out_dir/f"{mode}_inputs.sha256"
    with sha_path.open("x") as f:
        for path in files:
            digest=sha256_file(path)
            f.write(f"{digest}  {path.name}\n")
            print(f"[pack] SHA256 {path.name}: {digest}",flush=True)
    manifest_path=args.out_dir/f"{mode}_inputs_manifest.json"
    manifest_path.write_text(json.dumps({
        "kind":mode,"files":[f.name for f in files],
        "sha256_file":sha_path.name,
        "estimated_input_bytes":estimated,
        "entries":[{"archive_entry":arc,"source":str(src)}
                   for arc,src in entries],
        "created_seconds":round(time.monotonic()-started,3),
        "notes":"Files are archived as-is; manifest source paths refer to original HPC."
    },ensure_ascii=False,indent=2)+"\n")
    print(f"[pack] COMPLETE {mode}: {sha_path}",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-root",type=Path,default=NEW)
    parser.add_argument("--old-root",type=Path,default=OLD)
    parser.add_argument("--source-csv",type=Path,default=CSV)
    parser.add_argument("--image-root",type=Path,default=IMAGES)
    parser.add_argument("--out-dir",type=Path,default=Path("transfer_archives"))
    parser.add_argument("--mode",choices=("direct","raw","hidden","both"),default="both")
    parser.add_argument("--dry-run",action="store_true")
    parser.add_argument("--exclude-hidden",action="store_true",
                        help="Omit Qwen2.5-VL hidden.sqlite3 from direct algorithm archive")
    parser.add_argument("--include-experiments",action="store_true",
                        help="Include optional experiment output folders in direct archive")
    parser.add_argument("--raw-images",choices=("referenced","all","none"),
                        default="referenced",
                        help="Default only unique physical images referenced by train.csv")
    parser.add_argument("--raw-remoteclip",choices=("sqlite","all","none"),
                        default="sqlite",
                        help="Default only RemoteCLIP SQLite, not entire m3_features directory")
    parser.add_argument("--split-gib",type=int,default=0,
                        help="Split into N-GiB tar parts while streaming; 0 means one .tar")
    args=parser.parse_args()
    args.new_root=args.new_root.resolve()
    args.old_root=args.old_root.resolve()
    args.source_csv=args.source_csv.resolve()
    args.image_root=args.image_root.resolve()
    args.out_dir=args.out_dir.resolve()
    if args.split_gib<0:
        parser.error("--split-gib must be nonnegative")
    if not args.new_root.is_dir():
        parser.error("NEW project root not found")
    if args.exclude_hidden and args.mode not in ("direct","both"):
        parser.error("--exclude-hidden applies only to direct / both")
    for mode in ("direct","raw") if args.mode=="both" else (args.mode,):
        build(args,mode)


if __name__=="__main__":
    main()
