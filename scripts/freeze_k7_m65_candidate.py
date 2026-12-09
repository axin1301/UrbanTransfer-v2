"""Freeze a reproducible M6.5 Final candidate and inventory source-only ablations.

CPU-only, no training or inference. Does not open Education result tables or
official test. Historical data, checkpoints and caches are read-only.
Writes just metadata/markdown/CSV within the NEW writable repository.
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


OLD="/pfs/lustrep4/scratch/project_462001163/xiyanxin/UrbanMoE/UrbanTransfer-v2"
NEW="/scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2"
SOURCE_TASKS=("population_count","food_accessibility")


def inside(path,parent):
    path=Path(path).resolve()
    parent=Path(parent).resolve()
    return path==parent or parent in path.parents


def hash_file(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        while True:
            chunk=stream.read(8*1024*1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def git_info(workspace):
    def call(*args):
        result=subprocess.run(["git","-C",str(workspace),*args],
                              capture_output=True,text=True,check=True)
        return result.stdout.strip()
    try:
        return {"commit":call("rev-parse","HEAD"),
                "branch":call("branch","--show-current"),
                "dirty":bool(call("status","--porcelain"))}
    except (OSError,subprocess.CalledProcessError) as exc:
        return {"error":str(exc)}


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def source_table(path,model):
    """Only import task-named Population/Food rows; never target metrics."""
    rows=[]
    for row in read_csv(path):
        # Allow common M6.5/M6.6/M6.7 and paired ablation schemas.
        task=str(row.get("task") or row.get("indicator") or "")
        partition=str(row.get("partition") or "")
        if not task:
            task=next((x for x in SOURCE_TASKS if partition.endswith(x)),"")
        if task not in SOURCE_TASKS:
            continue
        if not any(w in partition.lower() for w in ("dev","held","source")) and partition:
            # Exclude original UCSI / SCUI / UCUI, even source-task UCSI:
            # the freeze inventory is source-fit city-held DEV only.
            continue
        mse=row.get("mse_log1p",row.get("mse",""))
        pearson=row.get("pearson","")
        if mse in ("",None) or pearson in ("",None):
            continue
        try:
            mse=float(mse)
            pearson=float(pearson)
        except (ValueError,TypeError):
            continue
        rows.append({"study":model,"task":task,
                     "arm":row.get("arm") or row.get("model") or model,
                     "partition":partition or "source_held_city_dev",
                     "mse_log1p":f"{mse:.3f}",
                     "pearson":f"{pearson:.3f}",
                     "source_file":str(path)})
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,default=Path(NEW))
    parser.add_argument("--old-root",type=Path,default=Path(OLD))
    parser.add_argument("--output",type=Path,
                        default=Path("runs/k7/m65_frozen_candidate_v1"))
    parser.add_argument("--full-dir",type=Path,
                        default=Path("runs/k7/m62_full_seed42"))
    parser.add_argument("--reference-dir",type=Path,
                        default=Path("runs/k7/m62_full_models_seed42"))
    parser.add_argument("--dev-dir",type=Path,
                        default=Path("runs/k7/m65_neighborhood_dev_seed42"))
    parser.add_argument("--final-dir",type=Path,
                        default=Path("runs/k7/m65_neighborhood_final_seed42"))
    parser.add_argument("--audit-dir",type=Path,
                        default=Path("runs/k7/m65_protocol_audit"))
    parser.add_argument("--m66-dir",type=Path,
                        default=Path("runs/k7/m66_cross_indicator_dev_seed42"))
    parser.add_argument("--m67-dir",type=Path,
                        default=Path("runs/k7/m67_predictive_cross_dev_seed42"))
    args=parser.parse_args()
    workspace=args.workspace.resolve()
    old=args.old_root.resolve()
    output=args.output.resolve()
    if not workspace.is_dir() or not inside(Path.cwd(),workspace):
        raise ValueError("Run from NEW writable project repository")
    if not inside(output,workspace) or inside(output,old):
        raise ValueError("Freeze artifacts MUST be inside new writable project")
    if output.exists() and output.is_symlink():
        raise ValueError("Output cannot be a symbolic link")
    checks=read_csv(args.audit_dir/"checks.csv")
    failed=[row for row in checks if row.get("status")!="PASS"]
    required={"m65_final_source_train_sha256",
              "m65_final_manifest_provenance",
              "m65_base_equals_frozen_visual",
              "education_excluded_from_all_source_fit"}
    seen={row["check"] for row in checks}
    if failed or not required.issubset(seen):
        raise ValueError("Latest audit is not clean or provenance checks missing; "
                         "rerun scripts/run_k7_m65_protocol_audit.py")
    artifacts={
        "manifest":args.full_dir/"full_manifest.json",
        "visual_only":args.reference_dir/"visual_only.pt",
        "m65_final":args.final_dir/"m65.pt",
        "m65_final_config":args.final_dir/"config.json",
        "audit_report":args.audit_dir/"AUDIT_REPORT.md",
        "audit_checks":args.audit_dir/"checks.csv",
    }
    missing=[f"{k}: {v}" for k,v in artifacts.items() if not v.is_file()]
    if missing:
        raise FileNotFoundError("Required provenance artifacts missing: "+"; ".join(missing))
    frozen={}
    for key,path in artifacts.items():
        resolved=path.resolve()
        frozen[key]={"path":str(resolved),"sha256":hash_file(resolved),
                     "size_bytes":resolved.stat().st_size,
                     "read_only_source":inside(resolved,old)}
    manifest=json.loads(artifacts["manifest"].read_text())
    config=json.loads(artifacts["m65_final_config"].read_text())
    if config.get("stage")!="final":
        raise ValueError("M6.5 final config stage mismatch")
    if manifest.get("seed")!=42:
        raise ValueError("Expected fixed seed42 manifest")
    if "protocol" not in config:
        raise ValueError("M6.5 final config lacks protocol description")
    source_rows=[]
    optional={
        "M6.5 source city DEV":args.dev_dir/"metrics.csv",
        "M6.6 source city DEV":args.m66_dir/"SUMMARY.csv",
        "M6.7 source city DEV":args.m67_dir/"SUMMARY.csv",
    }
    inventory={}
    for model,path in optional.items():
        resolved=path.resolve()
        if path.is_file():
            inventory[model]={"path":str(resolved),
                              "sha256":hash_file(resolved),
                              "rows_imported":0}
            rows=source_table(path,model)
            inventory[model]["rows_imported"]=len(rows)
            source_rows.extend(rows)
        else:
            inventory[model]={"missing":str(path)}
    git=git_info(workspace)
    # A stable immutable fingerprint intentionally excludes timestamps,
    # optional summaries and the working tree; only identity-critical bits.
    identity={"version":1,"candidate":"M6.5 Final frozen seed42",
              "artifacts":{k:v["sha256"] for k,v in frozen.items()
                           if k in ("manifest","visual_only","m65_final",
                                    "m65_final_config")}}
    identity_hash=hashlib.sha256(
        json.dumps(identity,sort_keys=True).encode()).hexdigest()
    record={"schema":"m65_frozen_candidate_v1",
            "created_utc":datetime.now(timezone.utc).isoformat(),
            "identity_sha256":identity_hash,
            "identity":identity,
            "git":git,
            "storage":{"new_writable_root":str(workspace),
                       "old_read_only_root":str(old),
                       "image_root":manifest.get("image_root"),
                       "source_csv":manifest.get("source_csv")},
            "run_config":config,
            "artifacts":frozen,"source_dev_inventory":inventory,
            "limits":[
                "M6.5 was candidate-selected after observing Education dev; not independent selection.",
                "No official test files accessed; no test performance claim.",
                "Training is not rerun; this freezes existing checkpoint bytes.",
                "Source city development metrics are separate from target Education.",
                "Training-side source CSV imagery may be used transductively for neighborhood features.",
                "Qwen hidden-cache provenance still needs manual verification."
            ]}
    output.mkdir(parents=True,exist_ok=True)
    identity_file=output/"FROZEN_IDENTITY.json"
    if identity_file.exists():
        previous=json.loads(identity_file.read_text())
        if previous!=identity:
            raise ValueError("Frozen candidate changed! Refusing to overwrite "
                             "existing FROZEN_IDENTITY.json. Create a new "
                             "versioned output directory.")
    else:
        identity_file.write_text(json.dumps(identity,indent=2,sort_keys=True)+"\n")
    # Only update derived reports while candidate identity is unchanged.
    (output/"FREEZE_RECORD.json").write_text(
        json.dumps(record,indent=2,sort_keys=True)+"\n")
    report=[
        "# M6.5 Final: Frozen Candidate v1","",
        "**Status:** FROZEN CANDIDATE (not independently tested)",
        "",
        "**Identity SHA256:** `"+identity_hash+"`","",
        "## Frozen artifacts","",
        "| File | SHA256 | Bytes |",
        "|---|---|---:|",
    ]
    for key,data in frozen.items():
        report.append(f"| {key} | `{data['sha256']}` | "
                      f"{data['size_bytes']} |")
    report.extend([
        "", "## Git and fit protocol", "",
        f"- Git commit: `{git.get('commit','unavailable')}`",
        f"- Git worktree dirty: `{git.get('dirty','unknown')}`",
        "- Final M6.5 uses Population/Food source labels, frozen "
        "Visual-only anchor and source imagery/semantic tokens.",
        "- Education labels are excluded from supervised fitting; "
        "Education development scores were previously inspected.",
        "- Historic old repository and satellite image roots are READ-ONLY. "
        "All new reports/checkpoints must live in the new repository.",
        "", "## Source-only city-held development experiments","",
        "| Experiment | Source | Imported rows |",
        "|---|---|---:|",
    ])
    for key,item in inventory.items():
        report.append(f"| {key} | "
                      f"{item.get('path',item.get('missing'))} | "
                      f"{item.get('rows_imported',0)} |")
    if source_rows:
        report.extend(["","| Study | Task | Arm | MSE ↓ | Pearson ↑ |",
                       "|---|---|---|---:|---:|"])
        for row in source_rows:
            report.append(f"| {row['study']} | {row['task']} | "
                          f"{row['arm']} | {row['mse_log1p']} | "
                          f"{row['pearson']} |")
    report.extend(["","## Limitations", ""]+
                  ["- "+x for x in record["limits"]]+[
                  "","**Important:** this tool deliberately does NOT open "
                  "target Education evaluation metrics or any sealed "
                  "official-test files. A clean audit does not itself "
                  "establish generalization.",""])
    (output/"MODEL_CARD.md").write_text("\n".join(report))
    with (output/"SOURCE_DEV_RESULTS.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=(
            "study","task","arm","partition","mse_log1p","pearson",
            "source_file"))
        writer.writeheader()
        writer.writerows(source_rows)
    print(f"[freeze] candidate identity={identity_hash}",flush=True)
    print(f"[freeze] git={git.get('commit','unknown')} dirty={git.get('dirty','unknown')}",
          flush=True)
    for study,item in inventory.items():
        print(f"[freeze] {study}: {item.get('rows_imported','MISSING')} "
              f"source-only rows",flush=True)
    print("[freeze] model card: "+str(output/"MODEL_CARD.md"),flush=True)
    print("[freeze] source table: "+str(output/"SOURCE_DEV_RESULTS.csv"),flush=True)
    print("[freeze] no training, target metrics or official test opened",flush=True)


if __name__=="__main__":
    main()
