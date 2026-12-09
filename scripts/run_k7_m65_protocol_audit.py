"""Read-only CPU audit of M6.5 zero-label provenance and filesystem rules.

This checks existing source-only manifest splits, saved model signatures,
target moment provenance, and new-vs-old directory permissions/paths.
It NEVER trains, scores target Education, changes source data/checkpoints,
or writes to the old project. Reports are written to the NEW project.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from scripts.run_k7_m62_full import validate_full
from scripts.run_k7_m65_full import city_dev_split
from urban_transfer.k7_m1_knowledge import TRAIN_TASKS,HELDOUT_TASK

DEFAULT_OLD=Path("/pfs/lustrep4/scratch/project_462001163/xiyanxin/UrbanMoE/UrbanTransfer-v2")


def inside(path,parent):
    path=Path(path).resolve()
    parent=Path(parent).resolve()
    return path==parent or parent in path.parents


def check(results,label,ok,details):
    results.append({"check":label,"status":"PASS" if ok else "FAIL",
                    "details":str(details)})
    return ok


def historical_manifest_equivalent(recorded,new_manifest,old_root):
    """Allow a moved manifest only when its saved JSON content matches.

    The historic path must be contained in the declared read-only old
    project, and the historic manifest must still exist. Fail closed if
    either requirement is unmet; path similarity alone is insufficient.
    """
    historic=Path(recorded).resolve()
    current=Path(new_manifest).resolve()
    if historic==current:
        return True,"exact current manifest path"
    if not inside(historic,old_root):
        return False,"recorded manifest is outside read-only historical root: "+str(historic)
    if not historic.is_file():
        return False,"historical manifest missing; cannot prove relocation equivalence: "+str(historic)
    try:
        old=json.loads(historic.read_text())
        new=json.loads(current.read_text())
    except (OSError,ValueError) as exc:
        return False,"Cannot parse historical/current manifest: "+str(exc)
    if old!=new:
        differences=sorted(
            k for k in set(old)|set(new) if old.get(k)!=new.get(k))
        return False,"historical vs new manifest mismatch fields: "+repr(differences)
    return True,"verified identical JSON at historic read-only manifest: "+str(historic)


def audit(args):
    workspace=args.workspace.resolve()
    old=args.old_root.resolve()
    if not workspace.is_dir():
        raise FileNotFoundError("New project root missing: "+str(workspace))
    if inside(args.output,old):
        raise ValueError("Audit report must never be written to OLD read-only project")
    if not inside(args.output,workspace):
        raise ValueError("Audit report must be under the NEW project root")
    manifest_path=(args.full_dir/"full_manifest.json").resolve()
    manifest=json.loads(manifest_path.read_text())
    source_csv=Path(manifest["source_csv"]).resolve()
    results=[]
    check(results,"workdir_is_new",inside(Path.cwd(),workspace),
          "cwd="+str(Path.cwd().resolve()))
    check(results,"source_csv_exists",source_csv.is_file(),source_csv)
    check(results,"manifest_exists",manifest_path.is_file(),manifest_path)
    check(results,"source_csv_not_official_test",
          source_csv.name.lower() not in ("test.csv","test_labels.csv"),
          source_csv.name)
    # CSV file is read ONLY for split provenance, never for model fit or score.
    frame=pd.read_csv(source_csv)
    required={"city","image_name","indicator_column",
              "indicator_value_log1p"}
    if not required.issubset(frame):
        raise ValueError("Missing source CSV columns: "+repr(required-set(frame)))
    splits=validate_full(frame,manifest)
    check(results,"split_source_only_train",
          set(frame.indicator_column.iloc[splits["train"]])<=set(TRAIN_TASKS),
          "train="+str(len(splits["train"])))
    check(results,"split_source_only_source_val",
          set(frame.indicator_column.iloc[splits["source_val"]])<=set(TRAIN_TASKS),
          "source_val="+str(len(splits["source_val"])))
    check(results,"education_excluded_from_all_source_fit",
          not (frame.indicator_column.iloc[splits["train"]]==HELDOUT_TASK).any(),
          "Education excluded from fit")
    check(results,"full_manifest_partitions_disjoint",
          sum(len(ix) for ix in splits.values())==
          len(set(np.concatenate(list(splits.values())).tolist())),
          "train/source_val/SCUI/UCSI/UCUI")
    train_ids=splits["train"]
    expected_stats={}
    for task in TRAIN_TASKS:
        values=frame.indicator_value_log1p.iloc[train_ids[
            frame.indicator_column.iloc[train_ids].to_numpy()==task
        ]].to_numpy(dtype=np.float64)
        expected_stats[task]=(float(values.mean()),max(float(values.std()),.001))
    ref_checkpoint=args.reference_dir/"visual_only.pt"
    final_checkpoint=args.final_dir/"m65.pt"
    if not ref_checkpoint.is_file() or not final_checkpoint.is_file():
        raise FileNotFoundError(
            "Need existing frozen Visual-only and M6.5 Final checkpoints")
    visual=torch.load(ref_checkpoint,map_location="cpu",weights_only=True)
    final=torch.load(final_checkpoint,map_location="cpu",weights_only=True)
    visual_manifest_ok,visual_details=historical_manifest_equivalent(
        visual["manifest_path"],manifest_path,old)
    final_manifest_ok,final_details=historical_manifest_equivalent(
        final["config"]["manifest"],manifest_path,old)
    train_hash=hashlib.sha256(
        np.asarray(train_ids,dtype=np.int64).tobytes()).hexdigest()
    check(results,"frozen_visual_variant",
          visual.get("variant")=="visual_only",
          "saved variant="+str(visual.get("variant")))
    check(results,"frozen_visual_manifest_provenance",
          visual_manifest_ok,visual_details)
    check(results,"m65_final_stage",
          final["config"].get("stage")=="final",
          "saved stage="+str(final["config"].get("stage")))
    check(results,"m65_final_source_train_sha256",
          final["config"].get("source_train_sha256")==train_hash,
          "exact source train index hash comparison")
    check(results,"m65_final_manifest_provenance",
          final_manifest_ok,final_details)
    frozen_equal=all(
        "base."+k in final["model"] and
        torch.equal(final["model"]["base."+k],v)
        for k,v in visual["model"].items())
    check(results,"m65_base_equals_frozen_visual",frozen_equal,
          "all baseline parameter tensors exact-match")
    def stat_matches(a):
        return set(a)==set(expected_stats) and all(
            np.allclose(a[t],expected_stats[t],rtol=1e-5,atol=1e-5)
            for t in expected_stats)
    check(results,"visual_source_stats_from_train_only",
          stat_matches(visual["source_stats"]),"source train CSV stats")
    check(results,"final_source_stats_from_train_only",
          stat_matches(final["source_stats"]),"source train CSV stats")
    target=tuple(map(float,visual["unseen_stats"]))
    final_target=tuple(map(float,final["target_stats"]))
    check(results,"final_education_moments_equal_frozen_reference",
          np.allclose(target,final_target,rtol=0,atol=1e-8),
          "M6.5 target_stats copied from frozen source-only reference")
    # Convex source-moment bounds support the code-level
    # source-semantic calibration explanation, not a proof alone.
    means=[expected_stats[t][0] for t in TRAIN_TASKS]
    scales=[expected_stats[t][1] for t in TRAIN_TASKS]
    check(results,"education_moments_inside_source_convex_hull",
          np.isfinite(target).all() and
          min(means)-1e-5<=target[0]<=max(means)+1e-5 and
          min(scales)-1e-5<=target[1]<=max(scales)+1e-5,
          "source-stat convexity check; code provenance still must be reviewed")
    fit,held,cities=city_dev_split(frame,train_ids)
    check(results,"dev_fit_held_cities_disjoint",
          not (set(frame.city.iloc[fit])&set(frame.city.iloc[held])),
          f"held_source_cities={len(cities)}")
    dev_checkpoint=args.dev_dir/"m65.pt"
    if dev_checkpoint.is_file():
        dev=torch.load(dev_checkpoint,map_location="cpu",weights_only=True)
        check(results,"dev_source_city_split_signature",
              dev["config"].get("stage")=="dev" and
              dev["config"].get("source_train_sha256")==
              hashlib.sha256(np.asarray(fit,dtype=np.int64).tobytes()).hexdigest(),
              "M6.5 DEV checkpoint city-level separation")
    else:
        check(results,"dev_source_city_split_signature",False,
              "M6.5 DEV checkpoint not found")
    # Only existing file paths are inspected. No path is touched for writing.
    allowed_old_reads=("source_csv","image_root","tensor_cache",
                       "feature_dir")
    for field in allowed_old_reads:
        value=manifest.get(field)
        if isinstance(value,str):
            path=Path(value).resolve()
            check(results,"read_path_"+field,path.exists(),
                  f"{path} | old_read_only={inside(path,old)}")
    check(results,"new_output_is_within_new_root",
          inside(args.output,workspace),args.output)
    check(results,"new_output_not_in_old_root",
          not inside(args.output,old),args.output)
    check(results,"models_not_modified_by_audit",True,
          "Audit loads torch checkpoints weights_only and never calls optimizer")
    failures=[x for x in results if x["status"]=="FAIL"]
    lines=[
        "# M6.5 Zero-label Protocol & Path Audit",
        "",
        "**Outcome:** "+("PASS (automated checks)" if not failures else
                          f"REVIEW REQUIRED ({len(failures)} failed checks)"),
        "",
        "**Scope:** SOURCE-CSV manifest, split isolation, checkpoint "
        "provenance, frozen baseline, source-only target scale "
        "invariants and filesystem paths. No Education scoring.",
        "",
        f"New project: `{workspace}`",
        f"Old data root (read-only by policy): `{old}`",
        "",
        "| Check | Result | Details |",
        "|---|---|---|",
    ]
    for row in results:
        lines.append(f"| {row['check']} | {row['status']} | "
                     f"{row['details'].replace('|','/')} |")
    lines.extend([
        "",
        "## Important limitations",
        "- This checks that the saved target moments equal the original "
        "frozen Visual-only source-calibrated moments. The code defines "
        "them using Population/Food training statistics and task "
        "semantic similarity (see scripts/run_z1_pilot.py). The "
        "convexity check alone cannot prove how the file was created.",
        "- This audit does NOT prove no Education development labels "
        "were consulted during human experimentation; their prior "
        "inspection must be disclosed in the paper.",
        "- This audit does NOT execute a sealed official test, test "
        "checkpoint generalization, or prove that hidden/token caches "
        "are label-free. Manual provenance review is still needed.",
        "- Source-CSV imagery may be used transductively for neighborhood "
        "construction; specify this assumption in the evaluation protocol.",
        "- Historical manifest relocation is accepted only if the previous "
        "read-only manifest exists and parses as exactly the same JSON "
        "as the current new manifest; a missing old manifest remains FAIL.",
        "- A PASS here is not authorization to open or repeatedly "
        "optimize against the independent official test.",
        "",
    ])
    return results,"\n".join(lines)+"\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,
                        default=Path("/scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2"))
    parser.add_argument("--old-root",type=Path,default=DEFAULT_OLD)
    parser.add_argument("--full-dir",type=Path,
                        default=Path("runs/k7/m62_full_seed42"))
    parser.add_argument("--reference-dir",type=Path,
                        default=Path("runs/k7/m62_full_models_seed42"))
    parser.add_argument("--dev-dir",type=Path,
                        default=Path("runs/k7/m65_neighborhood_dev_seed42"))
    parser.add_argument("--final-dir",type=Path,
                        default=Path("runs/k7/m65_neighborhood_final_seed42"))
    parser.add_argument("--output",type=Path,
                        default=Path("runs/k7/m65_protocol_audit"))
    args=parser.parse_args()
    rows,report=audit(args)
    args.output.mkdir(parents=True,exist_ok=True)
    report_path=args.output/"AUDIT_REPORT.md"
    temp=report_path.with_suffix(".tmp")
    temp.write_text(report)
    os.replace(temp,report_path)
    csv_path=args.output/"checks.csv"
    with csv_path.open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=("check","status","details"))
        writer.writeheader()
        writer.writerows(rows)
    print(report,flush=True)
    print(f"[m65-audit] Report: {report_path}",flush=True)
    if any(row["status"]=="FAIL" for row in rows):
        raise SystemExit(2)


if __name__=="__main__":
    main()
