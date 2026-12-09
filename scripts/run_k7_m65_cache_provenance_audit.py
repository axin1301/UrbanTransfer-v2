"""M6.5 Qwen hidden-token and neighborhood provenance audit (read-only CPU).

Never reads any target outcome values, runs a model, decodes images, opens
official tests, or writes to old/shared data directories. Audits selected
cache keys plus global SQLite shape counts and exact neighborhood metadata.
"""
import argparse
import csv
import hashlib
import json
import os
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from urban_transfer.k7_m1_knowledge import TRAIN_TASKS,HELDOUT_TASK
from urban_transfer.k7_m61_structured import structured_key,structured_prompt

NEW=Path("/scratch/project_462001808/xiyanxin/UrbanMoE/UrbanTransfer-v2")
OLD=Path("/pfs/lustrep4/scratch/project_462001163/xiyanxin/UrbanMoE/UrbanTransfer-v2")


def within(path,parent):
    path=Path(path).resolve()
    parent=Path(parent).resolve()
    return path==parent or parent in path.parents


def assert_read(path):
    if not Path(path).is_file():
        raise FileNotFoundError("Required read-only artifact missing: "+str(path))


def add(rows,key,status,detail):
    rows.append({"check":key,"status":status,"detail":str(detail)})
    print(f"[m65-cache-audit] {status:6s} {key}: {detail}",flush=True)


def path_for(row,root):
    # Reproduce ImageUrbanDataset.find_image's default search order,
    # without creating a Dataset or loading any label column.
    filename=Path(str(row.image_name))
    candidates=[root/filename]
    cities=[str(row.city)]
    if hasattr(row,"city_query") and pd.notna(row.city_query):
        cities.append(str(row.city_query))
    for city in dict.fromkeys(cities):
        candidates.extend([root/city/filename,
                           root/city/"arcgis-imagery-FUA"/filename])
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("Satellite image not found for "+str(row.image_name))


def run(args):
    workspace=args.workspace.resolve()
    old=args.old_root.resolve()
    output=args.output.resolve()
    if not workspace.is_dir() or not within(Path.cwd(),workspace):
        raise ValueError("Run from new writable project")
    if not within(output,workspace) or within(output,old) or (
            args.output.exists() and args.output.is_symlink()):
        raise ValueError("Audit outputs must be a non-symlink path in NEW root")
    manifest_path=(args.full_dir/"full_manifest.json").resolve()
    sqlite_path=(args.full_dir/"hidden.sqlite3").resolve()
    neighbor_path=args.neighbor_cache.resolve()
    for path in (manifest_path,sqlite_path,neighbor_path):
        assert_read(path)
    manifest=json.loads(manifest_path.read_text())
    for name in ("source_csv","image_root","tensor_cache","feature_dir"):
        if name not in manifest:
            raise ValueError("Missing manifest field "+name)
    rows=[]
    source_csv=Path(manifest["source_csv"]).resolve()
    root=Path(manifest["image_root"]).resolve()
    assert_read(source_csv)
    fields=["city","image_name","indicator_column"]
    # Optional city_query is part of the image path resolver.
    columns=pd.read_csv(source_csv,nrows=0).columns
    if "city_query" in columns:
        fields.append("city_query")
    frame=pd.read_csv(source_csv,usecols=fields)
    full_count=len(frame)
    add(rows,"source_csv_filename","PASS" if source_csv.name=="train.csv" else "FAIL",
        str(source_csv))
    add(rows,"manifest_row_count",
        "PASS" if manifest.get("n_rows")==full_count else "FAIL",
        f"manifest={manifest.get('n_rows')} actual={full_count}")
    add(rows,"manifest_seed",
        "PASS" if manifest.get("seed")==42 else "FAIL",
        manifest.get("seed"))
    add(rows,"source_training_task_only",
        "PASS" if set(frame.indicator_column.iloc[manifest["train"]])<=set(TRAIN_TASKS) else "FAIL",
        f"train_rows={len(manifest['train'])}")
    for task in (*TRAIN_TASKS,HELDOUT_TASK):
        prompt=structured_prompt(task)
        unsafe=["indicator_value_log1p","ground_truth","label:","answer:"]
        add(rows,"prompt_no_outcome_field_"+task,
            "PASS" if not any(x in prompt.lower() for x in unsafe) else "FAIL",
            f"prompt_chars={len(prompt)}, target_name_present={task in prompt}")
    expected_count=sum(int(v) for v in manifest["group_counts"])
    expected_model=manifest["model_id"]
    add(rows,"structured_token_config",
        "PASS" if manifest["group_counts"]==[32,16,16] and expected_count==64 else "FAIL",
        f"model={expected_model} tokens={expected_count}")
    dburi=sqlite_path.as_uri()+"?mode=ro&immutable=1"
    connection=sqlite3.connect(dburi,uri=True,timeout=60)
    try:
        table=connection.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='hidden'").fetchone()
        if table is None:
            raise ValueError("No hidden table in readonly SQLite")
        schema={str(col[1]) for col in connection.execute("PRAGMA table_info(hidden)")}
        required={"cache_key","task","n_tokens","dim","values_blob"}
        if not required<=schema:
            raise ValueError("Hidden cache columns absent: "+str(required-schema))
        count=connection.execute("SELECT COUNT(*) FROM hidden").fetchone()[0]
        groups=connection.execute(
            "SELECT task,n_tokens,dim,COUNT(*) FROM hidden "
            "GROUP BY task,n_tokens,dim ORDER BY task,n_tokens,dim").fetchall()
        add(rows,"sqlite_nonempty",
            "PASS" if count>0 else "FAIL",f"entries={count}")
        bad=[group for group in groups if group[0] not in (*TRAIN_TASKS,HELDOUT_TASK)
             or group[1]!=expected_count or group[2]!=2048]
        add(rows,"sqlite_all_entry_group_shapes",
            "PASS" if not bad else "FAIL",
            f"groups={groups[:18]} bad_groups={len(bad)}")
        sample_n=max(1,args.samples_per_task)
        for task in (*TRAIN_TASKS,HELDOUT_TASK):
            # For Education, use *only tile image paths* of source-fit
            # cities and NO Education outcome labels.
            if task==HELDOUT_TASK:
                ix=list(manifest["train"])[:sample_n]
            else:
                ix=[int(i) for i in manifest["train"]
                    if frame.indicator_column.iloc[int(i)]==task][:sample_n]
            if len(ix)<sample_n:
                add(rows,"sample_cache_"+task,"FAIL","Too few source-fit rows")
                continue
            hits=0
            samples=[]
            for idx in ix:
                image=path_for(frame.iloc[int(idx)],root)
                key=structured_key(image,task,expected_model,
                                   manifest["max_pixels"],
                                   manifest["group_counts"])
                entry=connection.execute(
                    "SELECT task,n_tokens,dim,length(values_blob) "
                    "FROM hidden WHERE cache_key=?",(key,)).fetchone()
                good=entry is not None and entry[0]==task and (
                    entry[1],entry[2],entry[3])==(
                    expected_count,2048,expected_count*2048*2)
                hits+=int(good)
                samples.append({"index":idx,"match":bool(good),
                                "key_prefix":key[:12]})
            add(rows,"sample_cache_"+task,
                "PASS" if hits==sample_n else "FAIL",
                f"valid={hits}/{sample_n} samples={samples}")
    finally:
        connection.close()
    # Read a frozen, existing cache only; never rebuild it.
    neighbor=torch.load(neighbor_path,map_location="cpu",weights_only=True)
    metadata=neighbor.get("metadata",{})
    digest=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    add(rows,"neighbor_manifest_sha256",
        "PASS" if metadata.get("manifest_sha256")==digest else "FAIL",
        f"saved={metadata.get('manifest_sha256')} expected={digest}")
    add(rows,"neighbor_protocol_metadata",
        "PASS" if metadata.get("schema")=="city-neighborhood-v1" and
            metadata.get("k")==8 and metadata.get("n_rows")==full_count else "FAIL",
        str(metadata))
    context=neighbor.get("context")
    dim=metadata.get("visual_dim")
    correct=isinstance(context,torch.Tensor) and isinstance(dim,int) and (
        tuple(context.shape)==(full_count,3*dim+2)) and (
        bool(torch.isfinite(context).all()))
    add(rows,"neighbor_shape_finite","PASS" if correct else "FAIL",
        str(tuple(context.shape)) if isinstance(context,torch.Tensor)
        else "missing context tensor")
    add(rows,"neighbor_transductive_scope","REVIEW",
        "Code constructs same-city neighbors from all source CSV tiles, "
        "including source validation, held city and Education rows as "
        "unlabeled imagery. Official-test permission needs independent confirmation.")
    add(rows,"sqlite_provenance_limit","REVIEW",
        "Valid SQLite keys/shapes do not cryptographically attest Qwen "
        "model weights, executed prompts or absence of historical replacement.")
    results_fail=sum(r["status"]=="FAIL" for r in rows)
    review=sum(r["status"]=="REVIEW" for r in rows)
    status=("CHECK FAILED" if results_fail else
            "AUTOMATED CHECKS PASS — MANUAL REVIEW REMAINS")
    report=[
        "# M6.5 Qwen hidden & neighborhood provenance audit","",
        f"**Outcome:** {status}","",
        f"**FAIL:** {results_fail}  **REVIEW:** {review}","",
        f"Manifest: \`{manifest_path}\`",
        f"Hidden SQLite (read-only): \`{sqlite_path}\`",
        f"Neighborhood cache (read-only): \`{neighbor_path}\`",
        "","| Check | Status | Detail |","|---|---|---|",
    ]
    for row in rows:
        report.append("| "+row["check"]+" | "+row["status"]+" | "+
                      row["detail"].replace("|","/").replace("\n"," ")+" |")
    report+=["","## Interpretation","",
             "- PASS here verifies selected content-addressed keys and cache "
             "shapes only, **not** faithful hidden states or full cache coverage.",
             "- Code uses image + task-definition + relationship text, "
             "without an outcome value in the Qwen prompt.",
             "- Neighborhood features use city, tile ID, geocoordinates "
             "and RemoteCLIP vectors. This audit checks saved metadata, "
             "not pixel-level recomputation of every feature.",
             "- Neighborhood reads include held-city and Education tiles "
             "as unlabeled spatial context (transductive source-CSV imagery).",
             "- Education labels were inspected in earlier development; "
             "this report is not independent Education evidence.",
             "- Manual approval of transductive neighbor assumptions and "
             "cache-origin traceability is still required.",
             "- No official test files, Education outcomes, model inference, "
             "or training were used in this audit.",""]
    output.mkdir(parents=True,exist_ok=True)
    dest=output/"CACHE_PROVENANCE_REPORT.md"
    temp=dest.with_name(dest.name+".tmp")
    temp.write_text("\n".join(report))
    os.replace(temp,dest)
    csv_path=output/"CACHE_PROVENANCE_CHECKS.csv"
    with csv_path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=("check","status","detail"))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[m65-cache-audit] outcome={status} report={dest}",flush=True)
    if results_fail:
        raise SystemExit(2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workspace",type=Path,default=NEW)
    p.add_argument("--old-root",type=Path,default=OLD)
    p.add_argument("--full-dir",type=Path,
                   default=Path("runs/k7/m62_full_seed42"))
    p.add_argument("--neighbor-cache",type=Path,
                   default=Path("runs/k7/m65_neighbors_k8.pt"))
    p.add_argument("--output",type=Path,
                   default=Path("runs/k7/m65_cache_provenance_audit"))
    p.add_argument("--samples-per-task",type=int,default=3)
    run(p.parse_args())
