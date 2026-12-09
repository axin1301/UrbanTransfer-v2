"""Read-only 2x2 Digital pseudo-zero-shot calibration crossover.

Rows: frozen S2/S3 model outputs; columns: source-derived S2/S3
zero-shot affine scales. No training/recalibration on Digital labels.
Writes entirely into a NEW output folder, never into pseudo checkpoints.
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.run_k7_m62_full import validate_full
from scripts.run_k7_m65_dev_intervention import validate_dev_provenance
from scripts.run_k7_multi_indicator_source_dev import (
    ARMS,CORE,EXTRA,PROXIES,OLD,SharedTaskRegressor,extra_indices,
    load_frozen_text,stats_for,unseen_scale,write_csv)
from urban_transfer.k7_feature_cache import read_tensor_cache
from urban_transfer.k7_m65_neighborhood import load_or_build_neighborhood


def diagnostic_statistics(z,truth,scale):
    """No fitted parameters. Fixed positive affine source-only scale."""
    mean,std=map(float,scale)
    if not np.isfinite(mean) or not np.isfinite(std) or std<=0:
        raise ValueError("Invalid source-only output moments")
    pred=mean+std*z
    err=pred-truth
    centered=err-err.mean()
    pstd=float(np.std(pred))
    tstd=float(np.std(truth))
    correlation=(float(np.corrcoef(pred,truth)[0,1])
                 if min(pstd,tstd)>1e-10 else float("nan"))
    return dict(mse_log1p=float(np.mean(err**2)),
                pearson=correlation,bias=float(np.mean(err)),
                bias_squared=float(np.mean(err)**2),
                centered_error_mse=float(np.mean(centered**2)),
                pred_mean=float(np.mean(pred)),pred_std=pstd,
                truth_mean=float(np.mean(truth)),truth_std=tstd,
                mae_log1p=float(np.mean(np.abs(err))))


def swap_table(raw,truth,scales,task):
    """2x2 predictions using exactly the SAME held-out indices and labels."""
    result=[]
    for arm in ARMS:
        z=np.asarray(raw[arm],dtype=np.float64)
        if z.shape!=truth.shape or not np.isfinite(z).all():
            raise ValueError("Invalid or mismatched raw predictions")
        for calibration in ARMS:
            stats=diagnostic_statistics(z,truth,scales[calibration])
            result.append(dict(task=task,model=arm,source_scale=calibration,
                               n_rows=len(truth),source_mean=scales[calibration][0],
                               source_std=scales[calibration][1],
                               **stats))
    return result


@torch.inference_mode()
def raw_infer(model,ids,visual,geo,neighbor,text,task,device,batch):
    model.eval()
    out=[]
    vector=text[task].to(device)
    for begin in range(0,len(ids),batch):
        chosen=ids[begin:begin+batch]
        task_vector=vector[None,:].expand(len(chosen),-1)
        z=model(visual[chosen].to(device),
                geo[chosen].to(device),
                neighbor[chosen].to(device),task_vector)
        out.extend(z.detach().cpu().numpy().tolist())
    return np.asarray(out,dtype=np.float64)


def verify_checkpoint(path,arm,config):
    saved=torch.load(path,map_location="cpu",weights_only=True)
    if saved.get("signature")!={"arm":arm,**config}:
        raise ValueError(f"{arm}: checkpoint run signature mismatch")
    if saved.get("epoch")!=20:
        raise ValueError(f"{arm}: incomplete checkpoint; epoch != 20")
    return saved


def format_report(rows,verified):
    keyed={(r["model"],r["source_scale"]):r for r in rows}
    lines=[
        "# Digital pseudo-zero-shot 2×2 source-only calibration crossover",
        "",
        "**No new fitting, no target-label calibration and no Education scoring.**",
        "Both source-affine calibrations are estimated solely from the",
        "Population/Food source-fit labels (S2) or those plus Nightlight",
        "(S3). The exact same Digital held-city examples are used in each cell.",
        "",
        "| Frozen model | S2 source scale MSE ↓ | S3 source scale MSE ↓ | "
        "S2 source scale bias | S3 source scale bias | Pearson (either scale) |",
        "|---|---:|---:|---:|---:|---:|"
    ]
    for arm in ARMS:
        a=keyed[(arm,"s2")]
        b=keyed[(arm,"s3")]
        lines.append(
            f"| {arm} | {a['mse_log1p']:.3f} | {b['mse_log1p']:.3f} | "
            f"{a['bias']:+.3f} | {b['bias']:+.3f} | {a['pearson']:.3f} |")
    lines.extend(["","## Source-derived calibration parameters","",
        "| Calibration source | Mean | Std |",
        "|---|---:|---:|"])
    for arm in ARMS:
        value=keyed[("s2",arm)]
        lines.append(f"| {arm} | {value['source_mean']:.3f} | "
                     f"{value['source_std']:.3f} |")
    lines.extend(["","## Mechanism diagnostics","",
        "For each model/scale pair: **MSE = bias² + centered-error MSE**.",
        "If changing the source-only scale at a fixed model largely",
        "reproduces the deterioration, output-scale transfer is implicated.",
        "If S3 is worse than S2 using the **same scale**, that cannot be",
        "explained by differences between these two affine calibrations.",
        "Pearson is invariant to positive affine scales, so each model's",
        "Pearson should be the same in both columns.",
        "",
        "| Model | Scale | Bias² | Centered error MSE | Prediction std |",
        "|---|---|---:|---:|---:|"])
    for r in rows:
        lines.append(f"| {r['model']} | {r['source_scale']} | "
                     f"{r['bias_squared']:.3f} | "
                     f"{r['centered_error_mse']:.3f} | "
                     f"{r['pred_std']:.3f} |")
    a=keyed[("s2","s2")]["mse_log1p"]
    b=keyed[("s3","s3")]["mse_log1p"]
    scale_effect=keyed[("s2","s3")]["mse_log1p"]-a
    model_effect=b-keyed[("s2","s3")]["mse_log1p"]
    lines.extend(["","## One ordered decomposition (not a causal attribution)","",
                  f"- Original diagonal MSE difference S3−S2: {b-a:+.3f}.",
                  f"- First swap S2→S3 source scale **on S2 model**: {scale_effect:+.3f}.",
                  f"- Then swap S2→S3 model **at fixed S3 scale**: {model_effect:+.3f}.",
                  "- This ordering is descriptive; source scale and model",
                  "  effects may interact, so it is not a unique decomposition.",
                  "",
                  "## Provenance","",
                  f"- {verified['task']} held-city rows: {verified['n_rows']}.",
                  "- Original pseudo run configuration and both epoch-20",
                  "  checkpoint signatures verified before inference.",
                  "- Only frozen source-task moments and frozen Qwen3 text",
                  "  embeddings used for unseen-task scales.",
                  "- Source tensor-cache Education labels immediately redacted",
                  "  in memory; no Education or official-test metrics.",
                  "- This analysis reuses a development-evaluated proxy task;",
                  "  it does not establish independent target generalization.",
                  ""])
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-dir",type=Path,
                        default=Path("runs/k7/m62_full_seed42"))
    parser.add_argument("--dev-dir",type=Path,
                        default=Path("runs/k7/m65_neighborhood_dev_seed42"))
    parser.add_argument("--neighbor-cache",type=Path,
                        default=Path("runs/k7/m65_neighbors_k8.pt"))
    parser.add_argument("--text-cache-dir",type=Path,
                        default=Path("runs/ktrans_text"))
    parser.add_argument("--pseudo-dir",type=Path,
                        default=Path("runs/k7/multi_indicator_s2_s3_proxy_digital_seed42"))
    parser.add_argument("--output",type=Path,
                        default=Path("runs/k7/multi_indicator_digital_calibration_crossover_v1"))
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--batch-size",type=int,default=256)
    args=parser.parse_args()
    if args.batch_size<=0:
        parser.error("--batch-size must be positive")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm is unavailable")
    root=Path.cwd().resolve()
    old=OLD.resolve()
    target=args.output.resolve()
    if root not in target.parents or old in target.parents or target==old:
        raise ValueError("Output must be in the new working repository")
    if args.output.is_symlink() or args.output.resolve()==args.pseudo_dir.resolve():
        raise ValueError("Output must not overwrite pseudo checkpoint folder")
    if (args.output/"REPORT.md").is_file() and (args.output/"SUMMARY.csv").is_file():
        print(f"[multi-cal] ALREADY COMPLETE {args.output}",flush=True)
        return
    config_path=args.pseudo_dir/"config.json"
    cfg=json.loads(config_path.read_text())
    if (cfg.get("schema")!="multi_indicator_shared_task_conditioned_v1"
        or cfg.get("stage")!="pseudo"
        or cfg.get("proxy_held") not in PROXIES
        or cfg.get("arms")!=list(ARMS)
        or cfg.get("education_labels_used") is not False):
        raise ValueError("Not a compatible pseudo-zero-shot S2/S3 run")
    task=cfg["proxy_held"]
    if task!="digital_total_cell_intensity":
        raise ValueError("This first crossover is pre-registered for digital_total_cell_intensity")
    manifest_path=(args.full_dir/"full_manifest.json").resolve()
    manifest=json.loads(manifest_path.read_text())
    frame,x,geo,y,names=read_tensor_cache(
        Path(manifest["tensor_cache"]),Path(manifest["source_csv"]),
        Path(manifest["image_root"]),Path(manifest["feature_dir"]),
        manifest["remoteclip_model"])
    splits=validate_full(frame,manifest)
    y=y.clone()
    edu=np.flatnonzero(
        frame.indicator_column.astype(str).to_numpy()=="education_accessibility")
    y[torch.as_tensor(edu,dtype=torch.long)]=float("nan")
    _,core,held,cities,_=validate_dev_provenance(
        args.dev_dir,manifest_path,frame,splits,y,names)
    extra,_=extra_indices(frame,core,held,EXTRA)
    _,proxy_held=extra_indices(frame,core,held,task)
    sha=lambda data:hashlib.sha256(data).hexdigest()
    if (sha(manifest_path.read_bytes())!=cfg["manifest_sha256"]
        or sha(core.tobytes())!=cfg["core_fit_sha256"]
        or sha(extra.tobytes())!=cfg["extra_fit_sha256"]
        or cities!=cfg["held_cities"]
        or sha(args.neighbor_cache.read_bytes())!=cfg["neighbor_sha256"]):
        raise ValueError("Pseudo experiment dataset/split/cache signature mismatch")
    nb=load_or_build_neighborhood(frame,x,manifest_path,
                                  args.neighbor_cache,k=8)
    text,text_file=load_frozen_text(args.text_cache_dir)
    if (sha(text_file.read_bytes())!=cfg["text_cache_sha256"]
        or str(text_file)!=cfg["text_cache_path"]):
        raise ValueError("Frozen task-text embeddings changed")
    saved={arm:verify_checkpoint(
        args.pseudo_dir/arm/"checkpoint_last.pt",arm,cfg) for arm in ARMS}
    scales={arm:unseen_scale(stats_for(y,names,core,extra,arm),
                            text,task) for arm in ARMS}
    device=torch.device(args.device)
    raw={}
    for arm in ARMS:
        model=SharedTaskRegressor(x.shape[1],nb.shape[1],
                                  len(next(iter(text.values())))).to(device)
        model.load_state_dict(saved[arm]["model"],strict=True)
        raw[arm]=raw_infer(model,proxy_held,x,geo,nb,text,task,
                            device,args.batch_size)
        print(f"[multi-cal] inferred model={arm} "
              f"Digital rows={len(proxy_held)}",flush=True)
        del model
    truth=y[torch.as_tensor(proxy_held,dtype=torch.long)].numpy().astype(np.float64)
    if not np.isfinite(truth).all():
        raise ValueError("Missing or non-finite Digital held-city labels")
    rows=swap_table(raw,truth,scales,task)
    lookup={(r["model"],r["source_scale"]):r for r in rows}
    # Check that both diagonal cells match the recorded original pseudo
    # run, up to 3dp serialization tolerance (same frozen vectors/weights).
    for arm in ARMS:
        with (args.pseudo_dir/arm/"metrics.csv").open(newline="") as stream:
            recorded=[r for r in csv.DictReader(stream)
                      if r["task"]==task]
        if len(recorded)!=1:
            raise ValueError(f"{arm}: missing or duplicate recorded Digital metric")
        for metric in ("mse_log1p","pearson","bias"):
            expected=float(recorded[0][metric])
            actual=lookup[(arm,arm)][metric]
            if abs(expected-actual)>0.0015:
                raise ValueError(
                    f"{arm} original Digital {metric} mismatch: "
                    f"recorded={expected:.3f} recomputed={actual:.3f}")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError("Output not empty; use a new versioned folder")
    args.output.mkdir(parents=True,exist_ok=True)
    write_csv(args.output/"SUMMARY.csv",rows)
    provenance={"protocol":"multi_indicator_calibration_crossover_v1",
                "pseudo_run":str(args.pseudo_dir.resolve()),
                "pseudo_config_sha256":sha(config_path.read_bytes()),
                "manifest_sha256":cfg["manifest_sha256"],
                "source_scale_only":True,"no_training":True,
                "education_labels_used":False,"official_test_access":False,
                "task":task,"n_rows":len(proxy_held)}
    (args.output/"config.json").write_text(json.dumps(provenance,indent=2)+"\n")
    (args.output/"REPORT.md").write_text(format_report(rows,provenance))
    print("[multi-cal] diagonal metrics match prior pseudo run",flush=True)
    print(f"[multi-cal] COMPLETE {args.output}",flush=True)


if __name__=="__main__":
    main()
