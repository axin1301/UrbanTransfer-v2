"""Independent S2/S3 frozen-feature multi-indicator source-city study.

Not M6.5 architecture, and never modifies frozen M6.5 Final.
Education outcomes and official test remain unaccessed. Two stages:
'source' checks held-city Pop/Food (plus Nightlight in S3);
'pseudo' additionally scores held-out Digital indicator zero-shot.
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from scripts.run_k7_m62_full import validate_full
from scripts.run_k7_m65_full import city_dev_split
from scripts.run_k7_m65_dev_intervention import validate_dev_provenance
from urban_transfer.k7_feature_cache import read_tensor_cache
from urban_transfer.k7_m65_neighborhood import load_or_build_neighborhood
from urban_transfer.ktrans_text import qwen_task_vectors,cache_path
from urban_transfer.task_profiles import task_texts

CORE=("population_count","food_accessibility")
EXTRA="nighttime_light_intensity"
PROXIES=("digital_total_cell_intensity","digital_modernization_tmi")
ARMS=("s2","s3")
OLD=Path("/pfs/lustrep4/scratch/project_462001163/xiyanxin/UrbanMoE/UrbanTransfer-v2")


def extra_indices(frame,source_fit,source_held,task):
    """Match extra supervision to existing DEV-fit physical tiles only."""
    city=frame.city.astype(str).to_numpy()
    tile=frame.image_name.astype(str).to_numpy()
    names=frame.indicator_column.astype(str).to_numpy()
    fit_tiles={(city[int(i)],tile[int(i)]) for i in source_fit}
    held_cities=set(city[source_held].tolist())
    fit=np.asarray([int(i) for i in np.flatnonzero(names==task)
                    if (city[i],tile[i]) in fit_tiles],dtype=np.int64)
    held=np.asarray([int(i) for i in np.flatnonzero(names==task)
                     if city[i] in held_cities],dtype=np.int64)
    if len(fit)<2 or len(held)<2 or set(city[fit])&held_cities:
        raise ValueError(f"{task} fit/held split invalid: {len(fit)}/{len(held)}")
    return fit,held


class SharedTaskRegressor(nn.Module):
    """Single task-conditioned model; no task-specific trainable heads."""
    def __init__(self,vd,nd,td,hidden=128):
        super().__init__()
        self.visual=nn.Sequential(nn.LayerNorm(vd+4),
             nn.Linear(vd+4,hidden),nn.GELU(),nn.Linear(hidden,hidden))
        self.neighbor=nn.Sequential(nn.LayerNorm(nd),
             nn.Linear(nd,hidden),nn.GELU(),nn.Linear(hidden,hidden))
        self.task=nn.Sequential(nn.LayerNorm(td),
             nn.Linear(td,hidden),nn.GELU(),nn.Linear(hidden,hidden))
        self.regressor=nn.Sequential(nn.LayerNorm(3*hidden),
             nn.Linear(3*hidden,hidden),nn.GELU(),nn.Linear(hidden,1))

    def forward(self,v,g,n,t):
        z=self.visual(torch.cat((v.float(),g.float()),dim=-1))
        z=z+self.neighbor(n.float())
        a=self.task(t.float())
        return self.regressor(torch.cat((z,a,z*a),dim=-1)).squeeze(-1)


def stats_for(y,names,core,extra,arm):
    tasks=CORE if arm=="s2" else (*CORE,EXTRA)
    ids=core if arm=="s2" else np.concatenate((core,extra))
    stats={}
    for task in tasks:
        selected=np.asarray([int(i) for i in ids if names[int(i)]==task])
        values=y[selected].numpy().astype(np.float64)
        if len(values)<2 or not np.isfinite(values).all():
            raise ValueError("Invalid source task stats: "+task)
        stats[task]=(float(values.mean()),max(float(values.std()),.001))
    return stats


def unseen_scale(stats,vectors,task):
    if task in stats:
        raise ValueError("Proxy label leakage into source fit")
    keys=list(stats)
    similarities=torch.tensor([
        F.cosine_similarity(vectors[task],vectors[k],dim=0).item()
        for k in keys])
    weights=torch.softmax(similarities/.2,dim=0).tolist()
    return tuple(sum(w*stats[t][j] for w,t in zip(weights,keys))
                 for j in (0,1))


def evaluate(model,task,ids,x,geo,neighbor,text,y,scale,device,batch,stage,arm):
    prediction=[]
    model.eval()
    with torch.inference_mode():
        for start in range(0,len(ids),batch):
            ix=ids[start:start+batch]
            t=text[task].to(device).unsqueeze(0).expand(len(ix),-1)
            pred=model(x[ix].to(device),geo[ix].to(device),
                       neighbor[ix].to(device),t)
            prediction.extend(pred.cpu().numpy().tolist())
    prediction=np.asarray(prediction,dtype=np.float64)*scale[1]+scale[0]
    target=y[ids].numpy().astype(np.float64)
    error=prediction-target
    return {"stage":stage,"arm":arm,"task":task,"n_rows":len(ids),
            "mse_log1p":float(np.mean(error**2)),
            "pearson":float(np.corrcoef(prediction,target)[0,1])
                if min(np.std(prediction),np.std(target))>1e-10
                else float("nan"),
            "bias":float(error.mean()),
            "mae_log1p":float(np.abs(error).mean())}


def write_csv(path,rows):
    temp=path.with_suffix(".tmp")
    with temp.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows([{k:f"{v:.3f}" if isinstance(v,float) else v
                           for k,v in row.items()} for row in rows])
    os.replace(temp,path)


def load_frozen_text(root):
    # Old Qwen text-cache is read-only; never recompute it on GPU.
    model_id="Qwen/Qwen3-Embedding-0.6B"
    location=cache_path(root,model_id,"short",task_texts("short"))
    if not location.is_file():
        fallback=OLD/"runs/ktrans_text"
        if not cache_path(fallback,model_id,"short",task_texts("short")).is_file():
            raise FileNotFoundError("Qwen3 task-vector cache missing at both "+
                                    str(root)+" and "+str(fallback))
        root=fallback
    selected_cache=cache_path(root,model_id,"short",task_texts("short"))
    vectors=qwen_task_vectors(root=root,only_cached=True,profile="short")
    required=set((*CORE,EXTRA,*PROXIES))
    if not required<=set(vectors):
        raise ValueError("Qwen3 text cache does not include required tasks")
    return ({t:F.normalize(vectors[t].float(),dim=0) for t in required},
            selected_cache.resolve())


def train_arm(arm,path,signature,core,extra,names,x,geo,nb,text,y,
              stats,initial,cpu_rng,gpu_rng,args,device):
    checkpoint=path/"checkpoint_last.pt"
    finished=path/"metrics.csv"
    tasks=CORE if arm=="s2" else (*CORE,EXTRA)
    if finished.is_file():
        saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if saved.get("signature")!=signature or saved.get("epoch")!=20:
            raise ValueError("Completed arm provenance mismatch: "+arm)
        print(f"[multi] HIT completed arm={arm}",flush=True)
        with finished.open(newline="") as file:
            return None,list(csv.DictReader(file))
    torch.set_rng_state(cpu_rng.clone())
    if gpu_rng is not None:
        torch.cuda.set_rng_state(gpu_rng.clone(),device=device)
    model=SharedTaskRegressor(x.shape[1],nb.shape[1],
                              len(next(iter(text.values())))).to(device)
    model.load_state_dict(initial,strict=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    generator=torch.Generator().manual_seed(4203)
    extra_generator=torch.Generator().manual_seed(4303)
    start_epoch=0
    if checkpoint.is_file():
        saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
        if saved.get("signature")!=signature:
            raise ValueError("Resume config mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["core_shuffle"])
        extra_generator.set_state(saved["extra_shuffle"])
        torch.set_rng_state(saved["cpu_rng"])
        if device.type=="cuda":
            torch.cuda.set_rng_state(saved["gpu_rng"],device=device)
        start_epoch=int(saved["epoch"])
        print(f"[multi] RESUME {arm} after epoch={start_epoch}",flush=True)
    path.mkdir(parents=True,exist_ok=True)
    for epoch in range(start_epoch,args.epochs):
        start=time.monotonic()
        model.train()
        order=torch.randperm(len(core),generator=generator)
        if arm=="s3":
            additional=extra[torch.randperm(len(extra),
                                    generator=extra_generator).numpy()]
        losses=[]
        for first in range(0,len(order),args.batch_size):
            ix=core[order[first:first+args.batch_size].numpy()]
            if arm=="s3":
                count=min(len(ix)//2,len(additional))
                offset=(first//args.batch_size*count)%len(additional)
                ix=np.concatenate((ix,additional[
                    (np.arange(count)+offset)%len(additional)]))
            batch_names=[names[int(i)] for i in ix]
            emb=torch.stack([text[t] for t in batch_names]).to(device)
            targets=torch.tensor([
                (float(y[int(i)])-stats[t][0])/stats[t][1]
                for i,t in zip(ix,batch_names)],
                dtype=torch.float32,device=device)
            optimizer.zero_grad(set_to_none=True)
            out=model(x[ix].to(device),geo[ix].to(device),
                      nb[ix].to(device),emb)
            mask_names=np.asarray(batch_names)
            parts=[F.mse_loss(out[torch.as_tensor(mask_names==t,
                         device=device)],targets[
                         torch.as_tensor(mask_names==t,device=device)])
                   for t in tasks if (mask_names==t).any()]
            if len(parts)!=len(tasks):
                raise ValueError("Unbalanced batch missing a source task")
            loss=torch.stack(parts).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        state={"signature":signature,"epoch":epoch+1,
               "model":{k:v.detach().cpu().clone()
                        for k,v in model.state_dict().items()},
               "optimizer":optimizer.state_dict(),
               "core_shuffle":generator.get_state(),
               "extra_shuffle":extra_generator.get_state(),
               "cpu_rng":torch.get_rng_state()}
        if device.type=="cuda":
            state["gpu_rng"]=torch.cuda.get_rng_state(device=device)
        tmp=checkpoint.with_suffix(".tmp")
        torch.save(state,tmp)
        os.replace(tmp,checkpoint)
        print(f"[multi] {arm} epoch={epoch+1}/20 loss={np.mean(losses):.3f} "
              f"elapsed_s={time.monotonic()-start:.3f} checkpoint_saved=True",
              flush=True)
    return model,None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preflight",action="store_true",
                   help="Validate existing caches and split counts without writing/training")
    p.add_argument("--stage",choices=("source","pseudo"),default="source")
    p.add_argument("--proxy-held",choices=PROXIES,default=PROXIES[0])
    p.add_argument("--full-dir",type=Path,
                   default=Path("runs/k7/m62_full_seed42"))
    p.add_argument("--dev-dir",type=Path,
                   default=Path("runs/k7/m65_neighborhood_dev_seed42"))
    p.add_argument("--neighbor-cache",type=Path,
                   default=Path("runs/k7/m65_neighbors_k8.pt"))
    p.add_argument("--text-cache-dir",type=Path,default=Path("runs/ktrans_text"))
    p.add_argument("--output",type=Path,
                   default=Path("runs/k7/multi_indicator_s2_s3_source_seed42"))
    p.add_argument("--epochs",type=int,default=20)
    p.add_argument("--batch-size",type=int,default=256)
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=p.parse_args()
    if args.epochs!=20 or args.batch_size!=256:
        p.error("Fixed 20 epochs / batch256 / seed42 source protocol")
    if args.device=="cuda" and not torch.cuda.is_available():
        raise RuntimeError("No GPU available")
    root=Path.cwd().resolve()
    target=args.output.resolve()
    old=OLD.resolve()
    if root not in target.parents or old in target.parents or target==old:
        raise ValueError("Output must be in NEW working project")
    if args.output.is_symlink():
        raise ValueError("Output cannot be symlink")
    manifest_path=(args.full_dir/"full_manifest.json").resolve()
    manifest=json.loads(manifest_path.read_text())
    frame,x,geo,y,names=read_tensor_cache(
        Path(manifest["tensor_cache"]),Path(manifest["source_csv"]),
        Path(manifest["image_root"]),Path(manifest["feature_dir"]),
        manifest["remoteclip_model"])
    splits=validate_full(frame,manifest)
    # The shared tensor cache contains all six labels because it predates
    # this experiment. Redact Education labels in memory immediately:
    # no optimizer, metric, scale or diagnostic can access them.
    y=y.clone()
    education_ids=np.flatnonzero(
        frame.indicator_column.astype(str).to_numpy()=="education_accessibility")
    y[torch.as_tensor(education_ids,dtype=torch.long)]=float("nan")
    _,core,held,cities,_=validate_dev_provenance(
        args.dev_dir,manifest_path,frame,splits,y,names)
    extra,extra_held=extra_indices(frame,core,held,EXTRA)
    if args.stage=="pseudo":
        proxy_train,proxy_held=extra_indices(frame,core,held,args.proxy_held)
        # Proxy training labels are NEVER accessed; only these ids are used.
        if set(proxy_train)&set(core.tolist()+extra.tolist()):
            raise ValueError("Proxy fit labels overlap source fit")
    cache_path_=args.neighbor_cache
    if not cache_path_.is_file():
        raise FileNotFoundError("Existing read-only K8 cache required")
    nb_saved=torch.load(cache_path_,map_location="cpu",weights_only=True)
    h=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    expected={"manifest_sha256":h,"k":8,"n_rows":len(frame),
              "visual_dim":int(x.shape[1]),"schema":"city-neighborhood-v1"}
    if nb_saved.get("metadata")!=expected:
        raise ValueError("Neighborhood cache provenance mismatch")
    nb=nb_saved["context"]
    text,text_file=load_frozen_text(args.text_cache_dir)
    if args.preflight:
        print("[multi-preflight] PASS fixed original source-city DEV split")
        print(f"[multi-preflight] source_fit={len(core)} source_held={len(held)} "
              f"nightlight_fit={len(extra)} nightlight_held={len(extra_held)}")
        print(f"[multi-preflight] frozen_visual={tuple(x.shape)} "
              f"frozen_neighbor={tuple(nb.shape)} "
              f"text_dim={len(next(iter(text.values())))}")
        print(f"[multi-preflight] Qwen3 text cache={text_file}")
        if args.stage=="pseudo":
            print(f"[multi-preflight] proxy_held_task={args.proxy_held} "
                  f"proxy_eval_rows={len(proxy_held)} "
                  "proxy_fit_labels_used=0")
        print("[multi-preflight] no model training, no outputs written, "
              "Education outcomes redacted",flush=True)
        return
    config={"schema":"multi_indicator_shared_task_conditioned_v1",
            "stage":args.stage,
            "proxy_held":args.proxy_held if args.stage=="pseudo" else None,
            "manifest_sha256":h,
            "text_cache_path":str(text_file),
            "text_cache_sha256":hashlib.sha256(
                text_file.read_bytes()).hexdigest(),
            "neighbor_sha256":hashlib.sha256(
                cache_path_.read_bytes()).hexdigest(),
            "core_fit_sha256":hashlib.sha256(core.tobytes()).hexdigest(),
            "extra_fit_sha256":hashlib.sha256(extra.tobytes()).hexdigest(),
            "held_cities":cities,"epochs":20,"batch_size":256,"seed":42,
            "arms":list(ARMS),"source_tasks":list((*CORE,EXTRA)),
            "education_labels_used":False,"official_test_access":False,
            "context":"transductive source-CSV K8 unlabeled imagery",
            "fairness":"Identical Pop/Food rows/steps; S3 additionally "
                       "trains on Nightlight, so FLOPs and label budget differ."}
    args.output.mkdir(parents=True,exist_ok=True)
    cfg=args.output/"config.json"
    if cfg.is_file():
        if json.loads(cfg.read_text())!=config:
            raise ValueError("Run configuration changed")
    else:
        if any(args.output.iterdir()):
            raise FileExistsError("Unexpected existing run output")
        cfg.write_text(json.dumps(config,indent=2)+"\n")
    device=torch.device(args.device)
    torch.manual_seed(42)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(42)
    template=SharedTaskRegressor(x.shape[1],nb.shape[1],
                                 len(next(iter(text.values()))))
    initial={k:v.detach().cpu().clone() for k,v in template.state_dict().items()}
    cpu=torch.get_rng_state().clone()
    gpu=(torch.cuda.get_rng_state(device=device).clone()
         if device.type=="cuda" else None)
    all_rows=[]
    for arm in ARMS:
        stats=stats_for(y,names,core,extra,arm)
        run_dir=args.output/arm
        signature={"arm":arm,**config}
        model,previous=train_arm(arm,run_dir,signature,core,extra,names,
                                 x,geo,nb,text,y,stats,initial,cpu,gpu,
                                 args,device)
        if previous is not None:
            all_rows.extend(previous)
            continue
        rows=[]
        for task in CORE:
            ix=np.asarray([int(i) for i in held if names[int(i)]==task],
                          dtype=np.int64)
            rows.append(evaluate(model,task,ix,x,geo,nb,text,y,stats[task],
                                 device,args.batch_size,args.stage,arm))
        if arm=="s3":
            rows.append(evaluate(model,EXTRA,extra_held,x,geo,nb,text,y,
                                 stats[EXTRA],device,args.batch_size,
                                 args.stage,arm))
        if args.stage=="pseudo":
            scale=unseen_scale(stats,text,args.proxy_held)
            rows.append(evaluate(model,args.proxy_held,proxy_held,x,geo,nb,
                                 text,y,scale,device,args.batch_size,
                                 args.stage,arm))
        write_csv(run_dir/"metrics.csv",rows)
        all_rows.extend(rows)
        del model
        if device.type=="cuda":
            torch.cuda.empty_cache()
    write_csv(args.output/"SUMMARY.csv",all_rows)
    report=["# S2 vs S3 multi-indicator source-city pilot","",
            "**Independent task-conditioned model, NOT M6.5 Final.**",
            "S2: Population + Food. S3: Population + Food + Nightlight.",
            "All runs use the same DEV city split, frozen RemoteCLIP, "
            "transductive K8 neighborhoods and Qwen3 cached task vectors.",
            "S3 adds labels and FLOPs; source task exposures and steps "
            "for Population/Food are paired.","",
            "| Arm | Task | N | MSE ↓ | Pearson ↑ | Bias |",
            "|---|---|---:|---:|---:|---:|"]
    for row in all_rows:
        report.append(f"| {row['arm']} | {row['task']} | "
                      f"{row['n_rows']} | {float(row['mse_log1p']):.3f} | "
                      f"{float(row['pearson']):.3f} | "
                      f"{float(row['bias']):+.3f} |")
    report.extend(["","No Education labels accessed for fit or scoring. "
                   "Pseudo-held Digital indicator uses only held-city "
                   "evaluation labels and source-imputed normalization.",
                   "No official test accessed. Single seed/city split; "
                   "no independent Education claims.",""])
    (args.output/"REPORT.md").write_text("\n".join(report))
    print(f"[multi] COMPLETE {args.output}",flush=True)


if __name__=="__main__":
    main()
