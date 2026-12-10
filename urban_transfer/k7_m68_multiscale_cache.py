"""Versioned read/build k1/k4/k8 physical-tile neighbor tensor.

Only frozen RemoteCLIP vectors and same-city physical coordinates are read.
The k8 slice reuses the audited original immutable M6.5 neighborhood
cache verbatim to ensure directly matched fixed-k8 control.
"""
import hashlib
import json
import os
from pathlib import Path
import torch

from urban_transfer.k7_m65_neighborhood import (
    city_neighborhood_features,load_or_build_neighborhood)


def multiscale_neighbor_cache(frame,visual,manifest_path,k8_path,output):
    manifest_path=Path(manifest_path).resolve()
    k8_path=Path(k8_path).resolve()
    output=Path(output)
    if output.resolve()==k8_path:
        raise ValueError("Multi-scale output must not overwrite original K8")
    if not k8_path.is_file():
        raise FileNotFoundError("Existing K8 cache must already exist")
    manifest_sha=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    k8_sha=hashlib.sha256(k8_path.read_bytes()).hexdigest()
    dims=3*visual.shape[-1]+2
    metadata={"schema":"k7-m68-multiscale-neighbors-v1",
              "scales":[1,4,8],"manifest_sha256":manifest_sha,
              "original_k8_sha256":k8_sha,
              "n_rows":len(frame),"visual_dim":int(visual.shape[1])}
    if output.is_file():
        cached=torch.load(output,map_location="cpu",weights_only=True)
        if cached.get("metadata")!=metadata:
            raise ValueError("Existing multiscale cache provenance mismatch")
        context=cached["context"]
        if context.shape!=(len(frame),3*dims) or not torch.isfinite(context).all():
            raise ValueError("Corrupt multi-scale cache")
        print(f"[m68] CACHE HIT {output}",flush=True)
        return context
    if output.exists():
        raise FileExistsError("Multiscale cache path exists but is not a file")
    print("[m68] Building unlabeled K1 and K4 neighborhoods...",flush=True)
    k1=city_neighborhood_features(frame,visual,k=1)
    k4=city_neighborhood_features(frame,visual,k=4)
    # Strictly reuse original K8, and never write or re-create it.
    k8=load_or_build_neighborhood(frame,visual,manifest_path,k8_path,k=8)
    context=torch.cat((k1,k4,k8),dim=-1)
    if context.shape!=(len(frame),3*dims) or not torch.isfinite(context).all():
        raise ValueError("Nonfinite/mismatched multiscale features")
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=output.with_name(output.name+".tmp")
    torch.save({"metadata":metadata,"context":context},temp)
    os.replace(temp,output)
    print(f"[m68] CACHE SAVED {output} shape={tuple(context.shape)}",
          flush=True)
    return context
