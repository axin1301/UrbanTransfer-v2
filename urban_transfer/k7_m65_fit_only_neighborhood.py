"""Source-fit-only reference neighborhoods for M6.5 inductive city holdout.

Training tiles may attend to other training-city source-fit tiles only.
A held city has NO fitting-city tiles in the same city, hence its
neighborhood vector is identically zero. Own visual/geo inputs remain.
No task identity or outcome value is read.
"""
import numpy as np
import torch


def fit_only_neighborhood(frame,visual,fit_ids,k=8):
    from scipy.spatial import cKDTree

    fit_ids=np.asarray(fit_ids,dtype=np.int64)
    if k<1 or visual.ndim!=2 or len(visual)!=len(frame):
        raise ValueError("Invalid input shape or k")
    if len(fit_ids)==0 or len(np.unique(fit_ids))!=len(fit_ids):
        raise ValueError("Need unique nonempty source-fit ids")
    if np.min(fit_ids)<0 or np.max(fit_ids)>=len(frame):
        raise ValueError("Source-fit IDs out of range")
    columns={"city","image_name","patch_lon","patch_lat"}
    if not columns.issubset(frame):
        raise ValueError("Missing physical tile columns")
    city=frame.city.astype(str).to_numpy()
    tile=frame.image_name.astype(str).to_numpy()
    lon=frame.patch_lon.to_numpy(dtype=np.float64)
    lat=frame.patch_lat.to_numpy(dtype=np.float64)
    v=visual.detach().cpu().float().numpy()
    if not (np.isfinite(lon).all() and np.isfinite(lat).all() and
            np.isfinite(v).all()):
        raise ValueError("Nonfinite coordinates or visual features")
    d=v.shape[1]
    result=np.zeros((len(frame),3*d+2),dtype=np.float32)
    reference_cities=set(city[fit_ids].tolist())
    for name in sorted(reference_cities):
        rows=np.flatnonzero(city==name)
        source_rows=fit_ids[city[fit_ids]==name]
        # Distinct physical image tiles; no duplicate source-task row
        # and no own-tile cross-indicator shortcut.
        physical={}
        for i in source_rows:
            physical.setdefault(tile[int(i)],int(i))
        identifiers=sorted(physical)
        refs=np.asarray([physical[t] for t in identifiers],dtype=np.int64)
        points=np.stack((lon[refs],lat[refs]),axis=-1)
        lat0=float(np.deg2rad(points[:,1].mean()))
        scale=np.asarray([111.32*np.cos(lat0),110.574])
        tree=cKDTree(points*scale)
        query=np.stack((lon[rows],lat[rows]),axis=-1)*scale
        # k+1 candidates, then filter the query's own tile identity.
        # All available refs except the own tile are eligible.
        distances,positions=tree.query(query,k=min(k+1,len(refs)))
        distances=np.asarray(distances).reshape(len(rows),-1)
        positions=np.asarray(positions).reshape(len(rows),-1)
        for j,index in enumerate(rows):
            selected=[(float(dist),int(refs[pos]))
                      for dist,pos in zip(distances[j],positions[j])
                      if tile[int(refs[pos])]!=tile[int(index)]][:k]
            if not selected:
                continue
            donor_ids=np.asarray([index for _,index in selected])
            nearest=v[donor_ids]
            mean=nearest.mean(axis=0)
            std=nearest.std(axis=0)
            avg_distance=float(np.mean([distance for distance,_ in selected]))
            result[index]=np.concatenate((
                mean,std,v[index]-mean,
                np.asarray([np.log1p(avg_distance)/10.,
                            len(selected)/k],dtype=np.float32)))
    return torch.from_numpy(result)
