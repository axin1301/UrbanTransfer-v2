"""M6.8 indicator-conditioned multi-scale spatial M6.5 DEV modules.

Frozen visual baseline, original Qwen-VL tokens, routers, experts, loss
and zero-initialized bounded residual are inherited unchanged.
Only the spatial branch changes: semantic task embedding selects k=1,4,8
plus an explicit 'no-neighbor' option, before city-task fusion.
"""
import torch
from torch import nn
from urban_transfer.k7_m65_neighborhood_student import NeighborhoodCityIndicatorResidual


class FixedK8FromMultiscale(NeighborhoodCityIndicatorResidual):
    """Exact fixed-K8 M6.5 computation with packed k1/k4/k8 input."""
    scales=(1,4,8)

    def condition(self,visual,context,tokens,neighborhood=None):
        dim=self.neighborhood_dim
        if neighborhood is None or neighborhood.shape!=(len(visual),3*dim):
            raise ValueError("Expected packed k1/k4/k8 neighborhood")
        return super().condition(visual,context,tokens,neighborhood[:,2*dim:])


class IndicatorMultiscaleNeighborhood(NeighborhoodCityIndicatorResidual):
    """Qwen definition+relation conditioned multi-scale (including null).

    The same neighborhood encoder processes each geographic radius.
    Task and local evidence score each scale; the null branch admits
    genuinely avoiding unhelpful neighboring tiles. The original
    neighborhood_gate/local normalization remains intact.
    """
    scales=(1,4,8)

    def __init__(self,visual_dim,mllm_dim,*,hidden=128,heads=4,
                 group_counts=(32,16,16),max_residual=.5):
        super().__init__(visual_dim,mllm_dim,hidden=hidden,heads=heads,
                         group_counts=group_counts,
                         max_residual=max_residual)
        self.spatial_scale_score=nn.Sequential(
            nn.LayerNorm(hidden*3),
            nn.Linear(hidden*3,hidden),nn.GELU(),
            nn.Linear(hidden,1))
        self.spatial_null_score=nn.Sequential(
            nn.LayerNorm(hidden*2),
            nn.Linear(hidden*2,1))
        # Equal zero starting logits give nondegenerate all-scale support;
        # trainable parameters can learn task-conditional choices.
        nn.init.zeros_(self.spatial_scale_score[-1].weight)
        nn.init.zeros_(self.spatial_scale_score[-1].bias)
        nn.init.zeros_(self.spatial_null_score[-1].weight)
        nn.init.zeros_(self.spatial_null_score[-1].bias)

    def _spatial_task(self,task):
        return task

    def spatial_weights(self,visual,context,tokens,neighborhood):
        dim=self.neighborhood_dim
        if (visual.ndim!=2 or context.shape!=(len(visual),4)
            or tokens.ndim!=3 or tokens.shape[0]!=len(visual)
            or neighborhood is None
            or neighborhood.shape!=(len(visual),3*dim)):
            raise ValueError("Expected visual, geo, Qwen tokens, packed k1/k4/k8")
        _,definition,relation=self.split(tokens)
        local=self.spatial(torch.cat((visual.float(),context.float()),dim=-1))
        d=self.definition_tokens(definition).mean(1)
        r=self.relation_tokens(relation).mean(1)
        task=self.task_query(torch.cat((d,r),dim=-1))
        # [B,3,D] -> [B,3,H]; no source task ID or labels supplied.
        scales=neighborhood.float().reshape(len(visual),3,dim)
        embedded=self.neighborhood_encoder(scales)
        spatial_task=self._spatial_task(task)
        task_b=spatial_task[:,None,:].expand_as(embedded)
        local_b=local[:,None,:].expand_as(embedded)
        scores=self.spatial_scale_score(
            torch.cat((local_b,task_b,embedded),dim=-1)).squeeze(-1)
        null=self.spatial_null_score(
            torch.cat((local,spatial_task),dim=-1))
        weights=torch.softmax(torch.cat((scores,null),dim=1),dim=1)
        nearby=(weights[:,:3,None]*embedded).sum(dim=1)
        gate=self.neighborhood_gate(torch.cat((local,nearby),dim=-1))
        city=self.neighborhood_norm(local+gate*nearby)
        return city,task,weights

    def condition(self,visual,context,tokens,neighborhood=None):
        city,task,_=self.spatial_weights(visual,context,tokens,neighborhood)
        image,_,_=self.split(tokens)
        query=self.city_task_query(torch.cat((city,task,city*task),dim=-1))
        visual_keys=self.visual_tokens(image)
        global_visual=visual_keys.mean(1)
        centered=visual_keys-global_visual.unsqueeze(1)
        attended,_=self.cross_attention(
            query.unsqueeze(1),centered,centered,need_weights=False)
        attended=attended.squeeze(1)
        fused=self.fusion(torch.cat(
            (city,task,attended,self.global_visual(global_visual)),dim=-1))
        return torch.cat((city,task,fused),dim=-1),city,task,fused,attended


class IndicatorBlindMultiscale(IndicatorMultiscaleNeighborhood):
    """Same multi-scale architecture/parameters, but no semantic spatial gate.

    All downstream City×Indicator cross-attention and source task heads
    still receive semantic tokens. This only ablates semantic influence
    on choosing a spatial scale, not semantic influence everywhere.
    """
    def _spatial_task(self,task):
        return torch.zeros_like(task)
