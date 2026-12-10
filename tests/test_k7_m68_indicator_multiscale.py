"""M6.8 exact M6.5 fixed-K8 equivalence and semantic spatial tests."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from urban_transfer.k7_m65_neighborhood import (
    city_neighborhood_features,load_or_build_neighborhood)
from urban_transfer.k7_m65_neighborhood_student import (
    NeighborhoodCityIndicatorResidual)
from urban_transfer.k7_m68_indicator_multiscale import (
    FixedK8FromMultiscale,IndicatorMultiscaleNeighborhood,
    IndicatorBlindMultiscale)
from urban_transfer.k7_m68_multiscale_cache import multiscale_neighbor_cache
from scripts.run_k7_m68_semantic_multiscale_dev import summarize,ARMS


class IndicatorMultiscaleTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.visual=torch.randn(4,8)
        self.geo=torch.randn(4,4)
        self.tokens=torch.randn(4,6,12)
        self.k8=torch.randn(4,3*8+2)
        self.packed=torch.cat(
            (torch.randn_like(self.k8),torch.randn_like(self.k8),self.k8),-1)
        self.kw=dict(hidden=16,heads=4,
                     group_counts=(2,2,2),max_residual=.5)

    def test_exact_fixed_adapter_matches_original_m65(self):
        original=NeighborhoodCityIndicatorResidual(8,12,**self.kw)
        fixed=FixedK8FromMultiscale(8,12,**self.kw)
        fixed.load_state_dict(original.state_dict(),strict=True)
        with torch.no_grad():
            a=original(self.visual,self.geo,self.tokens,self.k8)
            b=fixed(self.visual,self.geo,self.tokens,self.packed)
        self.assertTrue(torch.equal(a,b))

    def test_spatial_weights_normalized_with_explicit_null(self):
        model=IndicatorMultiscaleNeighborhood(8,12,**self.kw)
        city,task,weights=model.spatial_weights(
            self.visual,self.geo,self.tokens,self.packed)
        self.assertEqual(tuple(weights.shape),(4,4))
        self.assertEqual(tuple(city.shape),(4,16))
        self.assertTrue(bool(torch.allclose(
            weights.sum(-1),torch.ones(4),atol=1e-6)))
        self.assertTrue(bool(torch.allclose(
            weights,torch.full_like(weights,.25),atol=1e-6)))
        self.assertTrue(bool(torch.isfinite(
            model(self.visual,self.geo,self.tokens,self.packed)).all()))

    def test_indicator_semantics_can_change_spatial_attention(self):
        model=IndicatorMultiscaleNeighborhood(8,12,**self.kw)
        with torch.no_grad():
            # Activate a task-dependent scale selection using existing
            # module weights; no indicator labels or IDs provided.
            model.spatial_scale_score[1].weight.zero_()
            model.spatial_scale_score[1].bias.zero_()
            model.spatial_scale_score[1].weight[0,16]=1.
            model.spatial_scale_score[-1].weight.zero_()
            model.spatial_scale_score[-1].weight[0,0]=1.
            model.spatial_scale_score[-1].bias.zero_()
            model.spatial_null_score[-1].weight.zero_()
            model.spatial_null_score[-1].bias.zero_()
        alternate=self.tokens.clone()
        # Change only a semantic channel: shifting all channels would be
        # erased by token LayerNorm and is not a valid conditioning test.
        alternate[:,2:,0]+=5.
        _,_,first=model.spatial_weights(
            self.visual,self.geo,self.tokens,self.packed)
        _,_,second=model.spatial_weights(
            self.visual,self.geo,alternate,self.packed)
        self.assertGreater(torch.max(torch.abs(first-second)).item(),1e-7)

    def test_blind_gate_has_same_parameters_and_ignores_task_in_scale_choice(self):
        semantic=IndicatorMultiscaleNeighborhood(8,12,**self.kw)
        blind=IndicatorBlindMultiscale(8,12,**self.kw)
        blind.load_state_dict(semantic.state_dict(),strict=True)
        self.assertEqual(sum(p.numel() for p in blind.parameters()),
                         sum(p.numel() for p in semantic.parameters()))
        alternate=self.tokens.clone()
        alternate[:,2:,0]+=5.
        with torch.no_grad():
            # Configure nonzero scale scoring to test semantic ablation.
            for model in (blind,semantic):
                model.spatial_scale_score[1].weight.zero_()
                model.spatial_scale_score[1].bias.zero_()
                model.spatial_scale_score[1].weight[0,16]=1.
                model.spatial_scale_score[-1].weight.zero_()
                model.spatial_scale_score[-1].weight[0,0]=1.
                model.spatial_scale_score[-1].bias.zero_()
        _,_,a=blind.spatial_weights(
            self.visual,self.geo,self.tokens,self.packed)
        _,_,b=blind.spatial_weights(
            self.visual,self.geo,alternate,self.packed)
        self.assertTrue(torch.equal(a,b))

    def test_multiscale_k8_slice_equal_original_cache(self):
        frame=pd.DataFrame({
            "city":["A","A","A","B","B"],
            "image_name":["a","b","c","d","e"],
            "patch_lon":[24.,24.01,24.03,25.,25.02],
            "patch_lat":[60.,60.01,60.02,61.,61.01]})
        visual=torch.randn(5,8)
        with tempfile.TemporaryDirectory() as root:
            directory=Path(root)
            manifest=directory/"full_manifest.json"
            manifest.write_text(json.dumps({"seed":42}))
            k8file=directory/"k8.pt"
            msfile=directory/"multiscale.pt"
            k8=load_or_build_neighborhood(frame,visual,manifest,k8file,k=8)
            multi=multiscale_neighbor_cache(
                frame,visual,manifest,k8file,msfile)
            self.assertEqual(tuple(multi.shape),(5,78))
            self.assertTrue(torch.equal(multi[:,-26:],k8))
            repeated=multiscale_neighbor_cache(
                frame,visual,manifest,k8file,msfile)
            self.assertTrue(torch.equal(repeated,multi))
            self.assertTrue(torch.equal(
                multi[:,:26],city_neighborhood_features(frame,visual,k=1)))

    def test_summary_handles_resumed_csv_strings(self):
        metrics={}
        for arm in ARMS:
            metrics[arm]=[
                {"partition":"dev_held_city_"+task,
                 "n_rows":"10","mse_log1p":"1.250","pearson":"0.600",
                 "mae_log1p":"0.900","mean_bias_log1p":"-0.100",
                 "pred_std":"0.200","population_weight":"0.500"}
                for task in ("population_count","food_accessibility")]
        result=summarize(metrics)
        self.assertEqual(len(result),6)
        self.assertTrue(all(x["fixed_minus_arm_mse"]==0 for x in result))


if __name__=="__main__":
    unittest.main()
