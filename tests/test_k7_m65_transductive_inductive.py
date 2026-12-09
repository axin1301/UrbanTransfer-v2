"""CPU protocol checks for M6.5 transductive/inductive donor scopes."""
import unittest

import numpy as np
import pandas as pd
import torch

from urban_transfer.k7_m65_fit_only_neighborhood import fit_only_neighborhood
from scripts.run_k7_m65_transductive_inductive_dev import build_arms,summarize,ARMS


class DonorScopeTests(unittest.TestCase):
    def setUp(self):
        # A/B share physical tiles across indicators, C is a held city.
        self.frame=pd.DataFrame({
            "city":["A","A","A","A","B","B","C","C"],
            "image_name":["x","x","y","z","a","b","h1","h2"],
            "patch_lon":[0.,0.,.01,.02,3.,3.01,8.,8.01],
            "patch_lat":[0.,0.,0.,0.,1.,1.,2.,2.],
            "indicator_column":["population_count","food_accessibility",
                                "population_count","population_count",
                                "population_count","food_accessibility",
                                "population_count","food_accessibility"],
        })
        self.visual=torch.tensor([[1.,0.],[1.,0.],[2.,0.],[4.,0.],
                                  [9.,0.],[10.,0.],[8.,0.],[11.,0.]])
        self.fit=np.asarray([0,1,2,4,5],dtype=np.int64)

    def test_no_held_city_donor_and_own_tile_excluded(self):
        restricted=fit_only_neighborhood(self.frame,self.visual,self.fit,k=2)
        self.assertEqual(tuple(restricted.shape),(8,8))
        torch.testing.assert_close(restricted[6:],torch.zeros_like(restricted[6:]))
        # Source-fit A x has only A y as a donor; row 1 is the
        # duplicated same physical x and MUST NOT be a donor.
        self.assertAlmostEqual(float(restricted[0,0]),2.,places=5)
        self.assertAlmostEqual(float(restricted[1,0]),2.,places=5)
        self.assertAlmostEqual(float(restricted[0,-1]),.5,places=5)
        # A z is not source fit; it can query nearby source-fit images.
        self.assertGreater(float(restricted[3,-1]),0.)

    def test_no_target_tile_features_affect_fit_only_features(self):
        before=fit_only_neighborhood(self.frame,self.visual,self.fit,k=2)
        changed=self.visual.clone()
        changed[6:]=12345.
        after=fit_only_neighborhood(self.frame,changed,self.fit,k=2)
        torch.testing.assert_close(before[:6],after[:6],rtol=0,atol=0)
        torch.testing.assert_close(after[6:],torch.zeros_like(after[6:]))

    def test_summary_accepts_resumed_csv_string_metrics(self):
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
        self.assertTrue(all(r["transductive_minus_arm_mse"]==0 for r in result))
        self.assertTrue(all(r["transductive_minus_arm_pearson"]==0 for r in result))

    def test_arms_and_no_neighborhood(self):
        transductive=torch.ones((8,8))
        arms=build_arms(self.frame,transductive,self.visual,self.fit)
        self.assertEqual(set(arms),{"transductive",
                                    "restricted_inductive",
                                    "no_neighborhood"})
        torch.testing.assert_close(arms["transductive"],transductive)
        torch.testing.assert_close(arms["no_neighborhood"],
                                   torch.zeros_like(transductive))
        torch.testing.assert_close(arms["restricted_inductive"][6:],
                                   torch.zeros((2,8)))


if __name__=="__main__":
    unittest.main()
