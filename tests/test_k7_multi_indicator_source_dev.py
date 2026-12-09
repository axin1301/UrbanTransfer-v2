"""CPU unit checks for S2/S3 source-only index and model semantics."""
import unittest
import numpy as np
import pandas as pd
import torch

from scripts.run_k7_multi_indicator_source_dev import (
    SharedTaskRegressor,extra_indices,stats_for,unseen_scale)


class MultiIndicatorTests(unittest.TestCase):
    def setUp(self):
        self.df=pd.DataFrame({
            "city":["A","A","A","A","B","B","B","B","C","C","C","C"],
            "image_name":["x","y","x","y","z","z","w","w","h","h","h","h2"],
            "indicator_column":[
                "population_count","food_accessibility",
                "nighttime_light_intensity","nighttime_light_intensity",
                "population_count","nighttime_light_intensity",
                "food_accessibility","nighttime_light_intensity",
                "population_count","nighttime_light_intensity",
                "digital_total_cell_intensity","nighttime_light_intensity"]})
        self.fit=np.asarray([0,1,4,6],dtype=np.int64)
        self.held=np.asarray([8],dtype=np.int64)

    def test_extra_fit_only_source_fit_tiles(self):
        fit,held=extra_indices(self.df,self.fit,self.held,
                               "nighttime_light_intensity")
        self.assertEqual(fit.tolist(),[2,3,5,7])
        self.assertEqual(held.tolist(),[9,11])
        self.assertFalse(set(fit)&set(held))

    def test_proxy_never_in_training_stats(self):
        y=torch.arange(len(self.df),dtype=torch.float32)
        names=self.df.indicator_column.astype(str).tolist()
        s2=stats_for(y,names,self.fit,np.asarray([2,3,5,7]),"s2")
        s3=stats_for(y,names,self.fit,np.asarray([2,3,5,7]),"s3")
        self.assertEqual(set(s2),{"population_count","food_accessibility"})
        self.assertEqual(set(s3),set(s2)|{"nighttime_light_intensity"})
        vec={task:torch.randn(16) for task in (
            "population_count","food_accessibility",
            "nighttime_light_intensity","digital_total_cell_intensity")}
        moments=unseen_scale(s3,vec,"digital_total_cell_intensity")
        self.assertEqual(len(moments),2)
        with self.assertRaises(ValueError):
            unseen_scale(s3,vec,"population_count")

    def test_task_conditioned_model_output(self):
        model=SharedTaskRegressor(8,26,16)
        with torch.no_grad():
            z=model(torch.randn(4,8),torch.randn(4,4),
                    torch.randn(4,26),torch.randn(4,16))
        self.assertEqual(tuple(z.shape),(4,))
        self.assertTrue(bool(torch.isfinite(z).all()))


if __name__=="__main__":
    unittest.main()
