"""CPU unit checks for pure Digital source-scale crossover logic."""
import unittest
import numpy as np
from scripts.run_k7_multi_indicator_calibration_crossover import (
    diagnostic_statistics,swap_table)


class CalibrationCrossoverTests(unittest.TestCase):
    def test_bias_variance_identity_and_two_by_two(self):
        target=np.array([1.,2.,4.,5.],dtype=np.float64)
        raw={"s2":np.array([.5,1.,2.,3.]),
             "s3":np.array([.1,1.1,2.1,3.2])}
        scales={"s2":(1.,2.),"s3":(2.,3.)}
        rows=swap_table(raw,target,scales,"digital_total_cell_intensity")
        self.assertEqual(len(rows),4)
        self.assertEqual({(r["model"],r["source_scale"])
                          for r in rows},
                         {("s2","s2"),("s2","s3"),
                          ("s3","s2"),("s3","s3")})
        for row in rows:
            self.assertAlmostEqual(row["mse_log1p"],
                 row["bias_squared"]+row["centered_error_mse"],places=10)
        self.assertAlmostEqual(rows[0]["pearson"],rows[1]["pearson"],places=12)
        self.assertAlmostEqual(rows[2]["pearson"],rows[3]["pearson"],places=12)

    def test_crossed_mse_and_invalid_scales(self):
        z=np.array([1.,2.,3.])
        truth=np.array([1.,2.,3.])
        exact=diagnostic_statistics(z,truth,(0.,1.))
        shifted=diagnostic_statistics(z,truth,(1.,1.))
        self.assertAlmostEqual(exact["mse_log1p"],0.)
        self.assertAlmostEqual(shifted["mse_log1p"],1.)
        with self.assertRaises(ValueError):
            diagnostic_statistics(z,truth,(0.,-1.))


if __name__=="__main__":
    unittest.main()
