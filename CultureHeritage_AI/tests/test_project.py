import unittest
import numpy as np
import pandas as pd
from src.data import load_raw, prepare, split_data, DATA_PATH, FEATURES
from src.inference import make_input, predict, load_bundle, read_metrics

class TestProject(unittest.TestCase):
    def test_input(self):
        x=make_input({"Medium":" Oil on Canvas ", "Nationality":"(French)", "Height (cm)":40})
        self.assertEqual(list(x.columns),FEATURES)
        self.assertEqual(x.iloc[0]["Medium"],"oil on canvas")
        self.assertEqual(x.iloc[0]["Nationality"],"french")
        self.assertTrue(np.isnan(x.iloc[0]["Width (cm)"]))
        with self.assertRaises(ValueError): make_input({})
    @unittest.skipUnless(DATA_PATH.exists(),"Download dataset for data test")
    def test_real_data(self):
        raw=load_raw(); df,audit=prepare(raw)
        self.assertGreaterEqual(len(df),20000)
        self.assertGreaterEqual(raw.shape[1],12)
        self.assertFalse(df.duplicated(FEATURES).any())
        xtr,xv,xt,*_=split_data(df)
        self.assertFalse(set(xtr.index)&set(xv.index))
        self.assertFalse(set(xtr.index)&set(xt.index))
        self.assertFalse(set(xv.index)&set(xt.index))
    def test_real_models(self):
        m=read_metrics()
        for name in m["results"]:
            _,bundle,model=load_bundle(name)
            scores=predict({"Medium":"oil on canvas","Height (cm)":70,"Width (cm)":50},bundle,model)
            self.assertEqual(len(scores),8)
            self.assertAlmostEqual(float(scores.score.sum()),1.0,places=5)
            self.assertEqual(sum(map(sum,m["confusion_matrices"][name])),m["split"]["test"])

if __name__=="__main__": unittest.main()
