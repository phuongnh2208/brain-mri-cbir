import unittest

import numpy as np
import pandas as pd

from cbir.extract import LABEL, PID, aligned, disjoint, fingerprint, normalize
from cbir.faiss_index import build, search, verify
from cbir.metrics_cbir import aggregate, evaluate, metrics
from cbir.visualize_global import exact


class TestGlobal(unittest.TestCase):
    def test_norm(self):
        x=normalize([[3,4]])
        np.testing.assert_allclose(x,[[.6,.8]])
        self.assertEqual(x.dtype,np.float32)
        for bad in [[[0,0]],[[np.nan,1]],[[0,np.inf]]]:
            with self.assertRaises(ValueError):
                normalize(bad)

    def test_cosine_faiss_tie(self):
        g=normalize([[3,4],[3,4],[-4,3]])
        q=normalize([[1,0]])
        scores,order=search(build(g),q)
        verify(g,q,scores,order)
        np.testing.assert_array_equal(order,[[0,1,2]])
        np.testing.assert_allclose(scores,[[.6,.6,-.8]])

    def test_metrics(self):
        rel=np.array([1,0,1,0,0,0,0,0,0,0,1],bool)
        m=metrics(rel,np.arange(11))
        for k,v in {"P@1":1,"P@5":.4,"P@10":.2,"R@5":2/3,"R@10":2/3,
                    "AP":(1+2/3+3/11)/3,"nDCG@10":1.5/(1+1/np.log2(3)+.5)}.items():
            self.assertAlmostEqual(m[k],v)
        self.assertTrue(np.isnan(metrics(~np.ones(11,bool),np.arange(11))["AP"]))

    def test_aggregation(self):
        rows=pd.DataFrame({LABEL:["a","a","b","c"],PID:["x","x","y","z"],
                           "AP":[1,.5,0,.25],"relevant":[1]*4})
        summary,_,_=aggregate(rows)
        self.assertEqual(summary["mAP"],1.75/4)
        self.assertAlmostEqual(summary["macro_mAP"],1/3)

    def test_diversity(self):
        g=pd.DataFrame({LABEL:["a","a","b","a"],PID:["x","x","y","z"],"image_id":list("abcd")})
        q=pd.DataFrame({LABEL:["a"],PID:["q"],"image_id":["Q"]})
        rows,top=evaluate(g,q,[np.arange(4)],[np.array([1,.9,.8,.7])],"patient_diverse")
        self.assertEqual(top.gallery_id.tolist(),["a","c","d"])
        self.assertEqual(rows.relevant.iloc[0],2)
        self.assertAlmostEqual(rows.AP.iloc[0],(1+2/3)/2)

    def test_leaks(self):
        a=pd.DataFrame({"image_id":["a"],PID:["x"],"h_pix":["h"]})
        b=pd.DataFrame({"image_id":["b"],PID:["y"],"h_pix":["j"]})
        disjoint(a,b)
        for col in a:
            with self.assertRaises(ValueError):
                disjoint(a,b.assign(**{col:a[col]}))

    def test_alignment_and_image_lookup(self):
        df=pd.DataFrame({"image_id":["a","b"],PID:["x","x"],"image_path":["1.png","2.png"]})
        x=normalize([[1,0],[0,1]])
        aligned(x,["a","b"],df)
        with self.assertRaises(ValueError):
            aligned(x,["b","a"],df)
        self.assertEqual(exact(df.set_index("image_id"),"b"),"2.png")

    def test_fingerprint(self):
        config=dict(weights="w",preprocessing="p",manifest="m",model="a",split="train")
        for key in config:
            self.assertNotEqual(fingerprint(config),fingerprint({**config,key:"changed"}))
