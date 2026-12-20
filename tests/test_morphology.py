import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import cv2

from cbir.extract import PID,LABEL,aligned,disjoint
from cbir.morphology_features import measure
from cbir.morphology_relevance import fit,transform,gains
from cbir.morphology_metrics import metrics,ideal_gains,first_per_pid
from cbir.faiss_index import build, search
from cbir.evaluate_morphology import random_prefixes, cached


class Morphology(unittest.TestCase):
    def test_shapes(self):
        a=np.zeros((101,101),np.uint8)
        cv2.circle(a,(50,50),20,1,-1)
        c=measure(a)
        self.assertAlmostEqual(c["log_area"],np.log(a.sum()/a.size))
        self.assertLess(c["eccentricity"],.01)
        self.assertAlmostEqual(c["circularity"],1,delta=.05)
        cv2.ellipse(a,(50,50),(30,20),0,0,360,1,-1)
        self.assertAlmostEqual(measure(a)["eccentricity"],np.sqrt(1-(2/3)**2),delta=.04)
        # Rasterize the same ellipse at another orientation without resampling
        # the already stair-stepped contour a second time.
        rotated=np.zeros_like(a)
        cv2.ellipse(rotated,(50,50),(30,20),31,0,360,1,-1)
        for k in ["eccentricity","solidity","circularity"]:
            self.assertAlmostEqual(measure(rotated)[k],measure(a)[k],delta=.08)
        a[:]=0; a[20:60,30:80]=1
        self.assertEqual(measure(a)["solidity"],1)
        a[20:40,45:65]=0
        self.assertLess(measure(a)["solidity"],.9)
        for im in [np.rot90(a),np.fliplr(a)]:
            for k in ["log_area","eccentricity","solidity","circularity"]:
                self.assertAlmostEqual(measure(im)[k],measure(a)[k],places=8)

    def test_components(self):
        a=np.zeros((16,16),np.uint8)
        self.assertFalse(measure(a)["valid"])
        a[0,0]=1
        self.assertFalse(measure(a)["valid"])
        a[:]=0; a[1:3,1:7]=1; a[10:13,10:14]=1
        r=measure(a)
        self.assertEqual(r["components"],2)
        self.assertEqual(r["removed_fraction"],.5)
        b=a.copy(); b[10:]=0
        self.assertEqual(r["eccentricity"],measure(b)["eccentricity"])
        self.assertEqual(measure(a,True)["removed_fraction"],0)

    def test_train_fit(self):
        f=pd.DataFrame(dict(split=["train"]*4,valid=True,log_area=[0,1,2,3],eccentricity=[0,.2,.3,.4],
                            solidity=.8,circularity=[.2,.3,.5,.8],**{PID:list("abcd"),LABEL:"a"}))
        m=fit(f,"main"); self.assertNotIn("solidity",m["weights"])
        self.assertAlmostEqual(sum(m["weights"].values()),1)
        z=transform(f,m)
        d=np.abs(z[:,None]-z).sum(axis=-1)
        np.testing.assert_allclose(d,d.T)
        self.assertTrue(np.isfinite(d).all())
        np.testing.assert_array_equal(d.diagonal(),0)
        G=gains(d,[],False);np.testing.assert_array_equal(G.diagonal(),1)
        self.assertTrue(((G>=0)&(G<=1)).all())
        np.testing.assert_array_equal(gains(np.array([0,1,2,3]),[.5,1.5,2.5],True),[3,2,1,0])
        with self.assertRaises(ValueError):fit(f.assign(split="val"),"main")
        self.assertNotIn("log_area",fit(f,"without_area")["weights"])
        self.assertNotIn("eccentricity",fit(f,"without_eccentricity")["weights"])

    def test_cache_key_rejected(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            info=dict(name=folder.name,caches={"gallery":"smoke.npz"},dimension=4)
            (folder/"run.json").write_text(json.dumps(info))
            pd.DataFrame(dict(image_id=[f"a{i:04d}" for i in range(2151)],source_dataset="figshare",
                              split="train",**{PID:"p"})).to_csv(folder/"gallery.csv",index=False)
            with self.assertRaisesRegex(ValueError,"fingerprint"):
                cached(folder,"gallery")

    def test_independent_rank_and_ideal(self):
        x=np.eye(3,dtype=np.float32); q=np.array([[.8,.6,0]],dtype=np.float32)
        _,rank=search(build(x),q)
        np.testing.assert_array_equal(rank,[[0,1,2]])
        pid=np.array(["x","x","y"])
        prefix=first_per_pid(rank[0],pid)
        np.testing.assert_array_equal(prefix,[0,2])
        for gain in [np.array([.2,.9,.5]),np.array([.9,.1,.1])]:
            ideal=ideal_gains(gain,pid,True)
            m=metrics(prefix,np.ones(3),gain,ideal)
            expected=(gain[0]+gain[2]/np.log2(3))/(ideal[0]+ideal[1]/np.log2(3))
            self.assertAlmostEqual(m["ndcg5"][0],expected)
            np.testing.assert_array_equal(rank,search(build(x),q)[1])
        gain=np.arange(12,dtype=float); ideal=np.sort(gain)[::-1]
        self.assertEqual(metrics(np.argsort(-gain),gain,gain,ideal)["ndcg10"][0],1)
        self.assertLess(metrics(np.arange(10),gain,gain,ideal)["ndcg10"][0],1)
        self.assertTrue(np.isnan(metrics([0],np.zeros(1),np.zeros(1),[0])["ndcg5"][0]))

    def test_cache_and_pid(self):
        f=pd.DataFrame({"image_id":["a","b"],PID:["p","q"]})
        x=np.eye(2,dtype=np.float32)
        aligned(x,["a","b"],f)
        for vec,ids in [(x,["b","a"]),(2*x,["a","b"])]:
            with self.assertRaises(ValueError):aligned(vec,ids,f)
        with self.assertRaises(ValueError):disjoint(f,f.assign(image_id=["c","d"]))
        pids=np.array(list("aabbcc"))
        for ranks in random_prefixes(pids,10,42)[1:]:
            for order in ranks:self.assertEqual(len(np.unique(pids[order])),3)
