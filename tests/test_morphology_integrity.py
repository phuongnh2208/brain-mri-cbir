"""End-to-end negative controls against isolated copies of a synthetic run."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image
import yaml

from cbir.check_morphology import check
from cbir.evaluate_morphology import evaluate
from cbir.morphology_lock import CFG,MODELS,verify_lock
from cbir.extract import PID,LABEL


class IntegrityRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root=Path(cls.tmp.name)
        cls.source=cls.root/"source"/"train_smoke"
        cls.source.mkdir(parents=True)
        cls.cfg=yaml.safe_load(CFG.read_text())
        records=[]
        for i in range(16):
            mask=np.zeros((40,40),dtype="uint8")
            mask[4:12+i,5:21-i%5]=255
            mask[4:6+i%3,5:7+i%4]=0
            path=cls.root/f"mask{i:02d}.png"
            Image.fromarray(mask).save(path)
            records.append({"image_id":f"id{i:02d}",PID:f"p{i//2}",LABEL:"glioma","split":"train",
                            "source_dataset":"figshare","image_path":str(path),"mask_path":str(path)})
        frame=pd.DataFrame(records)
        def fixture(folder,role):
            if role!="gallery":
                raise AssertionError("Train-only fixture")
            rng=np.random.default_rng(MODELS.index(folder.name))
            vectors=rng.normal(size=(len(frame),16)).astype(np.float32)
            vectors/=np.linalg.norm(vectors,axis=1)[:,None]
            return frame.copy(),vectors,"synthetic-train-cache"
        for module in ["evaluate_morphology","morphology_audit"]:
            p=patch("cbir."+module+".cached",side_effect=fixture)
            p.start();cls.addClassCleanup(p.stop)
        evaluate(cls.cfg,True,cls.source)
        check(cls.source,cls.cfg)

    def setUp(self):
        self.out=self.root/self._testMethodName/"train_smoke"
        shutil.copytree(self.source,self.out)

    def change(self,table,col,value):
        p=self.out/(table+".csv")
        df=pd.read_csv(p,float_precision="round_trip")
        idx=df.index[df.model=="resnet50"][0]
        df.loc[idx,col]=value
        df.to_csv(p,index=False)
        with self.assertRaises((AssertionError,ValueError)):
            check(self.out,self.cfg)

    def test_modified_ndcg10(self): self.change("per_query","ndcg10",.12345)
    def test_modified_distance10(self): self.change("per_query","distance10",37.)
    def test_modified_summary(self): self.change("summary","macro_ndcg10",.12345)
    def test_modified_gain(self): self.change("top5","gain",.012345)
    def test_unexpected_nan(self): self.change("per_query","distance5",np.nan)

    def test_reordered_metadata(self):
        p=self.out/"query_features_1.csv"
        pd.read_csv(p).iloc[::-1].to_csv(p,index=False)
        with self.assertRaises(AssertionError):check(self.out,self.cfg)

    def test_config_version(self):
        cfg=dict(self.cfg,version="changed")
        p=self.root/"changed.yaml"
        p.write_text(yaml.safe_dump(cfg))
        with patch("cbir.morphology_lock.CFG",p),self.assertRaisesRegex(ValueError,"lock mismatch"):
            verify_lock(cfg)

    def test_missing_encoder(self):
        p=self.out/"run.json"
        run=json.loads(p.read_text())
        del run["cache"]["resnet50"]
        p.write_text(json.dumps(run))
        with self.assertRaisesRegex(ValueError,"roster"):check(self.out,self.cfg)
