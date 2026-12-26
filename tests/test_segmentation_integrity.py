"""Negative controls use synthetic data and temporary files exclusively."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np
import pandas as pd
import yaml

from data.binary_mask import binary, read_mask
from train.check_segmentation import compare_table, consistency, hd, splits, statistics, GRID, PID
from train.metrics_seg import (SliceMap, compute_dice_iou, compute_hd95, evaluate_probs_at_threshold,
                               restore_prob_to_original)
from train.seg_provenance import fingerprint, resolve_run
from train.train_seg import load_figshare_seg_splits


class Integrity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.array = np.ones((3,3))
        self.meta = pd.DataFrame({"image_id":["a","b"], PID:["p","q"],"class_label":["c","c"]})
        self.maps = [SliceMap(i,p,self.array) for i,p in zip(self.meta.image_id,self.meta[PID])]

    def evaluate(self, probs=None, meta=None, threshold=.35):
        return evaluate_probs_at_threshold(self.maps if probs is None else probs,self.maps,
                                           self.meta if meta is None else meta,threshold)

    def test_mask_shape_broadcasting_dice_iou_hd95(self):
        for fn in (compute_dice_iou,compute_hd95):
            for bad in (self.array[:1],self.array[None]):
                with self.subTest(fn=fn,shape=bad.shape), self.assertRaises(ValueError):
                    fn(bad,self.array)

    def test_encoding_finite_and_range(self):
        for value in (2,np.nan,np.inf,-1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                binary(self.array*value)
        with self.assertRaises(ValueError):
            binary(np.array([[0,1,255]]))
        for value in (-.1,1.1,np.nan,np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.evaluate([SliceMap("a","p",self.array*value),self.maps[1]])
            with self.assertRaises(ValueError):
                self.evaluate(threshold=value)

    def test_alignment(self):
        for seq in ([],self.maps[:1],self.maps[::-1],[self.maps[0]]*2,
                    [SliceMap("a","q",self.array),self.maps[1]]):
            with self.assertRaises(ValueError):
                self.evaluate(seq)
        for ids in (["a","a"],["","b"],[None,"b"]):
            with self.assertRaises(ValueError):
                self.evaluate(meta=self.meta.assign(image_id=ids))
        s,_ = self.evaluate()
        self.assertEqual(s["tumor_only_dice"],1.)

    def test_mask_files(self):
        path = self.root/"khối u.png"
        with self.assertRaises(FileNotFoundError):
            read_mask(path,(2,2))
        expected = np.eye(2,dtype=np.uint8)
        np.testing.assert_equal(binary(expected.astype(bool)),expected)
        for scale in (1,255):
            cv2.imencode(".png",expected*scale)[1].tofile(path)
            np.testing.assert_equal(read_mask(path,(2,2)),expected)
            with self.assertRaises(ValueError):
                read_mask(path,(1,2))

    def test_non_square_geometry(self):
        original = np.zeros((180,360),np.uint8)
        original[30:120,180:300] = 1
        from data.dataset import get_transforms
        cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf8"))
        gray = original * 255
        transformed = get_transforms(cfg, is_train=False)(image=np.repeat(gray[...,None],3,axis=-1), mask=original)
        small = transformed["mask"].numpy()
        np.testing.assert_equal(small,cv2.resize(original,(224,224),interpolation=cv2.INTER_NEAREST))
        self.assertGreater(compute_dice_iou(small,transformed["image"][0].numpy() > 0)[0],.98)
        restored = restore_prob_to_original(small,180,360) >= .5
        a,b = np.argwhere(original),np.argwhere(restored)
        for fn in (np.mean,np.min,np.max):
            np.testing.assert_allclose(fn(a,axis=0),fn(b,axis=0),atol=1)
        self.assertGreater(compute_dice_iou(original,restored)[0],.98)
        self.assertAlmostEqual(hd(original.astype(bool),restored),compute_hd95(original,restored))

    def test_quantization_and_wrong_depth(self):
        p = np.array([[round(.35*65535)]],np.uint16)
        mask = np.array([[True]])
        self.assertEqual(consistency(p,mask,.35)[1:],(1,0))
        self.assertEqual(consistency(p*0,mask,.35)[1:],(1,1))
        with self.assertRaises(ValueError):
            consistency(p.astype(np.uint8),mask,.35)

    def test_checkpoint_threshold_and_config_binding(self):
        path = self.root/"model.pt"
        path.write_bytes(b"synthetic weights")
        model = dict(name="resnet50_unet",encoder_name="tu-resnet50",classes=1,in_channels=3,activation=None)
        cfg = dict(preprocess={"image_size":224},model=model,data={"image_size":224})
        ck = dict(model_name=model["name"],encoder_name=model["encoder_name"],decoder_name="unet",
                  preprocess=cfg["preprocess"],config_fingerprint=fingerprint(cfg))
        summary = dict(**ck,selected_threshold=.35,checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (self.root/"config_snapshot.yaml").write_text(yaml.safe_dump(cfg))
        (self.root/"summary.json").write_text(json.dumps(summary))
        self.assertEqual(resolve_run(path,ck,cfg)[1],.35)
        for metadata,t in ((ck,.50),({**ck,"config_fingerprint":"changed"},.35)):
            with self.assertRaises(ValueError):
                resolve_run(path,metadata,cfg,t)
        path.write_bytes(b"other weights")
        with self.assertRaises(ValueError):
            resolve_run(path,ck,cfg)

    def test_isolation(self):
        frame = self.meta.assign(split=["train","val"],h_pix=["x","y"])
        splits(frame)
        with self.assertRaises(ValueError):
            splits(frame.assign(patient_or_cluster_id=["p","p"]))
        with self.assertRaises(PermissionError):
            load_figshare_seg_splits({}, {},allow_test=True)

    def test_tampered_csv_dice_and_identity(self):
        expected = self.meta.assign(dice=[1.,0.])
        expected.assign(dice=[.9,0.],class_label=["other","c"]).to_csv(self.root/"per_image.csv",index=False)
        checks = []
        compare_table(checks,self.root,"per_image.csv",expected,"image_id")
        self.assertEqual({(r["key"],r["metric"]) for r in checks if not r["passed"]},
                         {("a","dice"),("a","class_label")})

    def test_tampered_summary(self):
        images = self.meta.assign(dice=[1.,1.],iou=[1.,1.],pred_empty=False,gt_empty=False,hd95_px=0.)
        points = pd.concat([images.assign(threshold=t) for t in GRID])
        values = dict(n_images=2,n_tumor_images=2,n_pids=2,tumor_only_dice=1.,tumor_only_iou=1.,
                      tumor_only_dice_std=0.,tumor_only_iou_std=0.,hd95_undefined_empty_pred=0)
        pd.DataFrame([dict(**values,threshold=t) for t in GRID]).to_csv(self.root/"threshold_sweep.csv",index=False)
        pd.DataFrame([dict(epoch=1,val_tumor_dice=1.)]).to_csv(self.root/"history.csv",index=False)
        summary = dict(best_epoch=1,epochs_ran=1,best_val_tumor_dice_224_at_050=1.,val_patient_macro_iou=1.,
                       val_patient_macro_dice=.6)
        for t,name in ((.35,"selected_threshold"),(.50,"default_050")):
            summary["val_metrics_at_"+name+"_orig_coords"] = dict(**values,threshold=t,hd95_px_mean=0.,hd95_px_median=0.)
        checks = []
        statistics(self.root,self.root,images,points,summary,checks)
        self.assertEqual([r["metric"] for r in checks if not r["passed"]],["val_patient_macro_dice"])


    def test_checker_process_status_on_tampered_prediction_metadata(self):
        from unittest.mock import patch
        import train.check_segmentation as checker
        run, out = self.root/"experiment", self.root/"audit"
        cache = run/"predictions"
        cache.mkdir(parents=True)
        path = run/"best_model.pt"
        path.write_bytes(b"synthetic")
        checkpoint_sha = checker.digest(path)
        manifest_rows = []
        for n,split in enumerate(("train","val"),start=1):
            key = "slice"+str(n)
            image = np.full((3,4),n,np.uint8)
            gt = np.full_like(image,255)
            prob = np.full(image.shape,65535,np.uint16)
            files = [self.root/(key+".png"),self.root/(key+"_gt.png"),
                     cache/split/"masks_orig"/(key+".png"),cache/split/"probs_orig_u16"/(key+".png")]
            for dest,arr in zip(files,(image,gt,gt,prob)):
                dest.parent.mkdir(exist_ok=True,parents=True)
                dest.write_bytes(cv2.imencode(".png",arr)[1].tobytes())
            identity = dict(image_id=key,patient_or_cluster_id="pid"+str(n),class_label="glioma",split=split)
            manifest_rows.append(dict(**identity,source_dataset="figshare",image_path=files[0],mask_path=files[1],
                                      h_pix=checker.sha256_pixels(image)))
            meta = dict(**identity,in_sample=split=="train",segmentation_threshold=.35,checkpoint_sha256=checkpoint_sha,
                        orig_height=3,orig_width=4,model_input_size=224,coord_system="original_image_coords_via_bilinear_prob_resize",
                        pred_mask_path=files[2],pred_prob_u16_path=files[3],empty_mask_flag=False,connected_component_count=1,
                        mask_area_ratio=1.,mean_foreground_prob=1.,prediction_entropy=.000002)
            csv = cache/("train_predictions_insample.csv" if split=="train" else "val_predictions.csv")
            pd.DataFrame([meta]).to_csv(csv,index=False)
        manifest = self.root/"manifest.csv"
        pd.DataFrame(manifest_rows).to_csv(manifest,index=False)
        summary = dict(manifest_sha256=checker.digest(manifest),checkpoint_sha256=checkpoint_sha,selected_threshold=.35,
                       test_locked=True)
        (run/"summary.json").write_text(json.dumps(summary))
        (run/"config_snapshot.yaml").write_text(yaml.safe_dump({"data":{"image_size":224}}))
        (cache/"export_summary.json").write_text(json.dumps(dict(**summary,checkpoint=str(path),segmentation_threshold=.35,
                                                                 train_in_sample=True,val_in_sample=False)))
        pd.DataFrame([dict(image_id="slice2",patient_or_cluster_id="pid2",class_label="glioma",dice=1.,iou=1.,hd95_px=0.,
                           gt_area_ratio=1.,pred_area_ratio=1.,gt_empty=False,pred_empty=False)]).to_csv(run/"val_per_image.csv",index=False)
        argv = ["checker","--run",str(run),"--out",str(out),"--mode","smoke"]
        with patch.multiple(checker,MANIFEST=manifest,MANIFEST_SHA=checker.digest(manifest),COHORTS=(("train",1,1),("val",1,1))), patch("sys.argv",argv):
            with self.assertRaises(SystemExit) as positive:
                checker.main()
            self.assertEqual(positive.exception.code,0)
            mutated = pd.read_csv(csv).assign(mask_area_ratio=.9)
            mutated.to_csv(csv,index=False)
            with self.assertRaises(SystemExit) as negative:
                checker.main()
            self.assertEqual(negative.exception.code,1)
            findings = pd.read_csv(out/"findings.csv")
            self.assertEqual(findings[["key","metric"]].values.tolist(),[["slice2","mask_area_ratio"]])


    def test_export_cli_publishes_complete_cache_and_rejects_reuse(self):
        from unittest.mock import patch
        import torch
        from train import predict_seg
        default = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf8"))
        seg = yaml.safe_load(Path("configs/segmentation.yaml").read_text(encoding="utf8"))
        seg["preprocess"] = default["preprocess"]
        net = torch.nn.Conv2d(3,1,1)
        path = self.root/"model.pt"
        description = dict(model_name="resnet50_unet",encoder_name="tu-resnet50",decoder_name="unet")
        torch.save(dict(**description,preprocess=seg["preprocess"],config_fingerprint=fingerprint(seg),
                        state_dict=net.state_dict()),path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.root/"config_snapshot.yaml").write_text(yaml.safe_dump(seg))
        (self.root/"summary.json").write_text(json.dumps(dict(**description,selected_threshold=.35,
                                                             checkpoint_sha256=sha,manifest_sha256="fixture")))
        img = self.root/"sample.png"
        cv2.imencode(".png",np.eye(8,dtype=np.uint8))[1].tofile(img)
        def frame(split):
            return pd.DataFrame([dict(image_id=split+"-slice",patient_or_cluster_id=split+"-pid",
                                      class_label="glioma",label_id=0,split=split,image_path=str(img),
                                      mask_path=str(img),source_dataset="figshare",is_empty_mask=False)])
        out = self.root/"cache"
        with patch("sys.argv",["export","--checkpoint",str(path),"--out-dir",str(out)]), patch.object(
                predict_seg,"load_figshare_seg_splits",return_value=(frame("train"),frame("val"),{"manifest_sha256":"fixture"})), patch.object(
                predict_seg,"build_segmenter",return_value=net):
            predict_seg.main()
            manifest = (out/"export_summary.json").read_bytes()
            self.assertEqual(json.loads(manifest)["config_fingerprint"],fingerprint(seg))
            row = pd.read_csv(out/"val_predictions.csv").iloc[0]
            self.assertTrue(Path(row.pred_prob_u16_path).is_file())
            self.assertEqual(row.checkpoint_sha256,sha)
            with self.assertRaises(FileExistsError):
                predict_seg.main()
            self.assertEqual((out/"export_summary.json").read_bytes(),manifest)
            img.unlink()
            from data.dataset import BrainMRIDataset, get_transforms
            with self.assertRaises(FileNotFoundError):
                # Existing MRI, missing required GT.
                existing = Path(row.pred_mask_path)
                BrainMRIDataset(frame("val").assign(image_path=str(existing)),get_transforms(default,False),"seg")[0]

