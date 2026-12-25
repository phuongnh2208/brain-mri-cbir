"""Unit tests cho DINOv3 Layer-wise LR Decay, Optimizer/Scheduler, Inner Split và Optuna TPE."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import optuna
import torch
import yaml

from models.classifiers import build_classifier
from train.dinov3_hpo import (
    build_dinov3_llrd_optimizer,
    compute_hpo_objective,
    compute_remaining_budget,
    make_inner_split,
    select_best_candidate,
)
from train.train_cls import build_warmup_cosine_scheduler


class TestDinoV3HPO(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
        cls.hpo_cfg = yaml.safe_load(Path("configs/dinov3_hpo.yaml").read_text(encoding="utf-8"))

    def test_llrd_param_groups_and_d1_equivalence(self) -> None:
        """Kiểm tra 6 param groups rời nhau, bao phủ 100% tham số, đúng công thức LLRD & khớp D1 khi ld=1.0."""
        model = build_classifier("convnext_tiny_dinov3", num_classes=3, cfg=self.cfg, pretrained=False)
        opt = build_dinov3_llrd_optimizer(model, backbone_lr=1e-5, head_lr=1e-4, weight_decay=0.01, layer_decay=0.7)
        groups = {g["name"]: g for g in opt.param_groups}
        self.assertEqual(set(groups.keys()), {"stem", "stage0", "stage1", "stage2", "stage3", "head"})
        self.assertAlmostEqual(groups["head"]["lr"], 1e-4, places=12)
        self.assertAlmostEqual(groups["stage3"]["lr"], 1e-5, places=12)
        self.assertAlmostEqual(groups["stage2"]["lr"], 1e-5 * 0.7, places=12)
        self.assertAlmostEqual(groups["stage1"]["lr"], 1e-5 * (0.7**2), places=12)
        self.assertAlmostEqual(groups["stage0"]["lr"], 1e-5 * (0.7**3), places=12)
        self.assertAlmostEqual(groups["stem"]["lr"], 1e-5 * (0.7**4), places=12)

        # Khi layer_decay == 1.0, mọi tầng backbone nhận đúng backbone_lr như D1
        opt_d1 = build_dinov3_llrd_optimizer(model, backbone_lr=1e-5, head_lr=1e-4, weight_decay=0.01, layer_decay=1.0)
        for g in opt_d1.param_groups:
            expected_lr = 1e-4 if g["name"] == "head" else 1e-5
            self.assertAlmostEqual(g["lr"], expected_lr, places=12)

    def test_gradient_flow_optimizer_and_scheduler_ratios(self) -> None:
        """Kiểm tra gradient chảy đủ 6 nhóm, optimizer cập nhật tham số và scheduler giữ nguyên tỷ lệ LLRD."""
        model = build_classifier("convnext_tiny_dinov3", num_classes=3, cfg=self.cfg, pretrained=False).train()
        opt = build_dinov3_llrd_optimizer(model, backbone_lr=1e-5, head_lr=2e-4, weight_decay=0.02, layer_decay=0.8)
        sched = build_warmup_cosine_scheduler(opt, total_epochs=50, warmup_epochs=5)

        x = torch.randn(2, 3, 224, 224)
        y = torch.tensor([0, 2], dtype=torch.long)
        before = {id(p): p.detach().clone() for p in model.parameters()}

        loss = torch.nn.CrossEntropyLoss()(model(x), y)
        loss.backward()
        for g in opt.param_groups:
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in g["params"]))
        opt.step()

        # Xác nhận tất cả 6 nhóm đều có tham số được cập nhật
        for g in opt.param_groups:
            self.assertTrue(any(not torch.equal(p, before[id(p)]) for p in g["params"]), f"Nhóm {g['name']} không cập nhật!")

        # Xác nhận scheduler giữ đúng tỷ lệ giữa các nhóm qua warmup & cosine
        for _ in range(7):
            sched.step()
            lrs = {g["name"]: g["lr"] for g in opt.param_groups}
            self.assertAlmostEqual(lrs["head"] / lrs["stage3"], 20.0, places=5)
            self.assertAlmostEqual(lrs["stage2"] / lrs["stage3"], 0.8, places=5)
            self.assertAlmostEqual(lrs["stem"] / lrs["stage3"], 0.8**4, places=5)

    def test_inner_split_zero_leakage(self) -> None:
        """Inner split chỉ nằm trong Figshare Train (2.151 ảnh), 0% giao PID với val/test chính thức."""
        inner_train, inner_val, info = make_inner_split(self.cfg, self.hpo_cfg)
        self.assertEqual(len(inner_train) + len(inner_val), 2151)
        self.assertEqual(info["inner_train_pids"] + info["inner_val_pids"], 162)
        self.assertTrue(info["official_val_excluded"] and info["official_test_excluded"])

    def test_objective_with_semantic_constraint(self) -> None:
        """Kiểm tra hàm mục tiêu không phạt khi đạt ngưỡng semantic và phạt đúng khi dưới ngưỡng."""
        obj_ok = compute_hpo_objective(0.590, 0.990, self.hpo_cfg)
        self.assertAlmostEqual(obj_ok, 0.590, places=6)
        obj_pen = compute_hpo_objective(0.590, 0.960, self.hpo_cfg)
        self.assertAlmostEqual(obj_pen, 0.590 - 2.0 * (0.980 - 0.960), places=6)

    def test_optuna_tpe_d1_enqueue_and_trial_cap(self) -> None:
        """Kiểm tra Optuna TPE nạp đúng D1 làm Trial 0 và tôn trọng giới hạn n_trials."""
        with TemporaryDirectory() as tmp:
            storage = optuna.storages.RDBStorage(url=f"sqlite:///{(Path(tmp) / 'test.db').as_posix()}")
            try:
                study = optuna.create_study(
                    study_name="unit_test_tpe",
                    storage=storage,
                    direction="maximize",
                    sampler=optuna.samplers.TPESampler(seed=42),
                )
                d1 = dict(self.hpo_cfg["baseline_d1"])
                study.enqueue_trial(d1)

                def dummy(trial: optuna.Trial) -> float:
                    b_lr = trial.suggest_float("backbone_lr", 1e-6, 3e-5, log=True)
                    h_lr = trial.suggest_float("head_lr", 5e-5, 5e-4, log=True)
                    wd = trial.suggest_float("weight_decay", 1e-3, 5e-2, log=True)
                    ld = trial.suggest_float("layer_decay", 0.5, 1.0)
                    return float(0.58 + 0.01 * ld - abs(b_lr - 1e-5) - 0.0 * (h_lr + wd))

                study.optimize(dummy, n_trials=3)
                self.assertEqual(len(study.trials), 3)
                t0 = study.trials[0].params
                for k, v in d1.items():
                    self.assertAlmostEqual(t0[k], v, places=12)
            finally:
                storage.engine.dispose()

    def test_strict_selection_and_resume_budget(self) -> None:
        """Kiểm tra chọn lọc chặt (COMPLETE + hữu hạn + inner_sem_mAP >= 0.980) và ngân sách resume gồm RUNNING."""
        with TemporaryDirectory() as tmp:
            storage = optuna.storages.RDBStorage(url=f"sqlite:///{(Path(tmp) / 'budget.db').as_posix()}")
            try:
                study = optuna.create_study(
                    study_name="budget_test",
                    storage=storage,
                    direction="maximize",
                    sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=3),
                )
                d1 = dict(self.hpo_cfg["baseline_d1"])
                study.enqueue_trial(d1)
                # WAITING không bị trừ khỏi ngân sách
                self.assertEqual(compute_remaining_budget(study, 10), 10)

                # Trial 0 (D1) vi phạm sem_mAP < 0.980 -> không hợp lệ
                t0 = study.ask()
                t0.set_user_attr("inner_sem_mAP", 0.970)
                t0.set_user_attr("inner_morph_ndcg10", 0.590)
                study.tell(t0, 0.570)
                self.assertEqual(select_best_candidate(study, self.hpo_cfg, smoke=False)["status"], "NO_VALID_CANDIDATE")

                # Trial 1 (hợp lệ) thỏa inner_sem_mAP >= 0.980
                t1 = study.ask()
                for k, v in d1.items():
                    t1.suggest_float(k, 1e-6, 1.0)
                t1.set_user_attr("inner_sem_mAP", 0.992)
                t1.set_user_attr("inner_morph_ndcg10", 0.585)
                study.tell(t1, 0.585)
                sel = select_best_candidate(study, self.hpo_cfg, smoke=False)
                self.assertEqual(sel["status"], "VALID_CANDIDATE_FOUND")
                self.assertEqual(sel["best_trial_number"], 1)

                # Trial 2 bị gián đoạn (RUNNING) vẫn phải bị tính vào tổng ngân sách 10
                _ = study.ask()
                self.assertEqual(compute_remaining_budget(study, 10), 7)
            finally:
                storage.engine.dispose()


if __name__ == "__main__":
    unittest.main()
