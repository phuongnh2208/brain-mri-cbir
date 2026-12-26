"""Regression test: chia loss cua so tich luy cuoi epoch va co --eval-test cho moi mode train_cls."""
from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train import train_cls  # noqa: E402
from train.utils import accum_window_len  # noqa: E402

MODES = ["standard", "leakage_control", "dev_control", "cv5", "week3_suite"]


def _fake_summary() -> dict:
    keys = ["accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_roc_auc", "ece"]
    tm = {k: 0.9 for k in keys}
    tm["per_class_f1"] = {c: 0.9 for c in ("meningioma", "glioma", "pituitary")}
    tm["high_conf_errors_gt090"] = 1
    return {"test_metrics": tm, "split_info": {"test_samples": 10}}


class AccumWindow(unittest.TestCase):
    def test_last_window_uses_real_size(self):
        # 7 batch, accum 2 -> cua so (1,2),(3,4),(5,6),(7): batch 7 chia 1 chu khong phai 2
        got = [accum_window_len(i, 7, 2) for i in range(1, 8)]
        self.assertEqual(got, [2, 2, 2, 2, 2, 2, 1])
        # 8 batch chia het
        self.assertEqual({accum_window_len(i, 8, 2) for i in range(1, 9)}, {2})
        # accum 4, 6 batch -> 4 batch dau chia 4, 2 batch cuoi chia 2
        self.assertEqual([accum_window_len(i, 6, 4) for i in range(1, 7)], [4, 4, 4, 4, 2, 2])
        # Tong trong so moi cua so luon bang 1
        for n in range(1, 30):
            for a in (1, 2, 3, 4):
                weights = [1.0 / accum_window_len(i, n, a) for i in range(1, n + 1)]
                windows, cur = [], []
                for i, w in enumerate(weights, 1):
                    cur.append(w)
                    if i % a == 0 or i == n:
                        windows.append(sum(cur))
                        cur = []
                for s in windows:
                    self.assertAlmostEqual(s, 1.0)


class TestPolicy(unittest.TestCase):
    def test_policy_matrix(self):
        for mode in MODES:
            with self.assertRaises(ValueError, msg=f"{mode}: thieu co phai loi"):
                train_cls.resolve_test_policy(mode, False, False, False)
            self.assertTrue(train_cls.resolve_test_policy(mode, False, True, False))
            with self.assertRaises(ValueError):
                train_cls.resolve_test_policy(mode, False, True, True)
        for mode in ("standard", "leakage_control", "dev_control"):
            self.assertFalse(train_cls.resolve_test_policy(mode, False, False, True))
        for mode in ("cv5", "week3_suite"):
            with self.assertRaises(ValueError):
                train_cls.resolve_test_policy(mode, False, False, True)
        self.assertFalse(train_cls.resolve_test_policy("standard", True, False, False))

    def test_cli_fails_before_training_without_flag(self):
        for mode in MODES:
            r = subprocess.run(
                [sys.executable, "-m", "train.train_cls", "--mode", mode],
                cwd=ROOT, capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(r.returncode, 2, f"{mode}: {r.stderr[-300:]}")
            self.assertIn("--eval-test", r.stderr)
            self.assertNotIn("BAT DAU RUN", r.stdout)

    def test_eval_test_reaches_every_train_call(self):
        cfg = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            cfg["paths"]["outputs_dir"] = td
            (Path(td) / "cls").mkdir()
            cfg_path = Path(td) / "cfg.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
            for mode in MODES:
                for flag, expected in (("--eval-test", True), ("--val-only", False)):
                    if flag == "--val-only" and mode in ("cv5", "week3_suite"):
                        continue
                    with mock.patch.object(train_cls, "train_single_run", return_value=_fake_summary()) as m, \
                            mock.patch.object(train_cls, "plot_leakage_comparison"), \
                            mock.patch.object(sys, "argv", ["train_cls", "--mode", mode, "--config", str(cfg_path), flag]):
                        train_cls.main()
                    self.assertGreaterEqual(m.call_count, 1)
                    for call in m.call_args_list:
                        self.assertIs(call.kwargs.get("evaluate_test"), expected, f"{mode} {flag}")


if __name__ == "__main__":
    unittest.main()
