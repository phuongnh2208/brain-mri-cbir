"""Regression: HPO v2 phai report() o moi epoch cua moi trial va khong dung lai study v1.1."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import optuna
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from train import dinov3_hpo  # noqa: E402

optuna.logging.set_verbosity(optuna.logging.WARNING)


class PrunerReport(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load((ROOT / "configs/dinov3_hpo_v2.yaml").read_text(encoding="utf-8"))
        self.pcfg = self.cfg["optuna"]["pruner"]

    def _study(self):
        return optuna.create_study(
            direction="maximize",
            pruner=optuna.pruners.MedianPruner(
                n_startup_trials=int(self.pcfg["n_startup_trials"]),
                n_warmup_steps=int(self.pcfg["n_warmup_steps"]),
                interval_steps=int(self.pcfg["interval_steps"]),
            ),
        )

    def test_every_trial_reports_every_epoch_including_startup(self):
        study = self._study()
        epochs = 8
        # trial 0-2 tot, trial 3-5 kem hon median o epoch 6 -> bi prune; moi trial deu phai co lich su day du
        scores = [0.97, 0.96, 0.95, 0.90, 0.91, 0.92]

        def obj(trial):
            for ep in range(1, epochs + 1):
                dinov3_hpo.report_and_maybe_prune(trial, scores[trial.number] + 0.001 * ep, ep, self.pcfg)
            return 0.0

        study.optimize(obj, n_trials=len(scores), catch=(optuna.TrialPruned,))
        for t in study.trials[:3]:
            self.assertEqual(sorted(t.intermediate_values), list(range(1, epochs + 1)), f"trial {t.number}")
            self.assertEqual(t.state, optuna.trial.TrialState.COMPLETE)
        for t in study.trials[3:]:
            self.assertEqual(t.state, optuna.trial.TrialState.PRUNED, f"trial {t.number}")
            self.assertEqual(max(t.intermediate_values), int(self.pcfg["n_warmup_steps"]))
        # Median tham chieu o epoch 6 gom CA trial 0-2, khong chi mot trial
        ref = sorted(study.trials[i].intermediate_values[6] for i in range(3))
        self.assertEqual(len(ref), 3)

    def test_startup_trials_are_never_pruned_even_if_bad(self):
        study = self._study()

        def obj(trial):
            for ep in range(1, 13):
                dinov3_hpo.report_and_maybe_prune(trial, 0.10, ep, self.pcfg)  # collapse nhung la startup
            return 0.0

        study.optimize(obj, n_trials=3)
        self.assertTrue(all(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials))

    def test_legacy_study_is_refused(self):
        legacy = yaml.safe_load((ROOT / "configs/dinov3_hpo.yaml").read_text(encoding="utf-8"))
        with self.assertRaises(ValueError):
            dinov3_hpo.run_study({}, legacy, smoke=True)
        v2 = self.cfg["experiment"]
        self.assertNotIn(v2["study_name"], dinov3_hpo.LEGACY_STUDY_NAMES)
        self.assertNotIn(v2["output_dir"], dinov3_hpo.LEGACY_OUTPUT_DIRS)
        self.assertEqual(Path(dinov3_hpo.DEFAULT_HPO_CFG).name, "dinov3_hpo_v2.yaml")


if __name__ == "__main__":
    unittest.main()
