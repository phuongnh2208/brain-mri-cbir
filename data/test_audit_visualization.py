"""Kiểm thử tự động đảm bảo điểm NCC / Cosine hiển thị luôn thuộc đúng hai Image ID được vẽ."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
import dedup_utils as du  # noqa: E402
import verify_dedup_links as vdl  # noqa: E402

OUT_DIR = ROOT / "outputs" / "thesis_experiments" / "01_dataset_audit"
TAB_DIR = OUT_DIR / "tables"


def test_layer1_exact_duplicate_pair() -> None:
    df = pd.read_csv(ROOT / "data/processed/master_manifest.csv", keep_default_na=False)
    id_to_row = {r["image_id"]: r for _, r in df.iterrows()}
    l1_b = df[(df["source_dataset"] == "brisc2025") & (df["dup_of"].astype(str).str.strip() != "")].iloc[0]
    l1_a = id_to_row[str(l1_b["dup_of"])]
    assert l1_a["h_pix"] == l1_b["h_pix"]
    c1 = du.crop_black_border(vdl.imread_gray(ROOT / l1_a["image_path"]))
    c2 = du.crop_black_border(vdl.imread_gray(ROOT / l1_b["image_path"]))
    assert c1.shape == c2.shape and int(np.abs(c1.astype(int) - c2.astype(int)).max()) == 0
    print("[PASS] test_layer1_exact_duplicate_pair")


def test_layer2_exact_image_id_not_pid_shortcut() -> None:
    df = pd.read_csv(ROOT / "data/processed/master_manifest.csv", keep_default_na=False)
    id_to_row = {r["image_id"]: r for _, r in df.iterrows()}
    ver = json.loads((OUT_DIR / "dedup_verification.json").read_text(encoding="utf-8"))

    bri_id = ver["target_investigation"]["brisc_image_id"]
    exact_fig_id = ver["target_investigation"]["actual_top1_match"]["figshare_image_id"]
    recorded_ncc = float(ver["target_investigation"]["actual_top1_match"]["ncc_score"])
    recorded_t = int(ver["target_investigation"]["actual_top1_match"]["transformation_id"])

    im_bri = vdl.imread_gray(ROOT / id_to_row[bri_id]["image_path"])
    im_exact = vdl.imread_gray(ROOT / id_to_row[exact_fig_id]["image_path"])
    recomp_ncc, recomp_t = vdl.ncc_pair_8orient(im_bri, im_exact)
    assert abs(recomp_ncc - recorded_ncc) < 1e-4, f"NCC mismatch: {recomp_ncc} vs {recorded_ncc}"
    assert recomp_t == recorded_t, f"Transform mismatch: {recomp_t} vs {recorded_t}"

    # Phải bác bỏ cặp sai theo PID (figshare_2373)
    im_wrong = vdl.imread_gray(ROOT / id_to_row["figshare_2373"]["image_path"])
    wrong_ncc, _ = vdl.ncc_pair_8orient(im_bri, im_wrong)
    assert wrong_ncc < 0.60, f"Unexpectedly high NCC for wrong PID slice: {wrong_ncc}"
    print(f"[PASS] test_layer2_exact_image_id_not_pid_shortcut (exact={recomp_ncc:.4f}, wrong_pid_slice={wrong_ncc:.4f})")


def test_layer3_direct_edge_consistency() -> None:
    df = pd.read_csv(ROOT / "data/processed/master_manifest.csv", keep_default_na=False)
    id_to_row = {r["image_id"]: r for _, r in df.iterrows()}
    ver = json.loads((OUT_DIR / "dedup_verification.json").read_text(encoding="utf-8"))
    l3 = ver["layer3_direct_edge_verification"]["displayed_direct_pair"]

    im_bri = vdl.imread_gray(ROOT / id_to_row[l3["brisc_image_id"]]["image_path"])
    im_fig = vdl.imread_gray(ROOT / id_to_row[l3["figshare_image_id"]]["image_path"])
    recomp_ncc, _ = vdl.ncc_pair_8orient(im_bri, im_fig)
    assert abs(recomp_ncc - float(l3["direct_ncc_8orient"])) < 1e-4
    assert recomp_ncc < 0.98 and float(l3["dinov2_cosine_similarity"]) >= 0.965
    print(f"[PASS] test_layer3_direct_edge_consistency (cos={l3['dinov2_cosine_similarity']:.4f}, ncc={recomp_ncc:.4f})")


def test_all_2086_ncc_ge98_mapping_integrity() -> None:
    map_df = pd.read_csv(TAB_DIR / "07_brisc_figshare_ncc_mapping.csv", keep_default_na=False)
    ge98 = map_df[map_df["ncc_score"].astype(float) >= 0.98]
    assert len(ge98) == 2086, f"Expected 2086 pairs >= 0.98, got {len(ge98)}"
    assert (ge98["pid_matches_manifest"].astype(str).str.lower() == "true").all(), "PID mismatch in NCC>=0.98!"
    assert float(ge98["ncc_diff_abs"].astype(float).max()) < 1e-4, "NCC diff >= 1e-4!"
    print("[PASS] test_all_2086_ncc_ge98_mapping_integrity (2086/2086 verified)")


if __name__ == "__main__":
    test_layer1_exact_duplicate_pair()
    test_layer2_exact_image_id_not_pid_shortcut()
    test_layer3_direct_edge_consistency()
    test_all_2086_ncc_ge98_mapping_integrity()
    print("=== ALL 4 AUDIT VISUALIZATION & MAPPING TESTS PASSED ===")
