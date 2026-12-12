"""Tổng hợp Bảng A và kết quả đối chứng từ các lượt chạy Figshare đã xác minh."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path


MODEL_NAMES = {"resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-Tiny", "swin_tiny": "Swin-Tiny"}
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "macro_roc_auc", "ece")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_run(path: Path, split_mode: str) -> dict:
    summary = read_json(path / "summary.json")
    with (path / "history.csv").open(encoding="utf-8", newline="") as file:
        history = list(csv.DictReader(file))
    if (
        not (path / "best_model.pt").is_file()
        or not (path / "test_confusion_reliability.png").is_file()
        or summary["split_info"]["split_mode"] != split_mode
        or len(history) != summary["epochs_ran"]
        or not history
    ):
        raise ValueError(f"Hồ sơ lượt chạy thiếu hoặc không nhất quán: {path}")
    best = max(history, key=lambda row: float(row["val_macro_f1"]))
    if int(best["epoch"]) != summary["best_epoch"]:
        raise ValueError(f"Epoch tốt nhất không khớp lịch sử validation: {path}")
    return summary


def markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(row) + " |" for row in (header, ["---"] * len(header), *rows)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs=3, required=True, type=Path)
    parser.add_argument("--dev_control", type=Path, help="Có tệp đối chứng thì xuất thêm báo cáo M2")
    parser.add_argument("--xai_dir", default=Path("docs/figures/w4"), type=Path)
    parser.add_argument("--manifest_sha256")
    args = parser.parse_args()
    if args.dev_control and not args.manifest_sha256:
        parser.error("--dev_control cần --manifest_sha256")

    runs = {}
    for path in args.runs:
        run = read_run(path, "patient_disjoint_split")
        reeval = read_json(path / "reeval.json")
        if (
            run["epochs_ran"] <= 1
            or reeval["checkpoint_epoch"] != run["best_epoch"]
            or not all(reeval["val_matches_summary"].values())
            or not all(reeval["test_matches_summary"].values())
            or reeval["test_metrics"]["confusion_matrix"] != run["test_metrics"]["confusion_matrix"]
        ):
            raise ValueError(f"Kết quả tái đánh giá checkpoint không khớp: {path}")
        runs[run["model_name"]] = (path, run)
    if runs.keys() != MODEL_NAMES.keys():
        raise ValueError("Bảng A cần ba họ mô hình ResNet-50, ConvNeXt-Tiny và Swin-Tiny")
    ref = runs["resnet50"][1]
    for path, run in runs.values():
        if run["split_info"] != ref["split_info"] or run["seed"] != ref["seed"]:
            raise ValueError(f"Split hoặc seed khác lượt chạy tham chiếu: {path}")

    rows = []
    classes = ("glioma", "meningioma", "pituitary")
    for name in MODEL_NAMES:
        path, run = runs[name]
        for split in ("val", "test"):
            metrics = run[f"{split}_metrics"]
            rows.append({
                "model": name, "split": split, "run_dir": path.as_posix(), "seed": run["seed"],
                "best_epoch": run["best_epoch"], "epochs_ran": run["epochs_ran"],
                "samples": run["split_info"][f"{split}_samples"],
                "peak_vram_gb": run["peak_vram_gb"], "train_time_sec": run["train_time_sec"],
                **{key: metrics[key] for key in METRICS},
                **{f"f1_{label}": metrics["per_class_f1"][label] for label in classes},
            })
    table = runs["resnet50"][0].parent / "week4_cls_comparison.csv"
    with table.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not args.dev_control:
        print(table)
        return

    combined = read_json(args.dev_control)
    controls = {}
    for arm in ("patient", "random"):
        run = read_run(Path(combined[arm]["run_dir"]), f"dev_control_{arm}")
        if run != combined[arm] or run["model_name"] != "resnet50" or run["seed"] != ref["seed"]:
            raise ValueError(f"Kết quả đối chứng không nhất quán: {arm}")
        controls[arm] = run
    patient, random = (controls[arm]["split_info"] for arm in ("patient", "random"))
    for field in ("pool_samples", "pool_pids", "train_samples", "val_samples", "test_samples"):
        if patient[field] != random[field]:
            raise ValueError(f"Hai nhánh đối chứng khác quy mô {field}")
    if patient["leaked_pids_train_test"] or patient["leaked_pids_train_val"]:
        raise ValueError("Nhánh đối chứng theo PID bị rò rỉ")
    if sum(patient[f"{split}_samples"] for split in ("train", "val", "test")) != patient["pool_samples"]:
        raise ValueError("Tổng số lát cắt đối chứng khác pool phát triển")
    if patient["pool_pids"] != ref["split_info"]["train_pids"] + ref["split_info"]["val_pids"]:
        raise ValueError("Số PID đối chứng khác train+val đã khóa")

    xai = read_json(args.xai_dir / "gradcampp_quant_vs_gt_mask.json")
    if xai.keys() != MODEL_NAMES.keys() or any(m["n"] != ref["split_info"]["test_samples"] for m in xai.values()):
        raise ValueError("Kết quả Grad-CAM++ thiếu mô hình hoặc ảnh test")
    if not (args.xai_dir / "gradcampp_compare_3models.png").is_file():
        raise ValueError("Thiếu hình Grad-CAM++ so sánh ba mô hình")

    report = [
        "# M2 — Kết quả phân lớp u não trên Figshare", "", "## Bảng A — So sánh mô hình", "",
        f"Seed {ref['seed']}. Tập test đã khóa gồm {ref['split_info']['test_samples']} lát cắt từ "
        f"{ref['split_info']['test_pids']} PID. Checkpoint được chọn theo Macro-F1 validation.", "",
        f"SHA-256 của manifest dùng khi bàn giao là `{args.manifest_sha256}`.", "",
        *markdown_table(
            ["Mô hình", "Tập", "Epoch tốt nhất", "Accuracy", "Macro-P", "Macro-R", "Macro-F1", "Macro AUC", "ECE", "F1 glioma", "F1 meningioma", "F1 pituitary"],
            [[MODEL_NAMES[r["model"]], r["split"], str(r["best_epoch"]),
              *[f"{r[k]:.4f}" for k in METRICS], *[f"{r[f'f1_{c}']:.4f}" for c in classes]] for r in rows],
        ), "", f"[Bảng A dạng CSV](../{table.as_posix()})", "",
    ]
    for name, (path, _) in runs.items():
        report.append(f"- {MODEL_NAMES[name]} [ma trận nhầm lẫn và reliability diagram](../{path.as_posix()}/test_confusion_reliability.png), "
                      f"[chỉ số](../{path.as_posix()}/summary.json), [tái đánh giá](../{path.as_posix()}/reeval.json), [checkpoint](../{path.as_posix()}/best_model.pt).")
    for name, (_, run) in runs.items():
        if run.get("recovery_note"):
            report.extend(["", f"{MODEL_NAMES[name]} được đánh giá lại từ checkpoint sau lỗi vẽ biểu đồ. "
                           "Thời gian huấn luyện lấy từ tổng thời gian các epoch trong `history.csv`. Ô VRAM đỉnh để trống vì lượt chạy chưa ghi giá trị này."])
    report.extend([
        "", "## Đối chứng rò rỉ ResNet-50 trên train+val", "",
        f"Hai nhánh lấy {patient['pool_samples']} lát cắt, {patient['pool_pids']} PID từ train+val và chia lại thành "
        f"{patient['train_samples']}/{patient['val_samples']}/{patient['test_samples']} lát cắt cho train/val/test nội bộ. "
        "Chênh lệch là kết quả mô tả của hai phép chia lại trên cùng pool phát triển, với các tập kiểm tra nội bộ có thành phần ảnh khác nhau.", "",
        *markdown_table(
            ["Nhánh", "Accuracy", "Macro-F1", "ECE", "PID giao train/test", "Ảnh test trùng PID train"],
            [[label, *[f"{controls[arm]['test_metrics'][k]:.4f}" for k in ("accuracy", "macro_f1", "ece")],
              str(controls[arm]["split_info"]["leaked_pids_train_test"]), f"{controls[arm]['split_info']['leaked_test_images_pct']:.2f}%"]
             for arm, label in (("patient", "Theo PID"), ("random", "Ngẫu nhiên theo lát cắt"))],
        ), "",
        f"Chênh lệch Macro-F1 của nhánh ngẫu nhiên so với nhánh chia theo PID là {100 * (controls['random']['test_metrics']['macro_f1'] - controls['patient']['test_metrics']['macro_f1']):+.2f} điểm phần trăm.",
        "", f"[Chỉ số hai nhánh](../{args.dev_control.as_posix()})", "",
        "## Grad-CAM++", "",
        "Bản đồ giải thích lớp đã lưu trong dự đoán test. Tỷ lệ điểm cực đại trong mask và tỷ lệ năng lượng trong mask "
        "được tính trên toàn bộ tập test đã khóa. Bản đồ rỗng được tính là trượt điểm cực đại và có năng lượng trong mask bằng 0. "
        "Tỷ lệ diện tích mask là mốc tham chiếu cho bản đồ phân bố đều.", "",
        "Lớp mục tiêu là block cuối của `layer4` ở ResNet-50, stage cuối ở ConvNeXt-Tiny và `norm1` ngay trước attention của block cuối ở Swin-Tiny. "
        "Lưới chung hiển thị viền mask chuẩn trên ảnh tham chiếu.", "",
        *markdown_table(
            ["Mô hình", "Số ảnh", "Điểm cực đại trong mask", "Năng lượng trong mask", "Diện tích mask", "Bản đồ rỗng"],
            [[MODEL_NAMES[name], str(m["n"]), f"{m['pointing_game_hit_rate']:.2%}", f"{m['cam_energy_in_gt_mask_mean']:.2%}",
              f"{m['gt_mask_area_fraction_mean (chance level of energy)']:.2%}", str(m["empty_cam_count"])]
             for name, m in xai.items()],
        ), "",
        f"Grad-CAM++ tại stage cuối của ConvNeXt-Tiny cho {xai['convnext_tiny']['empty_cam_count']}/{xai['convnext_tiny']['n']} bản đồ rỗng. "
        "Các ô này hiện ảnh xám gốc kèm nhãn ‘CAM rỗng’. Cột ‘Bản đồ rỗng’ cho biết số ảnh mà lớp mục tiêu không cung cấp tín hiệu định vị ở phép đo này.", "",
    ])
    xai_path = Path(os.path.relpath(args.xai_dir, "docs")).as_posix()
    for name, label in MODEL_NAMES.items():
        report.append(f"- {label} [lưới ca](./{xai_path}/gradcampp_{name}_cases.png), [danh sách ảnh](./{xai_path}/gradcampp_{name}_cases.csv).")
    report.extend(["", f"[Kết quả định lượng](./{xai_path}/gradcampp_quant_vs_gt_mask.json)", "",
                   f"![So sánh Grad-CAM++ trên cùng ảnh](./{xai_path}/gradcampp_compare_3models.png)", ""])
    report_path = Path("docs/m2_bao_cao_phan_lop.md")
    report_path.write_text("\n".join(report), encoding="utf-8")
    print(f"{table}\n{report_path}")


if __name__ == "__main__":
    main()
