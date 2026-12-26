"""Tiện ích cố định hạt giống ngẫu nhiên (reproducibility), quản lý thư mục run & trọng số lớp."""
from __future__ import annotations

import os
import random
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Cố định toàn bộ nguồn ngẫu nhiên theo đúng quy tắc tái lập khóa luận."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_git_commit() -> str:
    """Lấy mã băm commit Git hiện tại để ghi nhận vào hồ sơ thực nghiệm."""
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def create_run_dir(base_dir: Path, run_name: str) -> Path:
    """Tạo thư mục lưu kết quả riêng cho mỗi lượt chạy, đảm bảo không bao giờ ghi đè run cũ."""
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = base_dir / f"{run_name}_{ts}"
    suffix = 1
    while run_dir.exists():
        run_dir = base_dir / f"{run_name}_{ts}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def accum_window_len(step_idx: int, n_batches: int, accum_steps: int) -> int:
    """So microbatch thuc te trong cua so tich luy chua step_idx (1-based).

    Cua so cuoi epoch co the ngan hon accum_steps; loss phai chia theo so thuc
    de gradient la trung binh dung cua cua so do.
    """
    full = (n_batches // accum_steps) * accum_steps
    return accum_steps if step_idx <= full else n_batches - full


def compute_class_weights(labels: list[int], num_classes: int, device: torch.device) -> torch.Tensor:
    """Tính trọng số lớp nghịch đảo tần suất chuẩn hóa trên tập train."""
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    weights = len(labels) / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32, device=device)
