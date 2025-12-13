"""
使用给定几何参数与 DICOM phantom 进行锥束偏移验证的示例脚本。

默认配置（可在顶部修改）：
    - 体素尺寸：0.24 mm
    - 体数据尺寸：576 x 576 x 690
    - 探测器像素尺寸：0.154 mm
    - 探测器像素数：NU x NV（可自行调整，默认见下方）
    - 探测器偏移：(-4.70471546, 16.1262367) mm
    - SOD = 779.22034 mm, SDD = 1158.7292 mm
    - 扫描角度：0 -> 239.279569 度，472 个角度
    - ray_mode = "joseph"

运行：
    python test_conebeam_patient.py
"""

import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import pydicom

from Simulator import ConeBeamGeometry, ConeBeamProjector

# ============ 用户可调整的基本参数 ============
DCM_PATH = Path(r"E:\Liaofeiyang\c-arm cbct cases\INNVOLUTION_CBCT\Patient1\patient1.dcm")

VOXEL_SIZE_MM = (0.24, 0.24, 0.24)
VOLUME_SIZE = (576, 576, 690)  # (nx, ny, nz)

DET_PIXEL_SIZE_MM = (0.154, 0.154)
DET_SIZE = (1344, 1344)  # (nu, nv)；如需更大覆盖可调高 nv（例如 1600）
DET_OFFSET_MM = (-4.70471546, 16.1262367)

SOD = 779.22034
SDD = 1158.7292

TOTAL_ANGLE_DEG = 239.279569
N_ANGLES = 472

RAY_MODE = "joseph"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ============================================


def load_dicom_volume(path: Path, target_size: tuple[int, int, int]) -> torch.Tensor:
    """读取 DICOM 并重采样到目标体素数，返回 torch.FloatTensor，范围 [0,1]。"""
    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]  # (1, H, W)
    elif arr.ndim == 3:
        pass  # (Z, H, W)
    elif arr.ndim == 4 and arr.shape[-1] in (3, 4):
        # 彩色体数据，先对通道取均值转灰度
        arr = arr.mean(axis=-1)
    else:
        raise ValueError(f"不支持的 DICOM 维度: {arr.shape}")

    # 转为 (H, W, Z)
    vol = torch.from_numpy(arr).permute(1, 2, 0).unsqueeze(0).unsqueeze(0)  # [1,1,H,W,Z]

    # 重采样到目标尺寸
    vol = F.interpolate(
        vol,
        size=target_size,  # (nx, ny, nz)
        mode="trilinear",
        align_corners=False,
    ).squeeze(0).squeeze(0)  # -> [nx, ny, nz]

    # 归一化到 [0,1]
    vmin, vmax = vol.min(), vol.max()
    vol = (vol - vmin) / (vmax - vmin + 1e-6)
    return vol


def main():
    if not DCM_PATH.exists():
        raise FileNotFoundError(f"DICOM 文件不存在: {DCM_PATH}")

    print(f"[Info] 读取 DICOM: {DCM_PATH}")
    volume = load_dicom_volume(DCM_PATH, VOLUME_SIZE).to(DEVICE)
    print(f"[Info] 体数据 shape: {tuple(volume.shape)}, dtype={volume.dtype}, device={volume.device}")

    detector_distance = SDD - SOD
    geom = ConeBeamGeometry(
        volume_size=VOLUME_SIZE,
        n_angles=N_ANGLES,
        detector_size=DET_SIZE,
        detector_spacing=DET_PIXEL_SIZE_MM,
        detector_offset=DET_OFFSET_MM,
        source_distance=SOD,
        detector_distance=detector_distance,
        angle_range=(0.0, math.radians(TOTAL_ANGLE_DEG)),
        voxel_size=VOXEL_SIZE_MM,
        unit="mm",
        auto_validate_sampling=False,
    )

    projector = ConeBeamProjector(
        geometry=geom,
        backend="torch",
        ray_mode=RAY_MODE,
        device=DEVICE,
        grad_enabled=False,
    )

    print("[Info] 开始前向投影（可能耗时/占用较多显存）...")
    projection = projector.forward(volume)  # shape (A, U, V)
    if isinstance(projection, torch.Tensor):
        projection = projection.detach().cpu()

    print(f"[Result] 投影 shape: {projection.shape}, "
          f"mean={float(projection.mean()):.4f}, "
          f"min={float(projection.min()):.4f}, "
          f"max={float(projection.max()):.4f}")

    # 仅保存首角度以便快速查看
    out_dir = Path("test_outputs")
    out_dir.mkdir(exist_ok=True)
    np.save(out_dir / "conebeam_proj_angle0.npy", projection[0].numpy())
    print(f"[Saved] 首角度投影已保存到 {out_dir / 'conebeam_proj_angle0.npy'}")


if __name__ == "__main__":
    main()
