"""
验证锥束投影-重建链路（含探测器偏移）。

几何参数：
    SOD = 779.22034 mm
    SDD = 1158.7292 mm  (detector_distance = SDD - SOD)
    detector_spacing = (0.154, 0.154) mm
    detector_offset  = (-4.70471546, 16.1262367) mm
    volume_size      = (576, 576, 690)
    voxel_size       = (0.24, 0.24, 0.24) mm
    n_angles         = 472, angle_range = (0°, 239.279569°)
    ray_mode         = "joseph"（前向）/ FDK 重建

运行：
    python test_conebeam_recon.py

输出：
    - 直接弹窗显示：首角度投影 + 重建中心切片（XY/XZ/YZ）
"""

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import pydicom
import matplotlib.pyplot as plt

from Simulator import (
    ConeBeamGeometry,
    ConeBeamProjector,
    FDKReconstructor,
)

# ============ 可调整参数 ============
DCM_PATH = Path(r"E:\Liaofeiyang\c-arm cbct cases\INNVOLUTION_CBCT\Patient1\patient1.dcm")

# 数据源选择：
#   - "dicom": 从 DCM_PATH 读取并重采样
#   - "odl_shepp_logan": 生成 ODL 标准 3D Shepp-Logan 体模（推荐，无外部文件依赖）
PHANTOM_SOURCE: str = "odl_shepp_logan"

VOXEL_SIZE_MM = (0.24, 0.24, 0.24)
VOLUME_SIZE = (576, 576, 576)  # (nx, ny, nz)

DET_PIXEL_SIZE_MM = (0.154, 0.154)
DET_SIZE = (1344, 1344)
DET_OFFSET_MM = (-4.70471546, 6.1262367)

SOD = 779.22034
SDD = 1158.7292

# TOTAL_ANGLE_DEG = 239.279569
TOTAL_ANGLE_DEG = 360
N_ANGLES = 472

RAY_MODE = "joseph"  # 前向投影使用
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# ====================================


def load_dicom_volume(path: Path, target_size: tuple[int, int, int]) -> torch.Tensor:
    """读取 DICOM 并重采样到目标体素数，返回 torch.FloatTensor，范围 [0,1]。"""
    ds = pydicom.dcmread(str(path))
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 2:
        arr = arr[None, ...]  # (1, H, W)
    elif arr.ndim == 3:
        pass  # (Z, H, W)
    elif arr.ndim == 4 and arr.shape[-1] in (3, 4):
        arr = arr.mean(axis=-1)  # 彩色 -> 灰度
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


def create_odl_shepp_logan_3d(
    volume_size: tuple[int, int, int], modified: bool = True
) -> torch.Tensor:
    """
    生成标准 3D Shepp-Logan 体模（ODL 实现）。

    Args:
        volume_size: (nx, ny, nz)
        modified: 是否使用 Modified Shepp-Logan

    Returns:
        torch.Tensor: shape (nx, ny, nz)，float32，值域约在 [0,1]
    """
    try:
        import odl  # type: ignore
    except Exception as e:
        raise ImportError(
            "未检测到 odl，无法生成标准 3D Shepp-Logan 体模；"
            "请安装 odl 或将 PHANTOM_SOURCE 改为 'dicom'。"
        ) from e

    space = odl.uniform_discr(
        min_pt=[-1.0, -1.0, -1.0],
        max_pt=[1.0, 1.0, 1.0],
        shape=list(volume_size),
        dtype="float32",
    )
    phantom = odl.phantom.shepp_logan(space, modified=modified)
    phantom_np = np.asarray(phantom, dtype=np.float32)

    vmin, vmax = float(phantom_np.min()), float(phantom_np.max())
    phantom_np = (phantom_np - vmin) / (vmax - vmin + 1e-6)
    return torch.from_numpy(phantom_np)


def main():
    if PHANTOM_SOURCE == "dicom":
        if not DCM_PATH.exists():
            raise FileNotFoundError(f"DICOM 文件不存在: {DCM_PATH}")
        print(f"[Info] 读取 DICOM: {DCM_PATH}")
        volume = load_dicom_volume(DCM_PATH, VOLUME_SIZE)
    elif PHANTOM_SOURCE == "odl_shepp_logan":
        print("[Info] 生成 ODL 标准 3D Shepp-Logan 体模 ...")
        volume = create_odl_shepp_logan_3d(VOLUME_SIZE, modified=True)
    else:
        raise ValueError(
            f"未知 PHANTOM_SOURCE={PHANTOM_SOURCE}，可选 'dicom' 或 'odl_shepp_logan'。"
        )

    volume = volume.to(DEVICE)
    print(f"[Info] 体数据 shape: {tuple(volume.shape)}, dtype={volume.dtype}, device={volume.device}")

    # 绘制体模中心切片（便于确认输入正确）
    cx, cy, cz = [s // 2 for s in volume.shape]
    fig0, axes0 = plt.subplots(1, 3, figsize=(15, 5))
    phantom_slices = {
        "Phantom XY (z=mid)": volume[:, :, cz].detach().cpu().numpy(),
        "Phantom XZ (y=mid)": volume[:, cy, :].detach().cpu().numpy(),
        "Phantom YZ (x=mid)": volume[cx, :, :].detach().cpu().numpy(),
    }
    for ax, (title, data) in zip(axes0, phantom_slices.items()):
        im = ax.imshow(data, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
        fig0.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()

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

    print("[Info] 开始前向投影（注意显存与时间占用）...")
    projection = projector.forward(volume)  # (A, U, V)
    if isinstance(projection, torch.Tensor):
        projection_cpu = projection.detach().cpu()
    else:
        projection_cpu = torch.from_numpy(projection)

    print(f"[Result] 投影 shape: {tuple(projection_cpu.shape)}, "
          f"mean={float(projection_cpu.mean()):.4f}, "
          f"min={float(projection_cpu.min()):.4f}, "
          f"max={float(projection_cpu.max()):.4f}")

    # 绘制首角度投影
    plt.figure(figsize=(6, 6))
    plt.imshow(projection_cpu[0].numpy(), cmap="gray")
    plt.title("Projection (angle 0)")
    plt.colorbar()
    plt.tight_layout()
    plt.show()

    # 重建
    reconstructor = FDKReconstructor(projector)
    print("[Info] 开始 FDK 重建...")
    recon = reconstructor.reconstruct(projection_cpu.to(DEVICE))
    if isinstance(recon, torch.Tensor):
        recon_cpu = recon.detach().cpu()
    else:
        recon_cpu = torch.from_numpy(recon)

    print(f"[Result] 重建 shape: {tuple(recon_cpu.shape)}, "
          f"mean={float(recon_cpu.mean()):.4f}, "
          f"min={float(recon_cpu.min()):.4f}, "
          f"max={float(recon_cpu.max()):.4f}")

    # 绘制三张中心切片
    cx, cy, cz = [s // 2 for s in recon_cpu.shape]
    slices = {
        "XY (z=mid)": recon_cpu[:, :, cz].numpy(),
        "XZ (y=mid)": recon_cpu[:, cy, :].numpy(),
        "YZ (x=mid)": recon_cpu[cx, :, :].numpy(),
    }
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (title, data) in zip(axes, slices.items()):
        im = ax.imshow(data, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
