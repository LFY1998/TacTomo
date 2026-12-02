import time
import os
import sys
import numpy as np
import matplotlib
import gc

# 强制使用非交互式后端
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import astra
import odl
import pandas as pd
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.data import shepp_logan_phantom
from skimage.transform import resize

# 引入你的库
from tactomo import ExecutionConfig
from tactomo.ct import (
    ParallelBeamGeometry,
    FanBeamGeometry,
    ConeBeamGeometry,
    CTSimulator,
    FBPConfig,
    FDKConfig,
)

# ==================== 配置与工具函数 ====================

RESULTS_DIR = "benchmark_results"
os.makedirs(RESULTS_DIR, exist_ok=True)


def generate_phantom(shape):
    """生成标准化 Phantom"""
    phantom_path = r"unit_test\test_phantom.npy"
    if os.path.exists(phantom_path):
        try:
            p_raw = np.load(phantom_path)
        except:
            p_raw = shepp_logan_phantom()
    else:
        p_raw = shepp_logan_phantom()

    if len(shape) == 2:
        p = resize(p_raw, shape, order=1, anti_aliasing=True)
    else:
        # 3D: 生成 (H, W, D) 堆叠
        p2d = resize(p_raw, (shape[0], shape[1]), order=1, anti_aliasing=True)
        p = np.stack([p2d] * shape[2], axis=2)
    return p.astype(np.float32)


def timer(func, *args, n_iter=5, name="", warmup=True):
    """
    计时装饰器
    返回: (avg_time_seconds, result)
    """
    # 预热
    if warmup:
        try:
            func(*args)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception as e:
            print(f"  [Warmup Failed]: {e}")
            print("  -> Skipping warmup...")

    t_start = time.time()
    for _ in range(n_iter):
        res = func(*args)

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    t_avg = (time.time() - t_start) / n_iter
    return t_avg, res


class BenchmarkRunner:
    def __init__(self):
        self.report_data = []

    def log(self, geometry, library, t_proj, t_recon, psnr, note=""):
        """
        记录数据 (内部保持秒，输出转毫秒)
        """
        self.report_data.append(
            {
                "Geometry": geometry,
                "Library": library,
                "Proj Time (s)": t_proj,
                "Recon Time (s)": t_recon,
                "Total Time (s)": t_proj + t_recon,
                "PSNR (dB)": psnr,
                "Note": note,
            }
        )

    def save_report(self):
        # 创建副本用于转换单位
        df = pd.DataFrame(self.report_data).copy()

        # 转换为毫秒 (ms)
        df["Proj Time (ms)"] = df["Proj Time (s)"] * 1000
        df["Recon Time (ms)"] = df["Recon Time (s)"] * 1000
        df["Total Time (ms)"] = df["Total Time (s)"] * 1000

        # 移除秒列
        df = df.drop(columns=["Proj Time (s)", "Recon Time (s)", "Total Time (s)"])

        # 调整列顺序
        cols = [
            "Geometry",
            "Library",
            "Proj Time (ms)",
            "Recon Time (ms)",
            "Total Time (ms)",
            "PSNR (dB)",
            "Note",
        ]
        df = df[cols]

        try:
            # floatfmt 控制小数位数
            md_table = df.to_markdown(index=False, floatfmt=".2f")
            with open(
                os.path.join(RESULTS_DIR, "benchmark_report.md"), "w", encoding="utf-8"
            ) as f:
                f.write("# CT Reconstruction Benchmark Report\n\n")
                f.write(f"Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
                f.write(md_table)
            print(
                f"\nReport saved to {os.path.join(RESULTS_DIR, 'benchmark_report.md')}"
            )
        except:
            print(df)

    def plot_results(self, geometry_name, current_geo_results):
        if not current_geo_results:
            return

        # 分离 GPU 结果和 CPU 参考结果
        gpu_data = []
        cpu_ref = None

        for res in current_geo_results:
            if res["Library"] == "ASTRA_CPU":
                cpu_ref = res
            else:
                gpu_data.append(res)

        if not gpu_data:
            return

        labels = [d["Library"] for d in gpu_data]
        # 转换为毫秒
        t_proj = [d["Proj Time (s)"] * 1000 for d in gpu_data]
        t_recon = [d["Recon Time (s)"] * 1000 for d in gpu_data]
        psnrs = [d["PSNR (dB)"] for d in gpu_data]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # --- Plot 1: Time (ms) ---
        x = np.arange(len(labels))
        width = 0.35

        ax1.bar(x, t_proj, width, label="Projection", color="#4e79a7")
        ax1.bar(
            x, t_recon, width, bottom=t_proj, label="Reconstruction", color="#f28e2b"
        )

        ax1.set_ylabel("Time (ms)")
        ax1.set_title(f"{geometry_name} - Execution Time (Lower is Better)")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)

        # [修改] 图例放在左上角
        ax1.legend(loc="upper left")

        # 标注 GPU 时间数值
        for i, (tp, tr) in enumerate(zip(t_proj, t_recon)):
            ax1.text(
                i,
                tp / 2,
                f"{tp:.1f}",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
            ax1.text(
                i,
                tp + tr / 2,
                f"{tr:.1f}",
                ha="center",
                va="center",
                color="white",
                fontsize=9,
            )
            ax1.text(
                i,
                tp + tr,
                f"{tp+tr:.1f} ms",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        # [修改] CPU 参考时间放在左上角，图例下方 (y=0.75 左右)
        if cpu_ref:
            cpu_proj_ms = cpu_ref["Proj Time (s)"] * 1000
            cpu_recon_ms = cpu_ref["Recon Time (s)"] * 1000
            cpu_total_ms = cpu_ref["Total Time (s)"] * 1000

            cpu_text = (
                f"Reference (ODL CPU):\n"
                f"Proj: {cpu_proj_ms:.1f} ms\n"
                f"Recon: {cpu_recon_ms:.1f} ms\n"
                f"Total: {cpu_total_ms:.1f} ms"
            )

            # 这里的坐标是 axes 坐标系 (0-1)
            ax1.text(
                0.02,
                0.78,
                cpu_text,
                transform=ax1.transAxes,
                fontsize=10,
                verticalalignment="top",
                horizontalalignment="left",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
            )

        # --- Plot 2: PSNR ---
        ax2.bar(x, psnrs, width=0.5, color="#59a14f")
        ax2.set_ylabel("PSNR (dB)")
        ax2.set_title(f"{geometry_name} - Reconstruction Quality")
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        if len(psnrs) > 0:
            ax2.set_ylim(bottom=max(0, min(psnrs) - 10))

        for i, v in enumerate(psnrs):
            ax2.text(i, v, f"{v:.2f} dB", ha="center", va="bottom", fontweight="bold")

        plt.tight_layout()
        save_path = os.path.join(
            RESULTS_DIR, f"benchmark_{geometry_name.lower().replace(' ', '_')}.png"
        )
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"Plot saved to: {save_path}")


runner = BenchmarkRunner()


# ==================== ODL + ASTRA CPU Helper ====================
def run_odl_cpu_reference(
    geometry_type,
    phantom,
    det_spacing,
    n_detectors,
    angle_range_tuple,
    vol_lim,
    sdd=None,
    odd=None,
):
    """
    使用 ODL + impl='astra_cpu' 运行 CPU 基准测试。
    解决了 ASTRA 原生 CPU FBP 不支持 Fan Beam 的问题。
    """
    print(f"  -> Running ODL+ASTRA CPU Reference ({geometry_type})...")
    try:
        img_size = phantom.shape[0]

        # 1. 定义空间
        space = odl.uniform_discr(
            [-vol_lim, -vol_lim],
            [vol_lim, vol_lim],
            [img_size, img_size],
            dtype="float32",
        )

        # 2. 定义几何
        # angle_range_tuple: (start, end, n_angles)
        start, end, n_angles = angle_range_tuple
        angle_partition = odl.uniform_partition(start, end, n_angles)
        det_partition = odl.uniform_partition(
            -n_detectors / 2 * det_spacing, n_detectors / 2 * det_spacing, n_detectors
        )

        if geometry_type == "parallel":
            geom = odl.tomo.Parallel2dGeometry(angle_partition, det_partition)
        else:  # fan
            # 优先尝试 FanFlat
            try:
                geom = odl.tomo.FanFlatGeometry(
                    angle_partition, det_partition, src_radius=sdd, det_radius=odd
                )
            except AttributeError:
                geom = odl.tomo.FanBeamGeometry(
                    angle_partition, det_partition, src_radius=sdd, det_radius=odd
                )

        # 3. 定义算子 (使用 astra_cpu)
        op = odl.tomo.RayTransform(space, geom, impl="astra_cpu")
        fbp = odl.tomo.fbp_op(op)  # ODL 会自动选择适合 CPU 的 FBP 实现

        # 4. 运行
        p_odl = space.element(phantom)

        t_proj, sino = timer(lambda: op(p_odl), n_iter=1, warmup=False)
        t_recon, recon = timer(lambda: fbp(sino), n_iter=1, warmup=False)

        psnr = compute_psnr(phantom, recon.asarray(), data_range=1)

        return t_proj, t_recon, psnr

    except Exception as e:
        print(f"  [ODL CPU Failed]: {e}")
        import traceback

        traceback.print_exc()
        return 0, 0, 0


# ==================== 1. Parallel Beam Benchmark ====================
def run_parallel_benchmark():
    print("\n" + "=" * 60)
    print("Running Parallel Beam Benchmark...")
    print("=" * 60)

    img_size = 512
    n_angles = 768
    n_detectors = 912
    det_spacing = 42 * np.sqrt(2.0) / 912
    pixel_size = 42 / 512

    phantom = generate_phantom((img_size, img_size))
    current_results = []

    # --- 1. Tactomo ---
    print("Benchmarking Tactomo...")
    try:
        geo = ParallelBeamGeometry(
            image_size=img_size,
            n_angles=n_angles,
            n_detectors=n_detectors,
            detector_spacing=det_spacing,
            pixel_size=pixel_size,
            detector_offset=0,
        )
        sim = CTSimulator(
            geo,
            layout="HW",
            reconstruction=FBPConfig(),
            execution=ExecutionConfig(copy_input=True),
        )
        p_torch = torch.from_numpy(phantom).cuda()

        t_proj, sino_out = timer(
            lambda x: sim.project(x.clone()), p_torch, warmup=True
        )
        t_recon, recon_out = timer(
            lambda x: sim.reconstruct(x.clone()), sino_out, warmup=True
        )

        psnr = compute_psnr(phantom, recon_out.cpu().numpy(), data_range=1)

        res = {
            "Geometry": "Parallel",
            "Library": "Tactomo",
            "Proj Time (s)": t_proj,
            "Recon Time (s)": t_recon,
            "Total Time (s)": t_proj + t_recon,
            "PSNR (dB)": psnr,
            "Note": "",
        }
        runner.report_data.append(res)
        current_results.append(res)
    except Exception as e:
        print(f"Tactomo Failed: {e}")

    # --- 2. ASTRA CUDA ---
    print("Benchmarking ASTRA CUDA...")
    try:
        lim = img_size * pixel_size / 2
        vol_geom = astra.create_vol_geom(img_size, img_size, -lim, lim, -lim, lim)
        angles = np.linspace(0, np.pi, n_angles, False)
        proj_geom = astra.create_proj_geom("parallel", det_spacing, n_detectors, angles)

        def astra_run(algo_name, data, p_geom, v_geom):
            pid = astra.create_projector("cuda", p_geom, v_geom)
            if algo_name == "FP_CUDA":
                vol_id = astra.data2d.create("-vol", v_geom, data)
                sino_id = astra.data2d.create("-sino", p_geom)
            else:
                sino_id = astra.data2d.create("-sino", p_geom, data)
                vol_id = astra.data2d.create("-vol", v_geom)

            cfg = astra.astra_dict(algo_name)
            cfg["ProjectorId"] = pid
            cfg["ProjectionDataId"] = sino_id
            # [Fix] Removed GPU_RAM

            if algo_name == "FP_CUDA":
                cfg["VolumeDataId"] = vol_id
            else:
                cfg["ReconstructionDataId"] = vol_id

            alg_id = astra.algorithm.create(cfg)
            astra.algorithm.run(alg_id)
            res = astra.data2d.get(sino_id if algo_name == "FP_CUDA" else vol_id)

            astra.algorithm.delete(alg_id)
            astra.data2d.delete([sino_id, vol_id])
            astra.projector.delete(pid)
            return res

        phantom_astra = np.ascontiguousarray(phantom)

        t_proj, sino_astra = timer(
            lambda p: astra_run("FP_CUDA", p.copy(), proj_geom, vol_geom),
            phantom_astra,
            warmup=True,
        )
        t_recon, recon_astra = timer(
            lambda s: astra_run("FBP_CUDA", s.copy(), proj_geom, vol_geom),
            sino_astra,
            warmup=True,
        )

        psnr = compute_psnr(phantom, recon_astra, data_range=1)

        res = {
            "Geometry": "Parallel",
            "Library": "ASTRA_CUDA",
            "Proj Time (s)": t_proj,
            "Recon Time (s)": t_recon,
            "Total Time (s)": t_proj + t_recon,
            "PSNR (dB)": psnr,
            "Note": "",
        }
        runner.report_data.append(res)
        current_results.append(res)
    except Exception as e:
        print(f"ASTRA CUDA Failed: {e}")

    # --- 3. ODL (ASTRA Backend) ---
    print("Benchmarking ODL+ASTRA_CUDA...")
    try:
        space = odl.uniform_discr(
            [-img_size / 2 * pixel_size, -img_size / 2 * pixel_size],
            [img_size / 2 * pixel_size, img_size / 2 * pixel_size],
            [img_size, img_size],
            dtype="float32",
        )
        angle_partition = odl.uniform_partition(0, np.pi, n_angles)
        detector_partition = odl.uniform_partition(
            -n_detectors / 2 * det_spacing, n_detectors / 2 * det_spacing, n_detectors
        )
        geom_odl = odl.tomo.Parallel2dGeometry(angle_partition, detector_partition)

        op = odl.tomo.RayTransform(space, geom_odl, impl="astra_cuda")
        fbp = odl.tomo.fbp_op(op)

        p_odl = space.element(phantom)
        t_proj, sino_odl = timer(lambda x: op(x.copy()), p_odl, warmup=True)
        t_recon, recon_odl = timer(lambda x: fbp(x.copy()), sino_odl, warmup=True)

        psnr = compute_psnr(phantom, recon_odl.asarray(), data_range=1)

        res = {
            "Geometry": "Parallel",
            "Library": "ODL+ASTRA",
            "Proj Time (s)": t_proj,
            "Recon Time (s)": t_recon,
            "Total Time (s)": t_proj + t_recon,
            "PSNR (dB)": psnr,
            "Note": "",
        }
        runner.report_data.append(res)
        current_results.append(res)
    except Exception as e:
        print(f"ODL Failed: {e}")

    # --- 4. ASTRA CPU (via ODL) ---
    lim = img_size * pixel_size / 2
    t_p_cpu, t_r_cpu, psnr_cpu = run_odl_cpu_reference(
        "parallel", phantom, det_spacing, n_detectors, (0, np.pi, n_angles), lim
    )

    # 保持 Library 名称为 ASTRA_CPU 以便绘图函数将其作为参考处理
    res_cpu = {
        "Geometry": "Parallel",
        "Library": "ASTRA_CPU",
        "Proj Time (s)": t_p_cpu,
        "Recon Time (s)": t_r_cpu,
        "Total Time (s)": t_p_cpu + t_r_cpu,
        "PSNR (dB)": psnr_cpu,
        "Note": "Reference",
    }
    runner.report_data.append(res_cpu)
    current_results.append(res_cpu)

    # Plot
    runner.plot_results("Parallel Beam", current_results)


# ==================== 2. Fan Beam Benchmark ====================
def run_fan_benchmark():
    print("\n" + "=" * 60)
    print("Running Fan Beam Benchmark...")
    print("=" * 60)

    img_size = 512
    n_angles = 805
    n_detectors = 1525
    det_spacing = 0.13
    pixel_size = 0.08203125
    sdd = 200
    odd = 200
    angle_range = (0, 2 * np.pi)

    phantom = generate_phantom((img_size, img_size))
    current_results = []

    # --- 1. Tactomo ---
    print("Benchmarking Tactomo...")
    try:
        geo = FanBeamGeometry(
            image_size=img_size,
            n_angles=n_angles,
            n_detectors=n_detectors,
            detector_spacing=det_spacing,
            pixel_size=pixel_size,
            source_distance=sdd,
            detector_distance=odd,
            angle_range=angle_range,
        )
        sim = CTSimulator(
            geo,
            layout="HW",
            reconstruction=FBPConfig(),
            execution=ExecutionConfig(copy_input=True),
        )
        p_torch = torch.from_numpy(phantom).cuda()

        t_proj, sino_out = timer(
            lambda x: sim.project(x.clone()), p_torch, warmup=True
        )
        t_recon, recon_out = timer(
            lambda x: sim.reconstruct(x.clone()), sino_out, warmup=True
        )

        psnr = compute_psnr(phantom, recon_out.cpu().numpy(), data_range=1)

        res = {
            "Geometry": "FanBeam",
            "Library": "Tactomo",
            "Proj Time (s)": t_proj,
            "Recon Time (s)": t_recon,
            "Total Time (s)": t_proj + t_recon,
            "PSNR (dB)": psnr,
            "Note": "",
        }
        runner.report_data.append(res)
        current_results.append(res)
    except Exception as e:
        print(f"Tactomo Failed: {e}")

    # --- 2. ASTRA CUDA ---
    print("Benchmarking ASTRA CUDA...")
    try:
        lim = img_size * pixel_size / 2
        vol_geom = astra.create_vol_geom(img_size, img_size, -lim, lim, -lim, lim)
        angles = np.linspace(angle_range[0], angle_range[1], n_angles, False)
        proj_geom = astra.create_proj_geom(
            "fanflat", det_spacing, n_detectors, angles, sdd, odd
        )

        def astra_run(algo_name, data, pg, vg):
            pid = astra.create_projector("cuda", pg, vg)
            if algo_name == "FP_CUDA":
                vid = astra.data2d.create("-vol", vg, data)
                sid = astra.data2d.create("-sino", pg)
            else:
                sid = astra.data2d.create("-sino", pg, data)
                vid = astra.data2d.create("-vol", vg)

            cfg = astra.astra_dict(algo_name)
            cfg["ProjectorId"] = pid
            cfg["ProjectionDataId"] = sid
            # [Fix] Removed GPU_RAM

            if algo_name == "FP_CUDA":
                cfg["VolumeDataId"] = vid
            else:
                cfg["ReconstructionDataId"] = vid

            alg = astra.algorithm.create(cfg)
            astra.algorithm.run(alg)
            res = astra.data2d.get(sid if algo_name == "FP_CUDA" else vid)

            astra.projector.delete(pid)
            astra.data2d.delete([sid, vid])
            astra.algorithm.delete(alg)
            return res

        t_proj, sino_astra = timer(
            lambda p: astra_run("FP_CUDA", p.copy(), proj_geom, vol_geom),
            phantom,
            warmup=True,
        )
        t_recon, recon_astra = timer(
            lambda s: astra_run("FBP_CUDA", s.copy(), proj_geom, vol_geom),
            sino_astra,
            warmup=True,
        )

        psnr = compute_psnr(phantom, recon_astra, data_range=1)

        res = {
            "Geometry": "FanBeam",
            "Library": "ASTRA_CUDA",
            "Proj Time (s)": t_proj,
            "Recon Time (s)": t_recon,
            "Total Time (s)": t_proj + t_recon,
            "PSNR (dB)": psnr,
            "Note": "",
        }
        runner.report_data.append(res)
        current_results.append(res)
    except Exception as e:
        print(f"ASTRA CUDA Failed: {e}")

    # --- 3. ODL ---
    print("Benchmarking ODL+ASTRA_CUDA...")
    try:
        space = odl.uniform_discr(
            [-lim, -lim],
            [lim, lim],
            [img_size, img_size],
            dtype="float32",
        )
        angle_partition = odl.uniform_partition(
            angle_range[0], angle_range[1], n_angles
        )
        det_partition = odl.uniform_partition(
            -n_detectors / 2 * det_spacing, n_detectors / 2 * det_spacing, n_detectors
        )

        try:
            geom_odl = odl.tomo.FanFlatGeometry(
                angle_partition, det_partition, src_radius=sdd, det_radius=odd
            )
        except AttributeError:
            geom_odl = odl.tomo.FanBeamGeometry(
                angle_partition, det_partition, src_radius=sdd, det_radius=odd
            )

        op = odl.tomo.RayTransform(space, geom_odl, impl="astra_cuda")
        fbp = odl.tomo.fbp_op(op)

        p_odl = space.element(phantom)
        t_proj, sino_odl = timer(lambda x: op(x.copy()), p_odl, warmup=True)
        t_recon, recon_odl = timer(lambda x: fbp(x.copy()), sino_odl, warmup=True)

        psnr = compute_psnr(phantom, recon_odl.asarray(), data_range=1)

        res = {
            "Geometry": "FanBeam",
            "Library": "ODL+ASTRA",
            "Proj Time (s)": t_proj,
            "Recon Time (s)": t_recon,
            "Total Time (s)": t_proj + t_recon,
            "PSNR (dB)": psnr,
            "Note": "",
        }
        runner.report_data.append(res)
        current_results.append(res)
    except Exception as e:
        print(f"ODL Failed: {e}")

    # --- 4. ASTRA CPU (via ODL) ---
    lim = img_size * pixel_size / 2
    t_p_cpu, t_r_cpu, psnr_cpu = run_odl_cpu_reference(
        "fan",
        phantom,
        det_spacing,
        n_detectors,
        (angle_range[0], angle_range[1], n_angles),
        lim,
        sdd,
        odd,
    )

    res_cpu = {
        "Geometry": "FanBeam",
        "Library": "ASTRA_CPU",
        "Proj Time (s)": t_p_cpu,
        "Recon Time (s)": t_r_cpu,
        "Total Time (s)": t_p_cpu + t_r_cpu,
        "PSNR (dB)": psnr_cpu,
        "Note": "Reference",
    }
    runner.report_data.append(res_cpu)
    current_results.append(res_cpu)

    runner.plot_results("Fan Beam", current_results)


# ==================== 3. Cone Beam Benchmark ====================
def run_cone_benchmark():
    print("\n" + "=" * 60)
    print("Running Cone Beam Benchmark (Tactomo vs Astra CUDA)...")
    print("=" * 60)

    # Params
    vol_shape = (512, 512, 512)
    n_angles = 965
    det_shape = (1152, 1152)
    det_spacing = 0.11
    pixel_size = 42 / 512
    sdd = 600.0
    odd = 400.0
    angle_range = (0, 2 * np.pi)

    print("Generating 3D Phantom...")
    try:
        phantom = generate_phantom(vol_shape)
    except MemoryError:
        print("Not enough memory for 3D Phantom.")
        return

    current_results = []

    # --- 1. Tactomo ---
    print("Benchmarking Tactomo...")
    try:
        geo = ConeBeamGeometry(
            volume_size=vol_shape,
            n_angles=n_angles,
            detector_size=det_shape,
            detector_spacing=(det_spacing, det_spacing),
            source_distance=sdd,
            detector_distance=odd,
            voxel_size=(pixel_size, pixel_size, pixel_size),
            angle_range=angle_range,
            unit="mm",
        )
        sim = CTSimulator(geo, layout="XYZ", reconstruction=FDKConfig())
        p_torch = torch.from_numpy(phantom).cuda()

        torch.cuda.empty_cache()
        gc.collect()

        t_proj, sino_out = timer(
            lambda x: sim.project(x.clone()), p_torch, n_iter=1, warmup=False
        )
        t_recon, recon_out = timer(
            lambda x: sim.reconstruct(x.clone()), sino_out, n_iter=1, warmup=False
        )

        mid_idx = vol_shape[0] // 2
        psnr = compute_psnr(
            phantom[:,:,mid_idx], recon_out[:,:,mid_idx].cpu().numpy(), data_range=1
        )

        res = {
            "Geometry": "ConeBeam",
            "Library": "Tactomo",
            "Proj Time (s)": t_proj,
            "Recon Time (s)": t_recon,
            "Total Time (s)": t_proj + t_recon,
            "PSNR (dB)": psnr,
            "Note": "",
        }
        runner.report_data.append(res)
        current_results.append(res)
    except Exception as e:
        print(f"Tactomo ConeBeam Failed: {e}")

    del p_torch, sino_out, recon_out
    torch.cuda.empty_cache()
    gc.collect()

    # --- 2. ASTRA CUDA ---
    print("Benchmarking ASTRA CUDA 3D...")
    try:
        lim = vol_shape[0] * pixel_size / 2
        vol_geom = astra.create_vol_geom(
            vol_shape[0], vol_shape[1], vol_shape[2], -lim, lim, -lim, lim, -lim, lim
        )
        angles = np.linspace(angle_range[0], angle_range[1], n_angles, False)
        proj_geom = astra.create_proj_geom(
            "cone",
            det_spacing,
            det_spacing,
            det_shape[0],
            det_shape[1],
            angles,
            sdd,
            odd,
        )

        def astra_run_3d(algo, d, pg, vg):
            # [Fix] Removed GPU_RAM
            if "FP" in algo:
                vid = astra.data3d.create("-vol", vg, d)
                sid = astra.data3d.create("-sino", pg)
                cfg = astra.astra_dict(algo)
                cfg["ProjectionDataId"] = sid
                cfg["VolumeDataId"] = vid
                alg = astra.algorithm.create(cfg)
                astra.algorithm.run(alg)
                res = astra.data3d.get(sid)
            else:
                sid = astra.data3d.create("-sino", pg, d)
                vid = astra.data3d.create("-vol", vg)
                cfg = astra.astra_dict(algo)
                cfg["ProjectionDataId"] = sid
                cfg["ReconstructionDataId"] = vid
                alg = astra.algorithm.create(cfg)
                astra.algorithm.run(alg)
                res = astra.data3d.get(vid)

            astra.algorithm.delete(alg)
            astra.data3d.delete([vid, sid])
            return res

        phantom_astra = np.ascontiguousarray(phantom.transpose(2, 0, 1))

        t_proj, sino_astra = timer(
            lambda p: astra_run_3d("FP3D_CUDA", p, proj_geom, vol_geom),
            phantom_astra,
            n_iter=1,
            warmup=False,
        )
        t_recon, recon_astra = timer(
            lambda s: astra_run_3d("FDK_CUDA", s, proj_geom, vol_geom),
            sino_astra,
            n_iter=1,
            warmup=False,
        )

        mid_z = vol_shape[2] // 2
        p_slice = phantom[:, :, mid_z]
        r_slice = recon_astra[mid_z, :, :]

        psnr = compute_psnr(p_slice, r_slice, data_range=1)

        res = {
            "Geometry": "ConeBeam",
            "Library": "ASTRA_CUDA",
            "Proj Time (s)": t_proj,
            "Recon Time (s)": t_recon,
            "Total Time (s)": t_proj + t_recon,
            "PSNR (dB)": psnr,
            "Note": "",
        }
        runner.report_data.append(res)
        current_results.append(res)
    except Exception as e:
        print(f"ASTRA Cone Beam failed: {e}")

    runner.plot_results("Cone Beam", current_results)


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available.")

    run_parallel_benchmark()
    run_fan_benchmark()
    run_cone_benchmark()

    runner.save_report()
