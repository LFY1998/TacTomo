# 安装、即时编译与迁移

## 安装 v0.3.0

使用 64 位 Python 3.10+，先选择与硬件和驱动匹配的 PyTorch 2.4+。从 [GitHub Release](https://github.com/LFY1998/TacTomo/releases/tag/v0.3.0) 下载 wheel、源码包和 `SHA256SUMS`，在下载目录中校验并安装。

```bash
sha256sum --check SHA256SUMS
python -m pip install ./tactomo-0.3.0-py3-none-any.whl
```

也可在 Git 仓库根目录或解压后的 `tactomo-0.3.0.tar.gz` 源码目录执行 `python -m pip install .` 或 `uv pip install .`。需要可视化时选择 `.[viz]`。从 v0.2.0 升级时，CUDA CT 默认通过 NVRTC 和驱动加载内核，CuPy 成为可选依赖。

| 使用环境 | 目标机需要什么 |
| --- | --- |
| NVIDIA GPU 默认路径 | 驱动、CUDA 版 PyTorch、匹配的 NVRTC 和内置库。优先寻找 Python 环境已有的运行库 |
| 原生 CPU CT | Linux 或 macOS 上的 C++17 编译器，或同平台构建的 CPU 库 |
| 其他 CPU 算子 | 使用 PyTorch 与 NumPy，不需要 CUDA |

### 在新机器上运行

复制同一个 TacTomo wheel，安装目标机器对应的 PyTorch 环境。无需复制旧机器的编译缓存。默认在首次使用某个模块时，通过 [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) 将 CUDA C++ 编译为当前 GPU 的设备代码。用 [CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__MODULE.html) 加载，无需主机编译器、CUDA 头文件、`nvcc` 或 CuPy。几何数值、输入形状和批次变化通常只改变启动参数。首次调用的编译开销独立于 [CUDA Graph 执行计划](ACCELERATION.md)。

```bash
python -m tactomo.acceleration
python -m tactomo.acceleration --warmup ct/planar_regular
python -m tactomo.acceleration --warmup ct/planar_regular ct/fbp
python -m tactomo.acceleration --warmup ct/cone ct/fdk_filter_1024
python -m tactomo.acceleration --device cuda:0 --jobs 4 --warmup
```

第一条列出模块和可用的特化版本。接下来三条依次适合常规二维投影和伴随、还需要 FBP 的任务、U 宽度为 640 的锥束 FDK。最后一条预热所有模块。显式预热默认最多并发四个任务，`--jobs 1` 可串行运行。常规调用按需编译，不启动后台预热。图捕获前请在捕获区域外先运行一次算子，`prepare()` 会自动完成必要的预热。

| 预热名称 | 编译内容 |
| --- | --- |
| `ct/planar` | 以下四组二维 CT 内核全部预热 |
| `ct/planar_regular` | 理想平行束、扇束的正投影和匹配伴随 |
| `ct/planar_calibrated`、`ct/planar_focal` | 逐视角标定或偏移焦点的正投影和匹配伴随 |
| `ct/fbp` | 二维解析反投影和转置 |
| `ct/fdk_filter` | 全部四档融合滤波。已有确定的探测器宽度时可只预热对应长度 |
| `ct/fdk_filter_256`、`_512`、`_1024`、`_2048` | U 宽度分别为 129–256、257–512、513–1024、1025–2048。后缀为打包偶数和奇数采样后的复 FFT 长度 |
| `ct/cone`、`ct/sart_masks`、`mri/nufft`、`oct/fft_regridding`、`ultrasound/plane_wave` | 其余各模块仍按源文件编译 |

离线包仍有七个完整模块。使用 `TACTOMO_CUDA_IMAGE_DIR` 时，同一源文件的特化名称会映射到同一个离线模块。更新了源码的旧离线包需要重新生成。参见[首次调用和稳态对照](../benchmark_results/startup_and_sparse.md)。

预热只处理编译和加载。可选的[内核调优](ACCELERATION.md#显式调优)需要实际输入，其选择单独保存在缓存根目录的 `tuning` 子目录。迁移到另一台机器后可以直接运行，也可以用目标负载重新调优。

- `jit sm_89` 表示刚在本机为计算能力 8.9 的 GPU 编译。`cache` 表示命中磁盘缓存。`memory` 表示缓存位置不可写，编译结果保留在当前进程。`offline` 表示显式指定了离线包。`cupy` 会附上选择兼容路径的原因。
- 默认目录为 `~/.cache/tactomo/cuda`，也可设置 `XDG_CACHE_HOME` 或 `TACTOMO_CACHE_DIR`。键包含目标架构、源码及内联头文件、编译选项、模板表达式和 NVRTC 主次版本。文件写入完成后原子替换，校验失败时重新编译。用独立的可信目录，避免从不可信位置加载可执行代码。环境变量应在启动进程前设置，进程内会复用已加载模块。
- 如果新 GPU 超出当前 NVRTC 的支持范围，尝试生成编译器支持的 PTX，由驱动加载时翻译。旧驱动可能无法识别新 PTX，详见 [NVIDIA 兼容性说明](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)。驱动仍须支持所用 PyTorch 版本和 GPU。
- 若找不到 NVRTC，先检查 `torch.version.cuda` 和 Python 环境。CUDA 12 可补装匹配版本的 `nvidia-cuda-nvrtc-cu12`，CUDA 13 对应 `nvidia-cuda-nvrtc`。已有 Toolkit 时也能通过 `CUDA_PATH` 或 `CUDA_HOME` 查找。
- `TACTOMO_CUDA_BACKEND=auto` 优先直接调用驱动。运行库缺失时尝试已有的 CuPy。可设为 `driver` 强制直接路径，设为 `cupy` 强制走兼容分发。CuPy 依赖仍通过 `.[cuda12]` 或 `.[cuda13]` 提供，可能额外需要运行库和头文件。可选融合算子在没有原生后端时可使用 PyTorch 实现。原生 CT 需要可用的后端。内核源码错误和执行错误会直接报告。

### CPU 与离线部署

CPU CT 默认使用 `CXX` 指定的编译器或 `c++`，缓存位于相同根目录的 `cpu` 子目录。`TACTOMO_CPU_OPENMP=auto` 会尝试 OpenMP，不支持时回退串行。设为 `on` 可强制要求 OpenMP，`off` 可强制串行。线程数受 PyTorch 线程预算和 OpenMP 限制，工作量小时会减少线程。伴随散射只在独立批次之间并行。

若计算节点无法提供相应编译器，可选用以下方式。在可信构建机使用同一份源码，按需生成其中一套或两套产物。

```bash
python -m tactomo.ct.kernels._cpu_backend --output build/ct_cpu
python tools/build_cuda_images.py --arch 80 89 90 --output build/cuda_images
```

将产物目录连同清单复制到计算节点。CPU 设置 `TACTOMO_CPU_LIBRARY_DIR`，GPU 设置 `TACTOMO_CUDA_IMAGE_DIR`，值为各自目录的绝对路径。CPU 库需要兼容的操作系统、机器架构、系统 ABI 和 OpenMP 运行库。GPU 离线构建只需 Python 和 NVRTC，无需显卡。运行时优先匹配同系列的兼容 cubin，再尝试 PTX。显式指定的离线包缺失、损坏或与源码不符时需要重新构建。默认 wheel 仅携带源文件，不包含这些产物。

## 构建

```bash
python -m pip install build
python -m build
```

版本由 `setuptools-scm` 从 Git 元数据生成。wheel 和 sdist 包含原生 `.cu` 和 `.h` 源码，使用时按目标设备编译。源码包还包含测试、可运行示例、基准脚本及随包提供的参考数值。

## 验证安装包

先在独立环境安装相应版本的 PyTorch，保留本次构建的 wheel 和 sdist 各一个。运行下面的命令会从解包后的 sdist 读取测试和示例，并导入已安装的 wheel。

```bash
for wheel in dist/*.whl; do
    python -m pip install "${wheel}[test,viz]"
done
python -m pip check
work_dir=$(mktemp -d)
tar -xzf dist/tactomo-*.tar.gz -C "$work_dir"
cd "$work_dir"/tactomo-*/
python -m pytest -q
python examples/multimodal_phantoms.py --device cpu --verify
python examples/coded_camera.py --device cpu
python examples/prepared_training.py --device cpu
python benchmark_results/validate_prepared_systems.py --device cpu
python benchmark_results/validate_multimodal_training.py --device cpu
```

在具有 CUDA 版 PyTorch 和 NVRTC 的环境中，直接安装基础 wheel，将以上脚本的 `--device cpu` 改为 `--device cuda`。给 `prepared_training.py` 和 `validate_prepared_systems.py` 加上 `--backend cuda_graph` 可强制检查图重放。检查会校验六种模态的输出轴、精度、设备、体模重建误差、带缺测的组合算子和训练梯度，同时验证库外系统接入。体模脚本可加 `--figure /tmp/tactomo-gallery.png` 生成参考图与重建图。独立的物理参照和实测数据入口见[发布候选验收](RELEASE_VALIDATION.md)。
