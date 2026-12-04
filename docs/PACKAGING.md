# 安装与打包

需要 Python 3.10+、NumPy 和 PyTorch。MRI 使用 PyTorch FFT。CT CUDA 用户先按设备环境选择 PyTorch 构建，再用 `pip install -e '.[cuda12]'` 或 `pip install -e '.[cuda13]'` 安装对应的 CuPy。

CT CUDA 首次调用时通过 NVRTC 编译，无需 NVCC。CuPy 需要可定位的 CUDA 运行库、NVRTC 和头文件。如果环境已有 CUDA Toolkit，可将 `CUDA_PATH` 指向匹配的 Toolkit；也可通过 CuPy 的 `ctk` extra 安装对应 CUDA 组件，例如 `pip install 'cupy-cuda12x[ctk]'`。CUDA 编译缓存由 CuPy 管理，可通过 `CUPY_CACHE_DIR` 调整。

CT CPU 路径在 Linux 或 macOS 上使用本地 C++17 编译器。默认命令是 `c++`，可通过 `CXX` 指定。默认缓存路径为 `~/.cache/tactomo/cpu`，支持 `XDG_CACHE_HOME` 和 `TACTOMO_CACHE_DIR`。

使用 `pip install -e '.[viz]'` 安装 Matplotlib，供公共绘图工具使用。

## 安装发布版

从 [GitHub Releases](https://github.com/LFY1998/TacTomo/releases) 下载 wheel 和 `SHA256SUMS`。验证所下载文件的 SHA-256 后，用 `python -m pip install ./tactomo-0.2.0-py3-none-any.whl` 安装 v0.2.0。需要 CT CUDA 时，将本地 wheel 路径加上对应 extra，例如 `python -m pip install './tactomo-0.2.0-py3-none-any.whl[cuda12]'`。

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
```

CUDA 环境安装 wheel 时加上匹配的 `cuda12` 或 `cuda13` extra，再执行 `python examples/multimodal_phantoms.py --device cuda --verify`。检查会校验六种模态的输出轴、精度、设备和体模重建误差。可加 `--figure /tmp/tactomo-gallery.png` 生成参考图与重建图。独立的物理参照和实测数据入口见[发布候选验收](RELEASE_VALIDATION.md)。
