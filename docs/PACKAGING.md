# 安装与打包

需要 Python 3.10+、NumPy 和 PyTorch。MRI 使用 PyTorch FFT。CT CUDA 用户先按设备环境选择 PyTorch 构建，再用 `pip install -e '.[cuda12]'` 或 `pip install -e '.[cuda13]'` 安装对应的 CuPy。

CT CUDA 首次调用时通过 NVRTC 编译，无需 NVCC。CuPy 需要可定位的 CUDA 运行库、NVRTC 和头文件。如果环境已有 CUDA Toolkit，可将 `CUDA_PATH` 指向匹配的 Toolkit；也可通过 CuPy 的 `ctk` extra 安装对应 CUDA 组件，例如 `pip install 'cupy-cuda12x[ctk]'`。CUDA 编译缓存由 CuPy 管理，可通过 `CUPY_CACHE_DIR` 调整。

CT CPU 路径在 Linux 或 macOS 上使用本地 C++17 编译器。默认命令是 `c++`，可通过 `CXX` 指定。默认缓存路径为 `~/.cache/tactomo/cpu`，支持 `XDG_CACHE_HOME` 和 `TACTOMO_CACHE_DIR`。

使用 `pip install -e '.[viz]'` 安装 Matplotlib，供公共绘图工具使用。

## 构建

```bash
python -m pip install build
python -m build
```

版本由 `setuptools-scm` 从 Git 元数据生成。wheel 和 sdist 包含原生 `.cu` 和 `.h` 源码，使用时按目标设备编译。构建后可在独立环境中安装 wheel，再分别运行 CPU 与 CUDA 投影示例。
