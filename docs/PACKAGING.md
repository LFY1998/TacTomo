# 打包与发布（PyPI）

本项目已适配为可发布到 PyPI 的 Python 库：

- PyPI 项目名：`tactomo`
- import 名：`tactomo`（小写）
- 源码布局：src 布局（核心代码在 `src/tactomo/`）
- Python 版本：`python_requires >= 3.10`
- 许可证：MIT（见 `LICENSE`）
- 依赖策略：不在依赖中固定 `torch`（由用户按平台/CUDA 自行安装）

## 1. 版本号维护

本项目使用 `setuptools_scm` 从 Git tag 自动生成版本号：

- `pyproject.toml` 不再手动写死 `version`，而是 `dynamic = ["version"]`
- 运行时 `tactomo.__version__` 读取已安装包的元数据版本（与构建产物一致）

发布建议：在要发布的 commit 上打 tag（例如 `v0.1.0`），再构建并上传；从 Git 安装时版本会带上 `post`/commit 信息以便追踪。

## 2. 本地构建（sdist + wheel）

在仓库根目录执行（PowerShell + conda 示例）：

```powershell
conda run -n <你的环境名> python -m pip install -U build twine
conda run -n <你的环境名> python -m build
conda run -n <你的环境名> python -m twine check dist/*
```

构建产物会生成在 `dist/`。

## 3. 发布到 PyPI / TestPyPI

建议先发到 TestPyPI 做一次全流程验证：

```powershell
conda run -n <你的环境名> python -m twine upload -r testpypi dist/*
```

确认无误后再发布到 PyPI：

```powershell
conda run -n <你的环境名> python -m twine upload dist/*
```

## 4. 发布内容与裁剪

已通过 `MANIFEST.in` 做了 sdist 裁剪（避免把开发脚本打包进去）：

- 不包含：`unit_test/`、`legacy/`
- wheel 默认只包含 `src/tactomo/` 下的包代码

如需把更多资料（例如 `docs/`）纳入 sdist，可在 `MANIFEST.in` 里按需 `include`/`recursive-include`。

## 5. 关于 PyTorch 依赖（重要）

TacTomo 的核心 API 需要 PyTorch（尤其是投影/重建与 autograd），但由于 PyTorch 安装与 CUDA/平台强相关，本项目不会在 `dependencies` 中固定 `torch`。

建议在文档/README 中明确提示用户先安装匹配版本的 PyTorch，再 `pip install tactomo`。

