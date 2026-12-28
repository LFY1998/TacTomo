# 离散 CT 的可微位姿投影

已有参考体模并希望自动求解少量位姿参数时，可使用 [`fit_ct_poses` 和鲁棒损失](CT_POSE_FIT.md)。

`tactomo.ct.project_with_poses` 可同时对离散图像及逐视角世界坐标求导，适合从已知体模校准平行束、扇束、圆轨道或螺旋锥束。对于固定标定的高吞吐投影，优先使用 [CTSimulator](API_REFERENCE.md)。输入是神经场时可用[二维连续场投影](CT_CONTINUOUS.md)。

## 从标定表出发

```python
import torch
from tactomo.ct import ConeBeamGeometry, project_with_poses

device = "cuda" if torch.cuda.is_available() else "cpu"
geometry = ConeBeamGeometry(
    (16, 20, 12), 32, (36, 22), (1.0, 0.9), 150, 75,
    voxel_size=(0.9, 0.7, 0.6),
)
image = torch.randn(geometry.volume_size, device=device, requires_grad=True)
base = torch.tensor(geometry.view_vectors, device=device, dtype=torch.float64)
source, panel, u, v = base.split(3, dim=1)
shift = torch.nn.Parameter(base.new_tensor(0.1))  # 探测器 U 像素数
poses = torch.cat((source, panel + shift * u, u, v), dim=1)
rays = torch.randint(geometry.n_views * 36 * 22, (1024,), device=device)

predicted = project_with_poses(
    image, geometry, poses, layout="XYZ", ray_indices=rays,
    ray_chunk_size=256, checkpoint=True,
)
# 实测时将 target 换成 measured.flatten()[rays]，measured 为 AUV 布局的线积分。
target = torch.zeros_like(predicted)
loss = (predicted - target).square().mean()
d_image, d_shift = torch.autograd.grad(loss, (image, shift))
```

`geometry` 固定图像中心、像素或体素间距、网格及采集尺寸。`view_vectors` 直接给出每帧位姿，兼容 `geometry.view_vectors` 和 [from_vectors](API_REFERENCE.md#同一锥束几何接入逐视角标定) 的约定。对参数化几何和逐视角标定都可使用。位姿表在同一个批次和所有通道之间共享。下表的各向量都以世界坐标表示。

| 束形 | 每帧位姿的顺序 | 图像布局 | 完整测量布局 |
|---|---|---|---|
| 平行束 | 射线方向、探测器中心、U 步长，共 6 列 | HW、BHW、BCHW | AU、BAU、BCAU |
| 扇束 | 源位置、探测器中心、U 步长，共 6 列 | HW、BHW、BCHW | AU、BAU、BCAU |
| 锥束 | 源位置、探测器中心、U 步长、V 步长，共 12 列 | XYZ、BXYZ、BCXYZ | AUV、BAUV、BCAUV |

- 默认 `layout="BCHW"`。二维 X 沿图像列增加，Y 沿图像行增加。三维末尾三轴依次为 X、Y、Z。
- 省略 `ray_indices` 时返回完整测量。传入一维整数数组时，将 AU 或 AUV 替换为一维选中射线，保留前导批次轴。索引分别为 `a * U + u` 和 `(a * U + u) * V + v`。顺序和重复索引均保留。
- 图像及位姿均为 float32 或 float64 的实数 Torch 张量。输出跟随图像设备和精度。位姿在图像设备上用 float64 居中并计算几何，建议世界坐标从源头保留双精度。每次调用检查完整位姿表的有限性、步长和非退化条件，GPU 上需要一次标量同步。显式射线索引还需范围检查。
- 在优化循环内用可微的 Torch 运算重建位姿表。建议将偏移、角度或正的像素间距作为独立参数。联合估计物体和设备时，两者的平移与旋转可能相互抵消，需要固定参考位姿、体模或其他先验。

## 数值与内存

投影使用 PyTorch 实现的 Joseph 积分。先在物理空间裁剪射线，扇束和锥束还受源点到探测器的有限线段约束。用体素索引变化最快的方向划分逐层交段，在各段中点对其他轴做线性或双线性插值，再乘实际穿透长度。未命中的射线为零。姿态梯度是分段导数，在可见性改变、主轴切换、命中网格边界等位置可能不连续。几何精度及浮点归约顺序不同，临近主轴切换时也可能选中不同插值方向。测试在避开不连续点的位置做 float64 一阶及二阶有限差分检查。

`ray_chunk_size` 控制每次计算的射线数，默认按批量、通道及最长网格边估算，目标每块约 131,072 个采样位置。`checkpoint=True` 使用非重入重算，反传时按块重新生成几何和插值索引。射线分块仍需完整的输入图像、返回值和所请求的图像梯度。大型体积上优先直接选择校准用的射线。

L40、PyTorch 2.9.1 上，128³ 体积抽取 2,048 条锥束射线，同时求图像和位姿梯度。下表为预热后相对调用前的额外 PyTorch 活跃分配峰值，未含调用者的张量和分配器预留量。减小块和开启重算会增加调度及重复计算。

| 每块射线 | 重算 | 额外峰值 MiB |
|---:|---|---:|
| 2048 | 关 | 41.44 |
| 512 | 关 | 37.51 |
| 512 | 开 | 22.85 |
| 256 | 开 | 19.44 |

## 复测与标定边界

```bash
python -m pytest -q -s tests/test_discrete_poses.py
python examples/refine_discrete_ct.py --device cpu --verify
python examples/refine_discrete_ct.py --device cuda --checkpoint --verify
```

[数值检查](../tests/test_discrete_poses.py)用理想轨迹及逐帧扰动的平行束、扇束、圆锥和螺旋扫描，对照原生投影和匹配伴随。CPU 和 L40 上，测试体模的投影及图像梯度最大相对 L₂ 差均小于 4.5×10⁻⁶。

[三维标定示例](../examples/refine_discrete_ct.py)通过原生标定锥束内核生成 24 帧无噪声数据。固定已知体模，用 18 帧中的 1,536 条射线拟合 U 偏移 `0.38 + 0.16 sin(θ)` mm 和 V 偏移 `−0.29` mm，余下 6 帧验证。CPU 及 L40 上系数绝对误差均小于 5×10⁻⁷ mm，留出投影相对 L₂ 从约 0.121 降至 6.90×10⁻⁷ 以内。该实验采用匹配的几何误差模型，实际设备还要考虑散射、噪声、体模定位误差和未建模运动。
