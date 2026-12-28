# 发布候选验收

## 六种模态从采集到重建

[六模态体模](../examples/multimodal_phantoms.py) 使用公开接口生成测量和重建图像。`--verify` 检查测量与图像的轴、精度和设备，以及重建相对各自已知场景的 RMSE。固定体模用于检验安装后能否完整运行。对应模态的验证脚本进一步覆盖独立数值参照、实测数据和训练。

| 模态 | 设备与采集接口 | 数值或实测参照 |
| --- | --- | --- |
| CT | `CTSimulator`、`SpectralCT`、平行束、扇束及锥束几何 | ASTRA 投影和 FDK、解析体模、2DeteCT 原始读数及低剂量输入与高剂量监督训练、Zhou 和 DTU 的光子计数数据。 [算子验证](DEVELOPMENT_GUIDE.md) · [原始读数](CT_RAW_VALIDATION.md) |
| MRI | `CartesianMRI`、`NonCartesianMRI`、轨迹、灵敏度与欠采样配置 | 直接傅里叶参照、RRSG 径向脑部与 Bonn 螺旋实测采集、可微 CG-SENSE。 [MRI 验证](MRI_VALIDATION.md) |
| SPECT | `ParallelHoleSPECT`、`ParallelHoleGeometry`、准直器和衰减配置 | 独立系统矩阵、GATE 蒙特卡洛、NEMA 实测体模和准直器空间响应。 [SPECT 验证](SPECT_VALIDATION.md) |
| PET | `RingPET`、`RingGeometry`、`PETTimeOfFlight` | 独立路径积分、实测点源定位、时间长尾和同事件重建。 [PET 验证](PET_VALIDATION.md) |
| 超声 | `PulseEchoUltrasound`、`PlaneWaveUltrasound`、声速、发射和采样参数 | 独立时延计算、Field II 留出 RF 波形、PICMUS 体模的分辨率和对比度。 [超声验证](ULTRASOUND_VALIDATION.md) |
| OCT | `SpectralDomainOCT`、`SpectralGeometry`、`OCTCalibration`、`OCTFFTReconstructor` | 独立复场求和、TU Delft 相机原始谱及设备参考图、多深度反射镜留出数据。 [OCT 验证](OCT_VALIDATION.md) |

新增模态时，设备、物理、测量布局、精度和重建各自维护。安装测试检查独立导入、`simulate` 调用和线性算子的匹配伴随。公用执行配置负责张量设备和返回类型，绘图和指标可直接处理 Torch 或 NumPy 输入。CT 旧构造参数和旧调用方式可按迁移表更新。[架构](ARCHITECTURE.md) · [公共工具](TOOLS.md) · [CT 接口与迁移](API_REFERENCE.md)

## CT 物理模型与数据

可配置的链路为能谱与滤过、材料路径、多色透射及焦点平均、散射和探测器响应、光子与电子噪声、原始读数。原始读数可经暗场、平场、散射和束硬化校正后进入 FBP、FDK 或 OS-SART，也可直接进行材料分解或联合重建。训练可使用确定性期望读数和采集模型的梯度。[物理配置与示例](CT_PHYSICS.md) · [联合材料重建](CT_DETECTOR_SPREAD.md)

| 效应 | 主要验收证据 |
| --- | --- |
| 多色衰减、滤过与束硬化 | 显式能量求和、PMMA 留出厚度、独立 PTFE 透射、双材料平板、2DeteCT 未滤过采集、偏轴阳极能谱，以及蝶形滤片的留出位置。 [实测光谱](CT_MEASURED_VALIDATION.md) · [2DeteCT 束硬化](CT_RAW_VALIDATION.md#2detect-未加滤片采集的束硬化) · [阳极跟效应](CT_SOURCE_FIELD.md) · [蝶形滤片](CT_BOWTIE_VALIDATION.md) |
| 散射与有限焦点 | 一阶解析求积与独立蒙特卡洛、多碰撞输运，以及光子计数台架上留出的板厚和能窗。有限焦点按独立射线核对，并用锥束台架的留出位置检验 MTF。 [散射输运](CT_SCATTER_VALIDATION.md) · [散射与通量实测](CT_PCCT_JOINT_VALIDATION.md) · [焦点实测](CT_FOCAL_VALIDATION.md) |
| 探测器、读出与噪声 | 光子计数脉冲响应、死时间与堆积的留出通量，能量积分面板的空间分辨率和噪声功率谱，重复平场中的计数方差，以及独立采样的相关电子噪声与闭式加权反演。 [脉冲标定](CT_PULSE_CALIBRATION.md) · [面板验证](CT_DETECTOR_SPREAD.md) · [DTU 重复平场](CT_MEASURED_VALIDATION.md#空束噪声) · [读数协方差](CT_RAW_VALIDATION.md#读数协方差的数值验证) |
| 低剂量、材料定量与重建 | 2DeteCT 实测原始读数经过暗场和平场进入重建和 PyTorch 训练，Zhou 水体模与 HAP 插棒用于检验光子计数透射和直接材料重建，独立高通量实验检验材料透射和分解。 [原始读数](CT_RAW_VALIDATION.md) · [HAP 联合拟合](CT_RAW_VALIDATION.md#从原始计数直接重建材料图) · [高通量跨材料验证](CT_PCCT_JOINT_VALIDATION.md) |

实测结论对应各文档列明的设备、协议和切分。平场或空气区归一化得到的有效响应可能包含多种物理效应。散射能量和空间分布、绝对焦点、逐像素电子噪声等参数需要与实际设备匹配的独立标定量。

## 精度、速度和训练内存

- v0.3.0 的[磁盘重建与训练对照](../benchmark_results/streamed_training.md)覆盖 2DeteCT 实测观测分块、双卡预取、隐式求解的梯度与峰值显存，以及 CT 和 MRI 标定的留出误差。[大体积 FDK 和多 GPU 测试](../benchmark_results/inverse_platform.md)另列出内存上限与适用条件。

- CT 用独立 ASTRA FDK 和解析体模验证精度。大体积基准区分 CPU/CUDA 输出、主机传输、自动分块及额外显存。原生 CUDA 也与历史 Taichi 做了同几何、同输入的对照。 [FDK 精度与显存](DEVELOPMENT_GUIDE.md#fdk-数值基线) · [Taichi 基线](../benchmark_results/native_cuda.md)
- OS-SART 基准包含 160³ 和 256³ 锥束前向、反传和适用时的二阶导数，实测 2DeteCT 实验另用隔离视角评估端到端训练。 [显存与梯度](DEVELOPMENT_GUIDE.md#os-sart-训练内存) · [实测训练](CT_RAW_VALIDATION.md#实测低剂量-os-sart-训练)
- MRI、SPECT、PET、超声和 OCT 的基准分别记录主要算子耗时、CPU/CUDA 偏差、适用的梯度精度与训练结果。 [多模态基准](DEVELOPMENT_GUIDE.md#多模态体模) · [MRI 验证](MRI_VALIDATION.md)
- CT 缺测体模覆盖 72.40% 的目标射线。CPU 上，CGLS 使用布尔覆盖掩膜后，图像相对 L2 从 74.22% 降至 9.79%，缺测射线重投影相对 L2 从 41.89% 降至 6.10%。代码另对照小规模稠密求解及测量梯度，并用人为加入探测器缺口的 2DeteCT 实测数据评估留出视角。[体模](../examples/masked_ct_rebin.py) · [实测掩膜](CT_RAW_VALIDATION.md#实测低剂量投影的缺测掩膜)
- Bonn 7 T 螺旋 MRI 上，密度补偿的 NUFFT 伴随将留出复 k 空间相对 L2 从 61.62% 降至 30.55%。伴随重建使用同一固定轨迹和线圈标定。[Bonn 密度补偿](MRI_VALIDATION.md#bonn-螺旋的密度补偿)

### 固定几何的 CT 重排

同一份 float32 输入在 `1200×912` 扇束和 `600×912` 平行束之间双向重排。逐设备对照 v0.2.0 wheel，新旧输出的逐字节校验值与覆盖射线数匹配。两次交错对照各做 18 次同步测量，下表取两次进程中位数的中位数。CPU 为 Xeon Gold 6548Y+ 上固定的 4 核，GPU 为共享的 NVIDIA L40。两者均使用 PyTorch 2.9.1。[基准脚本](../benchmark_results/benchmark_ct_rebin.py)

| 设备 | 方向 | v0.2.0 单次 | 当前单次 | 几何准备 | 计划首次应用 | 计划稳态 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU | 扇束 → 平行束 | 29.49 ms | 30.23 ms | 26.21 ms | 4.25 ms | 2.83 ms |
| CPU | 平行束 → 扇束 | 118.67 ms | 123.53 ms | 116.39 ms | 9.08 ms | 5.74 ms |
| L40 | 扇束 → 平行束 | 29.25 ms | 29.30 ms | 28.97 ms | 2.68 ms | 0.25 ms |
| L40 | 平行束 → 扇束 | 122.53 ms | 118.73 ms | 113.42 ms | 4.60 ms | 0.21 ms |

表内几何准备采用默认 CPU 路径。计划也可使用 `device="cuda"` 准备几何。计划首次应用包括插值表在计算设备上的初始化。基准已预热设备与单次 API，时间不含进程启动和输入生成。

[安装与打包](PACKAGING.md) 给出从 wheel 安装后执行源码包测试和体模的命令。实测数据按各实验的来源和校验值单独获取。

随源码包提供的 JSON 记录数值参照。来源及提取方法见文件和各验证文档。仓库的 MIT 许可证覆盖 TacTomo 代码。第三方原始资料按各来源的条款获取和使用。
