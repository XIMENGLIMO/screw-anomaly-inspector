# PatchCore + YOLO 螺丝缺陷检测

基于 **MVTec AD `screw`** 的工业视觉演示项目：

1. **PatchCore**（无监督）判断样本是否异常（`OK` / `NG`）
2. **YOLO11-seg**（有监督分割）在 `NG` 样本上定位并识别已知缺陷类型
3. **Gradio** 本地网页同时展示热力图、分割叠加、掩膜、视频与逐帧 CSV

> 定位：算法验证 / 课程作品 / Demo 工程。  
> 不是开箱即用的产线部署系统；换场景需要重新校准阈值并补充真实标注。

## 系统架构

```text
输入图片 / 视频帧
        │
        ▼
 ┌──────────────────┐
 │   PatchCore      │  无监督异常检测
 │  score / heatmap │
 └────────┬─────────┘
          │
   score < 阈值 ──► OK（不跑 YOLO）
          │
   score ≥ 阈值 ──► NG
          │
          ▼
 ┌──────────────────┐
 │  YOLO11-seg      │  已知缺陷分割（可选）
 │  mask + 类型     │
 └────────┬─────────┘
          │
   命中已知类 ──► 头部变形 / 划痕 / 螺纹缺陷 ...
   未命中   ──► 未知缺陷
```

### 可识别的已知缺陷

| 英文类名 | 中文展示 |
|----------|----------|
| `manipulated_front` | 头部变形 |
| `scratch_head` | 头部划痕 |
| `scratch_neck` | 颈部划痕 |
| `thread_side` | 侧面螺纹缺陷 |
| `thread_top` | 顶部螺纹缺陷 |

## 环境

建议配置：

- Conda 环境名：`patchcore`
- Python 3.10
- PyTorch 2.6 + CUDA 12.4
- NVIDIA GPU（示例环境为 RTX 3060 Laptop 6GB）

安装：

```powershell
.\scripts\setup.ps1
conda activate patchcore
```

验证 CUDA：

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 数据准备

请自行下载 [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) 的 `screw` 类别，放到：

```text
datasets/
└── MVTecAD/
    └── screw/
        ├── train/good/
        ├── test/
        │   ├── good/
        │   ├── manipulated_front/
        │   ├── scratch_head/
        │   ├── scratch_neck/
        │   ├── thread_side/
        │   └── thread_top/
        └── ground_truth/
            ├── manipulated_front/
            ├── scratch_head/
            ├── scratch_neck/
            ├── thread_side/
            └── thread_top/
```

检查：

```powershell
python .\src\check_dataset.py
```

> 本仓库**不包含** MVTec 原始图片。请遵守 MVTec AD 官方许可后再使用。

## 训练

### 1) PatchCore 建库与评估

```powershell
python .\src\train.py
```

默认输出：

```text
outputs/patchcore_screw/Patchcore/MVTecAD/screw/v0/weights/lightning/model.ckpt
```

显存不足时：

```powershell
python .\src\train.py --train-batch-size 4 --eval-batch-size 4
```

### 2) 生成 YOLO 分割数据集

将 MVTec 二值 mask 转换为 YOLO segmentation 标签（不修改原始数据）：

```powershell
python .\src\prepare_yolo_dataset.py
```

重新生成：

```powershell
python .\src\prepare_yolo_dataset.py --overwrite
```

输出目录：`datasets/yolo_screw/`

### 3) 训练 YOLO 分割

```powershell
python .\src\train_yolo.py
```

默认权重：

```text
outputs/yolo_screw/train/weights/best.pt
```

显存不足时：

```powershell
python .\src\train_yolo.py --batch 4 --imgsz 512
```

## 启动网页 Demo

```powershell
conda activate patchcore
python .\src\app.py
```

默认优先使用 `http://127.0.0.1:7860`。  
若端口被占用，会自动向后寻找空闲端口（例如 `7861`），并在终端打印实际地址。

常用参数：

```powershell
python .\src\app.py --port 7860
python .\src\app.py --host 127.0.0.1 --port 7860 --port-attempts 20
```

网页能力：

- 图片：热力图、YOLO 分割叠加、PatchCore 掩膜、OK/NG、缺陷类型
- 视频：叠加渲染视频、采样帧表格、CSV 下载
- 高级设置可关闭 YOLO，回退为纯 PatchCore

## 本地实测参考（演示集）

在独立划分的 YOLO 测试集（每类 2 张，共 10 张）上，当前权重参考结果：

| 指标 | 数值 |
|------|------|
| Mask mAP50 | ~0.687 |
| Box mAP50 | ~0.758 |
| 默认置信度 0.25 主类别正确率 | 7 / 10（漏检 3，误判 0） |
| 置信度 0.10 | 8 / 10（漏检 1，误判 1） |

说明：

- 缺陷训练样本约 119 张，证据量有限
- YOLO 数据由 MVTec `test` 派生划分，适合验证流程，不适合直接声称产线精度
- PatchCore 正常样本分数可能贴近阈值，部署前请用本地正常样本重新校准

## 仓库结构

```text
GYJC/
├── README.md
├── LICENSE
├── requirements.txt
├── scripts/setup.ps1
├── datasets/
│   └── README.md          # 数据放置说明（不含大图）
└── src/
    ├── check_dataset.py
    ├── train.py           # PatchCore
    ├── prepare_yolo_dataset.py
    ├── train_yolo.py      # YOLO segmentation
    ├── yolo_utils.py
    ├── demo_utils.py
    └── app.py             # Gradio 网页
```

## 简历写法建议（可直接改写）

**中文示例：**

> 设计并实现螺丝表面缺陷检测演示系统：使用 PatchCore 完成无监督异常检测，再以 YOLO11-seg 对 NG 样本进行已知缺陷分割与类型识别；提供 Gradio 图片/视频推理界面，支持热力图、分割叠加与逐帧结果导出。项目基于 MVTec AD screw，完成数据转换、训练、推理与本地实测。

**English example:**

> Built a screw surface inspection demo that combines unsupervised anomaly detection (PatchCore) with supervised defect segmentation (YOLO11-seg). Delivered a Gradio web UI for image/video inference with heatmaps, overlays, and per-frame exports on MVTec AD screw.

## 许可

- 本仓库代码：见 [LICENSE](LICENSE)（MIT）
- MVTec AD 数据：遵循官方许可，**请勿**把原始数据集直接推送到公开仓库

## 已知限制与后续方向

1. YOLO 小样本，泛化能力有限  
2. 默认端口冲突已自动规避，但首次启动仍建议看终端实际地址  
3. 缺少自动化回归测试套件  
4. 后续可补充：真实产线数据、阈值自动校准、CI、更完整评估报告
