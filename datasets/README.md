# 数据集目录

## MVTec AD（需自行下载）

将 MVTec AD 的 `screw` 类别解压到：

```text
datasets/MVTecAD/screw/
```

至少包含：

```text
screw/train/good/
screw/test/good/
screw/test/<缺陷类型>/
screw/ground_truth/<缺陷类型>/
```

不要把图片直接放在 `datasets/` 或 `datasets/MVTecAD/` 根目录。

该目录已被 `.gitignore` 忽略，请勿上传到公开仓库。

## YOLO 派生数据

运行：

```powershell
python .\src\prepare_yolo_dataset.py
```

会生成：

```text
datasets/yolo_screw/
```

这是由 MVTec mask 转换得到的 YOLO segmentation 数据，同样不应提交到 Git。
