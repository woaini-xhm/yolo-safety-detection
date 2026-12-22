# 数据集说明

本项目使用 Roboflow Universe 上公开的 **Safety Helmet Dataset**（版本 1，CC BY 4.0 协议），原始类别为 `head / helmet / person`。项目中统一映射为：

| 本项目类别 | 原始类别 | 标注含义 |
|---|---|---|
| 0 `person` | `person` | 人员全身或半身 |
| 1 `helmet` | `helmet` | 已佩戴的安全帽 |
| 2 `no-helmet` | `head` | 未佩戴安全帽的头部 |

原始数据共 1088 张图像，按原始划分保留为：

- 训练集：761 张
- 验证集：218 张
- 测试集：109 张

数据来源：<https://universe.roboflow.com/dataperson/safety-helmet-dataset-uvh1t/dataset/1>

## 获取与准备

数据本体不提交到 Git 仓库。读取仓库后，可从上述 Roboflow 页面导出 YOLOv8 格式，也可以将其他带 YOLO 标注的同类数据集按下节结构放置。

项目中的 `tools/prepare_dataset.py` 可以从本命名的 `head / helmet / person` 数据自动完成类别重映射：

```bash
# 将原始数据放到 dataset_source/Safety_Helmet_Dataset
python tools/prepare_dataset.py --source dataset_source/Safety_Helmet_Dataset --output dataset
```

生成的目录结构：

```text
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

每个标签文件与图片同名，每行为：

```text
<class_id> <x_center> <y_center> <width> <height>
```

后四个数值均为相对图片宽高的归一化坐标，取值范围为 0~1。
