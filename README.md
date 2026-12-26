# 🪖 YOLOv8 + CBAM 安全帽佩戴检测系统

> 面向施工现场安全帽监管的完整课程项目：YOLOv8s 检测、CBAM 注意力改进、头部空间关联违规判定、Gradio 交互界面、实验分析与可复现脚本。

[![Python](https://img.shields.io/badge/Python-3.13-blue)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C)]()
[![Ultralytics](https://img.shields.io/badge/Ultralytics-8.4-00AEEF)]()
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## 项目效果

![UI](docs/images/ui.png)

*Gradio 界面支持图片/摄像头、视频、违规日志和系统说明四个入口。*

![demo](assets/demo.gif)

*演示视频：[assets/demo.mp4](assets/demo.mp4)（由三张测试图像生成的 6 秒示例）。*

## 核心特性

- **三目标检测**：识别 `person`、`helmet`、`no-helmet` 三类目标。
- **CBAM 改进**：在 YOLOv8s 的 P3、P4、P5 三个特征层插入通道与空间注意力，参数量仅增加约 4.4 万。
- **可解释判定**：根据每个人框的头部候选区与安全帽/未戴帽头部框做一对一空间关联，输出 `safe`、`violation`、`unknown`。
- **完整应用**：支持图片上传、摄像头拍摄、视频逐帧处理，输出浏览器可播放的 H.264 标注视频，提供中文报告、状态统计和 CSV 违规日志。
- **可复现实验**：配置、随机种子、训练参数、数据统计、测试评估和复杂指标脚本齐全。

## 实测结果

测试集：109 张图像，320 个实例（person 142，helmet 162，no-helmet 16）。输入 640×640；RTX 5060 Laptop GPU 8 GB，batch=1，50 次平均。

| 模型 | 参数量/M | GFLOPs | P/% | R/% | mAP@0.5/% | mAP@0.5:0.95/% | 端到端 FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8s 基线 | 11.14 | 28.65 | 90.5 | 83.7 | 88.6 | 44.7 | 66.7 |
| **YOLOv8s + CBAM** | 11.18 | 28.65 | 85.7 | 89.2 | **89.4** | **45.2** | 56.3 |

CBAM 模型使 `no-helmet` 类 AP@0.5 从 89.7% 提升到 94.1%，同时带来一定的精度/FPS 代价。补充实验中 YOLOv8n（3.14 M 参数）测试集 mAP@0.5 为 89.2%、mAP@0.5:0.95 为 46.9%、端到端 67.3 FPS，若目标是轻量部署，n 模型也值得优先验证。详细分析见实验报告。

## 快速开始

### 1. 环境安装

```bash
git clone https://github.com/woaini-xhm/yolo-safety-detection.git
cd yolo-safety-detection
conda create -n safety python=3.10 -y
conda activate safety
pip install -r requirements.txt
```

本项目在 Python 3.13、PyTorch 2.11.0+cu128、Ultralytics 8.4.253、Gradio 6.34 上验证。

> 视频输出由 `utils/pipeline.py` 中的 `H264VideoWriter` 完成：它通过 `imageio-ffmpeg`
> 自带的 FFmpeg libx264 编码 H.264（yuv420p + faststart）MP4，可直接在 Chromium/Edge
> 和 Gradio 视频组件中播放。`requirements.txt` 已包含 `imageio-ffmpeg`，无需单独安装系统 FFmpeg。

> Windows + PyTorch CUDA wheel 若导入 `torch` 时提示缺少 `caffe2_nvrtc.dll`，可额外安装
> `pip install nvidia-cuda-nvrtc-cu12==12.8.93`，并把其 `bin` 目录加入 `PATH`。本项目开发机上
> 通过这一方式补齐了 NVRTC 运行库。

### 2. 准备数据集

从 [Safety Helmet Dataset](https://universe.roboflow.com/dataperson/safety-helmet-dataset-uvh1t/dataset/1) 导出 YOLO 格式后，将 `head / helmet / person` 原始类别放到 `dataset_source/Safety_Helmet_Dataset`，执行：

```bash
python tools/prepare_dataset.py --source dataset_source/Safety_Helmet_Dataset --output dataset
```

`dataset/` 不提交到 Git；转换后的结构为 `dataset/images/{train,val,test}` 与 `dataset/labels/{train,val,test}`。更多说明见 [datasets/README.md](datasets/README.md)。

### 3. 训练

基线：

```bash
python scripts/train.py --weights yolov8s.pt --name baseline_yolov8s --epochs 30 --batch 16 --workers 0
```

CBAM 改进模型（以基线最优权重为初始化）：

```bash
python scripts/train.py \
  --cfg configs/yolov8s-cbam.yaml \
  --init-weights runs/detect/baseline_yolov8s/weights/best.pt \
  --name helmet_yolov8s_cbam --epochs 30 --batch 16 --workers 0
```

> Windows 下如使用较新的 PyTorch，多进程 DataLoader 在保存检查点时可能触发
> `I/O operation on closed file`，本项目使用 `workers=0` 规避；Linux 下可适当增大 workers。

### 4. 评估与基准测试

```bash
python scripts/evaluate.py \
  --weights runs/detect/helmet_yolov8s_cbam/weights/best.pt \
  --split test --name helmet_yolov8s_cbam_test --device 0

python scripts/benchmark.py \
  --weights runs/detect/helmet_yolov8s_cbam/weights/best.pt \
  --name helmet_yolov8s_cbam --device 0
```

### 5. 运行 Web 界面

```bash
python app.py
# 浏览器访问 http://127.0.0.1:7860
```

如果权重不在默认训练目录，可显式指定：

```bash
HELMET_WEIGHTS=weights/helmet_yolov8s_cbam_best.pt python app.py
```

### 6. 图片/视频推理

```bash
python scripts/predict.py --weights weights/helmet_yolov8s_cbam_best.pt \
  --source assets/demo.jpg --output runs/inference --conf 0.35
```

视频：

```bash
python scripts/predict.py --weights weights/helmet_yolov8s_cbam_best.pt \
  --source demo.mp4 --output runs/inference
```

### 7. 单元测试与图表

```bash
python -m unittest discover -s tests -v
python tools/make_diagrams.py
python tools/make_dataset_figure.py
python tools/make_charts.py
python tools/plot_curves.py
```

## 项目结构

```text
.
├── app.py                         # Gradio Web 入口
├── configs/
│   ├── data.yaml                  # 三类别数据配置
│   └── yolov8s-cbam.yaml          # P3/P4/P5 插入 CBAM 的模型配置
├── models/
│   └── cbam.py                    # CBAM 模块与 Ultralytics 注册
├── utils/
│   ├── pipeline.py                # 共享推理、报告、日志、视频处理
│   ├── violation.py               # 头部区域空间关联匹配
│   └── draw.py                    # OpenCV 绘制
├── scripts/
│   ├── train.py                   # 训练/续训/权重初始化
│   ├── evaluate.py                # 测试集 mAP 评估
│   ├── benchmark.py               # 参数、GFLOPs、FPS
│   ├── predict.py                 # 图片/视频推理
│   └── export_onnx.py             # ONNX 导出
├── tools/
│   ├── prepare_dataset.py         # head/helmet/person → person/helmet/no-helmet
│   ├── dataset_stats.py           # 数据统计
│   ├── vis_dataset.py             # 标注可视化
│   ├── plot_curves.py             # 训练曲线
│   └── make_*.py                  # 报告图表
├── tests/
│   └── test_violation.py          # 6 个判定算法单元测试
├── datasets/README.md             # 数据集说明
├── docs/
│   ├── 实验报告.docx              # 课程报告
│   ├── 实验报告.pdf
│   └── images/                    # 报告图表
├── assets/                        # 演示图片
├── weights/README.md              # 权重放置说明（.pt 不提交）
├── requirements.txt
└── LICENSE
```

## 方法简述

### CBAM 的插入位置

```text
P3 C2f → CBAM(128) → P4 Conv → P4 C2f → CBAM(256)
→ P5 Conv → P5 C2f → SPPF → CBAM(512) → PAN-FPN → Detect
```

### 头部空间关联

1. 取每个人框上部 30% 作为头部候选区，并向四周扩展少量边距；
2. 计算候选区与 `helmet`、`no-helmet` 框的加权得分 `0.65×IoU + 0.35×包含率`；
3. 按得分从高到低做一对一贪心匹配，`helmet` 优先，其次 `no-helmet`；
4. 匹配成功输出 `safe` 或 `violation`，否则输出 `unknown`。

## 实验报告

完整报告见：

- [实验报告.pdf](docs/实验报告.pdf)
- [实验报告.docx](docs/实验报告.docx)

报告按课程模板包含绪论、主要技术、需求分析、总体设计、前后端与可视化、数据采集与预处理、人工智能算法、大模型使用情况说明、总结与展望、参考文献和附录。

## 模型权重

仓库不提交 `.pt` 权重。最优权重已上传到 [v1.0.0 Release](https://github.com/Seckill520/yolo-safety-detection/releases/tag/v1.0.0)，下载后放到：

```text
weights/helmet_yolov8s_cbam_best.pt
```

也可以直接解压提交 zip，里面已经带有该权重。更多说明见 [weights/README.md](weights/README.md)。

## 许可证

本项目采用 MIT 许可证，详见 [LICENSE](LICENSE)。

## 致谢

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [CBAM 原论文](https://arxiv.org/abs/1807.06521)
- [Safety Helmet Dataset](https://universe.roboflow.com/dataperson/safety-helmet-dataset-uvh1t/dataset/1)
- [Gradio](https://github.com/gradio-app/gradio)
