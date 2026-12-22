# 模型权重

Git 仓库不提交 `.pt` 权重。训练完成后，可以把

```text
runs/detect/helmet_yolov8s_cbam/weights/best.pt
```

复制到本目录并命名为：

```text
weights/helmet_yolov8s_cbam_best.pt
```

`utils/pipeline.py` 会在默认训练路径不存在时自动回退到这个文件，因此：

```bash
python app.py
```

即可直接加载模型。也可以显式指定：

```bash
python scripts/predict.py \
  --weights weights/helmet_yolov8s_cbam_best.pt \
  --source assets/demo.jpg
```

如果把权重放在 GitHub Release 中，README 应补充对应的 Release 下载链接。
