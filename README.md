# football-number

基于参考工程的 YOLO + ByteTrack 结果，给足球比赛视频中的球员轨迹分配 `Team_id + jersey number` 形式的稳定 ID，例如 `A-10`。

本项目不创建新的 uv 环境。脚本会把 `reference-system/football_tracking` 加入 Python path，并复用其中的 YOLO 检测器、ByteTrack 跟踪器、模型权重和依赖环境。

## 目录结构

```text
football-number/
├── football_number/
│   ├── config.py              # 所有配置项，脚本不使用命令行参数
│   ├── batch.py               # clips 批处理辅助函数
│   ├── video_clip.py          # 视频裁剪
│   ├── tracking_export.py     # YOLO + ByteTrack 导出 JSON
│   ├── team_color.py          # 基于配置球衣颜色的队伍识别
│   ├── ocr.py                 # OpenCV 模板 OCR baseline
│   ├── jersey_assignment.py   # tracklet 采样、投票、号码分配
│   └── visualization.py       # 可视化输出视频
├── scripts/
│   ├── 01_cut_video.py
│   ├── 02_export_tracking.py
│   ├── 03_assign_jersey_numbers.py
│   └── 04_visualize_results.py
├── data/                      # 本地视频、图片和运行产物，已从 git 排除
│   ├── clips/
│   ├── exports/
│   └── visualizations/
├── reference-system/          # 参考工程，已从 git 排除
└── 球衣号码识别工程需求.md
```

## 配置

全部配置都在 [football_number/config.py](/home/fraser/cfa_project/football-number/football_number/config.py)。

首次使用通常需要改这些值：

```python
CLIP.input_video_path
ASSIGNMENT.team.colors_bgr
```

`CLIP.input_video_path` 支持 WSL 路径，也支持 Windows 风格路径，例如 `r"C:\Users\name\Videos\match.mp4"`，代码会自动转成 `/mnt/c/...`。

球衣颜色使用 OpenCV BGR 顺序，不是 RGB：

```python
colors_bgr={
    "A": (38, 34, 142),    # 示例图红色球衣
    "B": (199, 176, 111),  # 示例图浅蓝球衣
}
```

`02_export_tracking.py`、`03_assign_jersey_numbers.py`、`04_visualize_results.py` 默认都会遍历 `data/clips/*.mp4`。如果 `data/clips/` 下有两段视频，就会依次处理两段。

## 运行顺序

在项目根目录执行，并显式使用参考工程的 uv 项目：

```bash
uv --project reference-system/football_tracking run python scripts/01_cut_video.py
uv --project reference-system/football_tracking run python scripts/02_export_tracking.py
uv --project reference-system/football_tracking run python scripts/03_assign_jersey_numbers.py
uv --project reference-system/football_tracking run python scripts/04_visualize_results.py
```

四个脚本都不接收命令行参数，改配置后重新执行对应脚本即可。

## 产物

默认产物路径按视频文件名自动生成。假设 clip 是：

```text
data/clips/match_12_13_corner.mp4
```

对应产物为：

```text
data/exports/match_12_13_corner.tracking.json
data/exports/match_12_13_corner.jersey_assignments.json
data/visualizations/match_12_13_corner_jersey_tracking.mp4
```

`*.tracking.json` 保存每帧的 YOLO 检测和 ByteTrack 跟踪结果。后续号码识别和可视化都读取对应 clip 的这个 JSON，不会重复跑 YOLO。

`*.jersey_assignments.json` 保存每条连续 tracklet 的队伍、号码、置信度、最终标签和逐帧观测记录。

## 实现说明

### 1. 视频裁剪

[video_clip.py](/home/fraser/cfa_project/football-number/football_number/video_clip.py) 使用 ffmpeg 裁剪，默认时间为 `00:07:50` 到 `00:08:30`。

默认 `stream_copy=True`，会使用 `-c copy` 尽量保持原视频编码、分辨率和音视频参数不变。代价是裁剪点可能受关键帧影响。如果需要更精确切点，可以把 `stream_copy` 改成 `False`，但那会重新编码视频。

### 2. YOLO + Tracking

[tracking_export.py](/home/fraser/cfa_project/football-number/football_number/tracking_export.py) 复用参考工程，并批量处理 `data/clips/*.mp4`：

- `football_tracking.tracking.detector.get_detector`
- `football_tracking.tracking.tracker.ByteTracker`
- 默认模型 `reference-system/football_tracking/models/best.pt`

本项目逐个处理单个 clip，默认 `TRACKING.use_tensorrt=False`，会使用 `.pt` 权重推理。参考工程自带的 `best.engine` 是按原始 3 路视频 batch 构建的，单视频输入会出现 `input size ... not equal to max model size (3, 3, 640, 640)`。只有在你重新导出 batch=1 的 TensorRT engine 后，才建议把 `use_tensorrt` 改回 `True`。

导出的 JSON 是本项目后续阶段的唯一跟踪输入。

### 3. Team + Jersey Number 分配

[jersey_assignment.py](/home/fraser/cfa_project/football-number/football_number/jersey_assignment.py) 对每条 tracklet 按 `sample_stride_frames` 抽帧：

- 先用 [team_color.py](/home/fraser/cfa_project/football-number/football_number/team_color.py) 在 bbox 上半身区域估计球衣颜色，并匹配到配置中的 `A` / `B` 队；
- 再用 [ocr.py](/home/fraser/cfa_project/football-number/football_number/ocr.py) 对球员背部做多个候选裁剪，优先提取红/蓝球衣上的白色号码，同时保留 top-hat、Otsu、adaptive threshold 等灰度阈值候选；
- 对疑似粘连的宽连通域做垂直投影拆分，避免 `16`、`18` 这类两位数被当成一整块；
- 对同一 tracklet 的多次观测做加权投票，最终置信度同时考虑 OCR 分数、重复支持次数和结果一致性。
- 每条 sampled track 都会保留一个 `jersey_number` best guess；如果低于 `min_assignment_confidence`，会标记 `number_is_guess=true`，但不会再把号码清空成 `?`。可视化中低置信猜测显示为 `A-16?`，高置信确认显示为 `A-16`。

速度相关配置也在 `JerseyOcrConfig`：

```python
sample_stride_frames = 8
max_samples_per_track = 28
resize_long_side = 128
ocr_device = "auto"
parallel_workers = 4
```

`ocr_device="auto"` 会在可用时把模板分类阶段放到 CUDA 上；否则使用 NumPy 向量化 CPU 路径。注意连通域提取、阈值化和视频解码仍然是 CPU 工作，所以 GPU 加速不是整条 03 脚本的线性加速。若 GPU 路径在你的机器上因为小矩阵频繁拷贝反而慢，可以把 `ocr_device` 改成 `"cpu"`。

当前号码识别是 baseline，适合先跑通工程链路。广播视角下号码小、模糊、遮挡多，实际效果会强依赖视频清晰度、球员背身比例和球衣颜色配置。

### 4. 可视化

[visualization.py](/home/fraser/cfa_project/football-number/football_number/visualization.py) 读取视频、跟踪 JSON 和号码分配 JSON，输出带 bbox 和 `Team_id + jersey number` 标签的视频。

可视化默认通过 ffmpeg rawvideo 管道编码为 `libx264 -crf 18 -preset slow`，避免 OpenCV `mp4v` 默认重编码导致的明显糊化。若本机没有 ffmpeg，会回退到 OpenCV `VideoWriter`。

无法确认号码时，标签会显示为 `A-?`、`?-10` 或 `?-?`，便于后续筛查。

## 号码模型调研结论

优先调研了 SoccerNet / football jersey number recognition 方向：

- SoccerNet 官方有 Jersey Number Recognition challenge 和 `sn-jersey` 开发仓库，任务正是给 player tracklets 识别号码，但公开仓库主要提供数据集、baseline 和评测入口，不是一个可直接嵌入本项目推理的通用预训练 checkpoint。
- SoccerNet Game State Reconstruction 任务也包含队伍和球衣号码识别字段，但其工程目标是完整 game-state benchmark，不适合作为本项目当前阶段的即插即用号码 OCR 模块。
- 另有一些第三方 jersey-number temporal 模型或论文代码，但依赖、权重来源和输入格式不稳定，不适合在“复用参考 uv 环境、不新增复杂依赖”的当前阶段直接绑定。

因此本阶段实现 OpenCV OCR baseline，接口集中在 `TemplateDigitRecognizer`。后续如果拿到 SoccerNet 训练出的 checkpoint，可以只替换 [ocr.py](/home/fraser/cfa_project/football-number/football_number/ocr.py) 的识别器，`jersey_assignment.py` 的抽帧、投票、JSON 输出和可视化链路可以继续复用。

参考链接：

- https://github.com/SoccerNet/sn-jersey
- https://www.soccer-net.org/tasks/game-state-reconstruction
- https://github.com/mkoshkina/jersey-number-pipeline

## Git 仓库

本工程使用本地 git 仓库即可，不需要远程。`.gitignore` 已排除：

```text
reference-system/
data/
```

这样参考工程、视频片段、示例图片和运行产物都不会进入版本控制。
