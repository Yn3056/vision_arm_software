# 整体算法框架

## 1. 实现范围

输入是三色 **50 mm × 50 mm × 50 mm** 正方体的图像或摄像头帧，场地口径为 **700×500×400 mm**（X 向 700 mm、Y 向 500 mm、最大高度 400 mm）；目标是得到每块方块的颜色、中心、表观边长、朝向及质量指标，供摄像头选型和后续机械臂定位使用。当前已完成真实像素识别、相机评测和离线接口模拟；**尚未**完成真实毫米标定、逆运动学、舵机控制和实机抓取。

## 2. 主数据流

```text
                    ┌─ 合成板（离线演示）
                    │      │ nominal_mock
                    ▼      ▼
摄像头/视频/照片 → VisionPipeline ──► VisionResult
  VideoSource       │                    ├─ detections: 像素颜色/中心/边长/朝向/质量
                    │                    └─ targets:    九字段毫米契约
                    │                          （仅 nominal_mock；真实相机模式为空）
                    │
                    ├─► 标注图/样本标签：samples、camera-test 快照
                    ├─► 相机评分：camera_eval（出现率、边长、中心/朝向抖动、清晰度…）
                    └─► 后续：真实标定 → contracts 校验 → 运动规划/真机（待做）
```

## 3. 分层职责

| 层 | 文件/入口 | 输入 → 输出 | 可替换点 |
|---|---|---|---|
| 输入层 | `camera.VideoSource` | 摄像头索引/视频 → BGR 帧、协议属性 | 换相机通常只改 `--camera/--backend`；换 SDK 才改此适配器 |
| 预处理 | `vision.preprocess_frame` | BGR → 平滑 BGR | `detector.blur_kernel`，或在此加白平衡/去噪/畸变校正 |
| 分割 | `vision.color_mask` | HSV + 每色阈值 → 二值掩膜 | 改 `colors[].hsv_ranges`；换 Lab/ML 模型时替换此层 |
| 候选轮廓 | `vision._raw_contours` | 图片 → 颜色、轮廓、面积 | 可调整 `detector.morph_kernel/min_area_px/max_area_px` |
| 几何/形状门槛 | `vision._shape_metrics`、`_image_detections` | 轮廓 → `Detection` | 改 `detector.min_side_px/max_side_px/min_squareness/min_solidity/min_fill_ratio` |
| 输出适配 | `VisionPipeline.analyze` | `VisionResult` | 与渲染/相机评估解耦；新增真实 `calibrated` 模式时只改这一层的适配 |
| 接口验证 | `contracts.py` | JSONL/目标 → 接受或拒绝原因 | 后续真实控制必须保持九字段语义 |
| 显示 | `render.py` | 检测/计划 → 中文说明栏 + 标注/路径图 | 改颜色、字号、布局只改 UI；不改变检测结果 |
| 相机评价 | `camera_eval.py` | 连续帧 + `VisionResult` → 报告 JSON/Markdown | 门槛在 `config.camera_eval` |
| 离线控制演练 | `simulation.py` | 契约目标 → 9 步状态/日志 | 仅为接口演练，真实运动控制不在此处实现 |

## 4. 目标检测算法（核心）

### 4.1 预处理与颜色分割

1. 高斯模糊 `blur_kernel=3` 抑制传感器噪声。50 mm 方块投影足够大时仍保留较小核，边缘更清晰；低光噪声大时可再调大。
2. BGR→HSV。H 对光照亮度相对不敏感，S/V 阈值去掉灰底板、反光和阴影。
3. 三色阈值为互不重叠的色相段：黄色 16–38、绿色 42–90、蓝色 95–132（OpenCV H 0–179）。黄色和绿色间留 3 个 Hue 单位缓冲，减少边界像素同时落入两类。
4. 每色掩膜先开运算去孤立色点，再闭运算补因高光/抗锯齿造成的小裂缝。
5. 查找外轮廓。当前假设每块方块至少部分露出、彼此不粘连；严重遮挡/粘连留待后续步骤处理。

### 4.2 形状筛选

对每个轮廓的最小外接旋转矩形 `minAreaRect`：

- `area_px`：轮廓面积。默认必须在 `[200, 160000]`。
- `side_px = sqrt(w*h)`：表观边长，是旋转不变的分辨率代理量，默认 `10–400 px`。
- `squareness = min(w,h)/max(w,h)`：必须 ≥0.60，滤掉细长反光条。
- `solidity = contourArea / convexHullArea`：必须 ≥0.80，滤掉破碎/不规则亮斑。
- `fill_ratio = contourArea/(w*h)`：必须 ≥0.55，滤掉空心环或只沾边的区域。
- `confidence = (squareness*solidity*fill_ratio)^(1/3)`：仅作为调试质量分，不参与标定精度声明。

合成图中 50 mm 方块名义边长 60 px，分割后外接边长约 61.9–62.6 px（阈值/抗锯齿边缘会计入约 1 px 边界），`confidence` 约 0.98。缩小整张板到 400×275 时边长约 19.5–20 px，三色仍全部检出；再小则中心和朝向噪声迅速增大。实际相机应按20 px以上作为较稳目标。

### 4.3 中心与朝向

- **中心：** 用轮廓矩 `m10/m00, m01/m00`（面积质心），比单一矩形角点对小噪声更稳。
- **图像朝向 `yaw_image_deg`：** `minAreaRect` 的一条边方向，换算成画面中从右方起逆时针的角度，正方形取模 90°。
- **名义场地朝向 `yaw_deg`：** 在 `nominal_mock` 中按名义像素轴换算成从 +X 起逆时针、模 90°；只有合成演示用，真实底座坐标需标定。
- **表观边长：** 由像素几何直接得到，是相机选型/小目标可辨性的代理量，不是毫米测量。

## 5. 两种输出模式

### `uncalibrated`（真实相机）

- `VisionResult.detections` 有颜色、像素中心、像素边长、图像朝向、形状指标。
- `targets` 故意为空，`calib_id="UN-CALIBRATED"`。
- 可用于 `samples`、`camera-test`、真实相机调试；绝不会把未标定的像素冒充毫米。

### `nominal_mock`（仅合成演示）

- 固定 `SIM-NOMINAL-50MM`：1280×880、1.2 px/mm、原点 `(640,440)` 为**场地中心**、+X 屏幕向上/+Y 屏幕向左；700 mm 的 X 向对应图像竖向，500 mm 的 Y 向对应横向。
- 将检测质心映射为毫米，按配置的场地范围（x ±350 mm、y ±250 mm）筛选，再生成九字段 `VisionTarget`。
- 用于验证渲染、JSONL、接口校验、模拟器；真实摄像头不进入此模式。

后续真实标定应新增 `calibrated` 适配模式：复用 `uncalibrated` 的像素检测，只替换像素→底座坐标转换和 `calib_id`。九字段契约保持不变；演示用的场地中心原点不能直接当作实际底座坐标系。

## 6. 相机选型在整个框架中的位置

选型不是“看画面清楚”这么简单，而是量化相机能否稳定分辨 50 mm 目标。50 mm 方块下720p/1080p已有充足像素，因此优先确认视场与镜头覆盖、合焦、颜色/曝光稳定性：

1. 纯相机指标：实际帧率、延迟、亮度、过曝/欠曝、清晰度。
2. 识别指标：黄/绿/蓝各自出现率、边长均值（越小越难看清），中心 jitter、朝向 jitter。
3. 只有“相机指标都过 + 三色都有足够出现率/足够像素边长/足够稳定”才标 `shortlist`。
4. 画面正常但没放方块 → `sensor_ok_no_targets`，不能算识别通过，也不能算相机识别失败。

指标定义和实测见 [camera_selection.md](camera_selection.md)。
