# 摄像头选型与评测（50 mm 方块、700×500×400 mm 场地）

## 1. 目标与口径

为场地内 **50 mm 黄/绿/蓝正方体**选择摄像头。当前配置为：

- 场地：X×Y×Z = **700×500×400 mm**；
- 演示名义高度：H=400 mm，相机俯视场地中心；
- 方块：50 mm，原尺寸比之前误写的 5 mm 大 10 倍；
- 建议稳定表观边长：**≥20 px**（720p/1080p 在正确视场下远大于该值）；
- 视频输入：优先 USB UVC，支持 YUY2/NV12 或高质量 MJPEG；不要求4K。

50 mm 方块下分辨率已不是主要瓶颈，选型应优先保证：

1. 镜头能否以足够宽而低畸变的视场覆盖整场，并在实际安装高度合焦清晰；
2. 彩色+IR-cut、曝光/增益/白平衡可手动或锁定，三色稳定；
3. UVC接口、实际格式与帧率；
4. 最后确认分辨率/帧率余量。

## 2. 命令

```powershell
# 找摄像头
python -m arm_software camera-scan --max-index 4 --backend dshow

# 正式评分：不加 --show；输出目录按候选命名
python -m arm_software camera-test --camera 0 --backend dshow `
  --width 1920 --height 1080 --fps 30 --duration 5 `
  --label candidate_a --output outputs/camera_eval/candidate_a

# 探索/调焦时看实时叠加框和指标（可能降低帧率）
python -m arm_software samples --input outputs/captures --show

# 汇总已有报告
python -m arm_software camera-compare --input outputs/camera_eval `
  --output outputs/camera_eval/comparison.md
```

Windows 默认 `auto`/`dshow`；如果相机在 UVC 下仅支持 MJPG，`camera-test` 测试到的就是该格式解出的画面。需保证所选分辨率和格式组合确实可用。

## 3. 报告指标

每台相机输出 `camera_report.json`、`raw_snapshot.jpg`、`annotated_snapshot.jpg`。当前 `camera_eval` 起步门槛：

| 项目 | 起步要求 |
|---|---|
| 请求模式 | 1920×1080 @30 fps（实际以协商为准） |
| 实测帧率（含处理） | ≥15 fps，目标30 |
| 单帧视觉延迟 P95 | ≤50 ms |
| 平均亮度 | ≥50/255 |
| 过曝像素比例 | ≤5% |
| 欠曝像素比例 | ≤20% |
| 清晰度 Laplacian 方差中位数 | ≥20 |
| 每色出现率 | ≥80% |
| 每色表观边长均值 | ≥20 px（`sqrt(w*h)` from minAreaRect） |
| 中心抖动 RMS | ≤1.5 px |
| 朝向抖动标准差 | ≤8°（正方形模90°圆统计） |

`estimated_mm_per_px_if_square = cube.side_mm / side_px_mean = 50 / side_mean` 只是正对视角的局部 mm/px 代理，不是标定结果。报告状态定义：

- `shortlist`：相机及三色指标全过，可进入实机标定/抓取验证；
- `sensor_ok_no_targets`：相机画质/FPS正常但没看到三色目标，需要放入50 mm样件复测；
- `review_detections`：看到目标但未全部达标，查看逐色数据调光/镜头/阈值；
- `rejected_sensor`：帧率、亮度、清晰度等相机层不达标；
- `unusable`：无帧。

## 4. 与视场/分辨率的关系

按原稿700×500×400 mm口径：16:9传感器要完整覆盖需约水平 FOV≥96.0°、垂直≥64.0°、对角线≥103.8°；4:3传感器约需水平≥79.6°、垂直≥64.0°、对角线≥92.3°。若覆盖场地最大900×550×450 mm，16:9约需H≥94.7°、V≥62.9°、D≥102.5°。这些角度是几何起点，还要为方块半边长25 mm、桶形畸变、对焦误差留余量。

在该视场下，50 mm方块最远角像素数：720p约49 px（最大全幅约42.5 px）、1080p约73.5 px、4K约147 px；所以720p/1080p已经足够，4K对像素并非必需。但必须同时满足：

- 实际镜头能在安装高度H≈400 mm合焦并锁焦；
- 四角畸变小、边缘清晰；
- 有彩色+IR-cut、曝光/白平衡稳定；
- 接口真实帧率满足（1080p30未压缩约111 MB/s；USB2一般走MJPEG，USB3更稳）。

## 5. 常见候选的判断重点

- **电脑内置摄像头**：可做基线，但首测画面近黑、约10 fps且控制弱；换成50 mm后分辨率门槛降低，仍需补光后重测，不保证可作最终相机。
- **普通1080p USB UVC模组**：分辨率足够；关键看所选镜头FOV是否覆盖、畸变是否小、能否锁焦/锁曝光；不要买默认窄FOV拍不全的SKU。
- **4K 8MP模组**：有余量但分辨率过剩，应核实原生非插值、真实彩色30fps、USB3/UVC及辅助控制；不为4K忽略镜头/FOV/预算。
- **全局快门高帧率相机**：仅运动中抓拍/硬触发需要，首版静止取放不必优先。

旧的5 mm实测报告与门槛不再适用，已清除，请用50 mm样件在最终高度和光照下重新运行上述评测。
