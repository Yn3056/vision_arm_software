# 桌面级五轴视觉机械臂 · 50 mm 三色方块视觉工具

当前配置按 **50 mm × 50 mm × 50 mm 黄/绿/蓝正方体**、场地 **700×500×400 mm** 修改。代码仍保持“真实像素检测”和“模拟毫米适配”严格分离：

- **真实摄像头/照片** → `uncalibrated` 模式，只输出颜色、中心像素、表观边长、图像朝向和形状质量分，不输出假毫米。
- **固定合成演示** → `nominal_mock` 模式，用名义 `SIM-NOMINAL-50MM` 映射生成九字段毫米目标，驱动渲染、接口校验和离线抓放模拟。

> **重要边界**
> - 合成图中的原点 `(0,0)` 是**场地中心**，+X 向画面上方、+Y 向画面左方；这是与场地计算一致的离线名义坐标，不是实机标定。
> - `SIM-NOMINAL-50MM`、1.2 px/mm、毫米坐标、料盒位置、Z 高度和模拟时钟只供合成演示/接口联调，不能用于真机。
> - 真实相机要按场地镜头 FOV、畸变、曝光和白平衡实测；50 mm 方块下 720p/1080p 像素都已充足，主要矛盾是视场覆盖与合镜成像质量。

## 1. 直接运行

```powershell
cd D:\own_project\software
python -m arm_software demo --output outputs/demo
python -m unittest discover -s tests -v
```

本机用 Python 3.12 + OpenCV + Pillow 验证，45 项测试全部通过。`demo --show` 会用 Tkinter+Pillow 桌面窗口逐帧播放 9 步抓放模拟（不依赖 `cv2.imshow`）；按 `q`/`Esc` 退出。

### 新合成场景

- 场地：**700 mm × 500 mm × 400 mm**；
- 名义映射：1280×880 图像、1.2 px/mm、场地中心为原点；
- 50 mm 方块：名义边长 60 px，分割后外接边长约 61.9–62.6 px、置信度约 0.98；
- 三色各一块：黄 `(-150,-170) mm`、绿 `(45,155) mm`、蓝 `(-80,20) mm`；料盒在场地远端；
- 场景为顶视示意：700 mm 的 X 方向对应图像竖向，500 mm 的 Y 方向对应横向。

![50 mm 黄绿蓝标注演示](outputs/demo/annotated/desk_demo_labeled.jpg)

![50 mm 黄色目标模拟抓放](outputs/demo/simulation/sim_target_01_yellow.jpg)

输出：[原始合成图](outputs/demo/raw/desk_demo.png)、[标注图](outputs/demo/annotated/desk_demo_labeled.jpg)、[契约 JSONL](outputs/demo/annotations/observations.jsonl)、[视觉调试标签](outputs/demo/annotations/vision_labels.json)、[模拟日志](outputs/demo/logs/simulation_log.jsonl)、[运行摘要](outputs/demo/simulation_summary.json)。

## 2. 核心算法与本次尺寸适配

统一入口为 [`VisionPipeline`](arm_software/pipeline.py)，核心识别在 [`vision.py`](arm_software/vision.py)：

```text
BGR 帧 → 高斯模糊 → BGR→HSV → 每色 HSV 掩膜 + 开/闭运算
→ 外轮廓 + 面积筛选 → minAreaRect → 形状门槛
→ 轮廓矩质心 / 朝向 → 像素检测结果
→ 仅 nominal_mock 再映射为九字段毫米目标
```

本次针对 50 mm 方块的参数变化：

| 参数 | 旧值（5 mm 近摄演示） | 新值（50 mm、700×500×400 mm） |
|---|---|---|
| 名义映射 `calibration.id` | `SIM-NOMINAL-5MM` | **`SIM-NOMINAL-50MM`** |
| `pixels_per_mm` / 原点 | 8.0 / `(640,840)` | **1.2 / `(640,440)` 场地中心** |
| `cube.side_mm`、样件 `side_mm` | 5.0 mm | **50.0 mm** |
| `field` | 无 | **x_span=700，y_span=500，max_height=400 mm** |
| `workspace` | x 38–76，y ±60 mm | **x ±350，y ±250 mm（整场地）** |
| `detector.min_area_px` | 18 px² | **200 px²** |
| `detector.min_side_px` | 4 px | **10 px** |
| `camera_eval.min_cube_side_px` | 10 px | **20 px** |
| `camera_eval.requested_*` | 1280×720@30 | **1920×1080@30** |
| 3D 标记/路径 | 小范围近摄姿态 | 场地坐标系内的模拟观察位、料盒与路径（仍为假值） |

说明：50 mm 方块下 720p/1080p 的像素数量已远高于 20 px 目标；`min_area_px=200`、`min_side_px=10` 既保留足够检测余量，也过滤更多颜色噪点。形状门槛仍为 `min_squareness=0.60`、`min_solidity=0.80`、`min_fill_ratio=0.55`。

测试把合成图缩到 400×275 px（方块约 20 px）时三色仍全部检出；这不是实际相机定位精度，真实镜头畸变、失焦、曝光等仍需实测。

## 3. 真实相机测试与调参

真实相机始终走 `uncalibrated` 模式，不产生毫米契约。50 mm 方块重点从“追分辨率”改为“先保视场、对焦、颜色稳定”：

```powershell
# 找摄像头
python -m arm_software camera-scan --max-index 4 --backend dshow

# 保存原始样图（SPACE/s 保存，q/Esc 退出）
python -m arm_software capture --camera 0 --backend dshow --output outputs/captures --prefix sample --count 3

# 对真实照片/文件夹做像素标注（任意分辨率）
python -m arm_software samples --input outputs/captures --output outputs/samples --show

# 正式评分（不加 --show；按实际相机调整分辨率/格式）
python -m arm_software camera-test --camera 0 --backend dshow `
  --width 1920 --height 1080 --fps 30 --duration 5 `
  --label candidate_a --output outputs/camera_eval/candidate_a

python -m arm_software camera-compare --input outputs/camera_eval `
  --output outputs/camera_eval/comparison.md
```

`camera-test` 记录实际 FPS、单帧视觉延迟、亮度、过曝/欠曝、清晰度，以及黄/绿/蓝各自的出现率、表观边长、中心/位置抖动。报告里的 `estimated_mm_per_px_if_square` 只是 `cube.side_mm / side_px_mean` 的局部估计，不是标定。旧的5 mm实测报告与门槛不再适用，已从 `outputs/camera_eval` 清除；换用50 mm样件后需重新采集。

### 真实相机选型时必须确认

- 传感器画幅、水平/垂直/对角线FOV和所选镜头焦距；700×500 mm、H=400 mm 时16:9约需水平≥96.0°、垂直≥64.0°、对角线≥103.8°（若覆盖最大900×550 mm @H≤450 mm，约H≥94.7°、V≥62.9°、D≥102.5°）。
- 实际工作距离（约300–450 mm）能合焦、四角清晰、镜头畸变可接受。
- 彩色+IR-cut；曝光、增益、白平衡可手动或锁定。
- UVC免驱；真实格式（YUY2/MJPEG等）与实际帧率；例如USB2.0下1080p30通常只能MJPEG。
- 50 mm方块不需要4K；720p/1080p足够，预算优先给镜头、补光、支架。

## 4. 可调参数（后续主要改这里）

所有常用参数在 [`config/demo.json`](config/demo.json)；代码关键入口有 `[可修改]` 中文批注。

| 调整目标 | 配置位置 | 当前值/起步建议 |
|---|---|---|
| 真实相机颜色漏检/串色 | `colors[].hsv_ranges` | 黄16–38、绿42–90、蓝95–132；S/V下限按实拍调 |
| 排除小噪点/误检 | `detector.min_area_px`、`min_side_px`、`max_*` | 面积200–160000 px²、边长10–400 px |
| 反光条/不规则区域误检 | `min_squareness`、`min_solidity`、`min_fill_ratio` | 0.60 / 0.80 / 0.55 |
| 换样件尺寸 | `cube.side_mm`、`synthetic.blocks[].side_mm` | 50.0 mm |
| 换场地/图像映射 | `field`、`calibration`、`workspace`、`bins`、`motion`、`synthetic.blocks` | 演示用；700×500×400、1.2 px/mm，不可直接实机 |
| 相机筛选门槛 | `camera_eval` | 最小FPS15、表观边长≥20 px、出现率≥80%、中心抖动≤1.5 px、朝向抖动≤8°、P95≤50 ms、亮度≥50、过曝≤5%、欠曝≤20%、清晰度≥20 |
| 真实标定扩展 | `pipeline.py` 新模式、`vision.py::analyze_nominal` | 保留像素检测和九字段，只替换坐标映射/`calib_id` |

详细说明：[整体框架](docs/architecture.md) · [调参指南](docs/tuning_guide.md) · [摄像头评测流程](docs/camera_selection.md) · [数据接口](docs/interface.md)。

## 5. 目录与边界

```text
arm_software/     pipeline / vision / camera / camera_eval / demo_scene / render / config / contracts / simulation / cli / preview
config/demo.json  50 mm、700×500×400 mm 的当前唯一主配置
docs/             框架、调参、相机评测、接口
schemas/          九字段 JSON Schema
tests/            45项 unittest
outputs/demo/     当前50 mm、700×500×400 mm合成演示产物
```

未完成：真实镜头畸变/九点标定、真实毫米精度、逆运动学、舵机通信和真实抓取；`SIM-NOMINAL-50MM` 不能用于实机。真实阈值、场地安装高度和最终相机仍需用实拍50 mm样件验证。 
