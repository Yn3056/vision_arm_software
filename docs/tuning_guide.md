# 后续由你修改的地方（tuning guide）

优先级：**先用配置文件调，不够再改视觉函数，最后才动稳定接口**。代码里所有用户常改点都标了 `# [可修改]` / `[可修改]`，可用编辑器搜 `[可修改]` 定位。

## 1. 最高频：`config/demo.json`

### 1.1 颜色阈值 `colors[].hsv_ranges`

适用：真实 50 mm 方块串色、漏检、受灯光/白平衡影响。

每个颜色是一到多段 `[[H_min,S_min,V_min],[H_max,S_max,V_max]]`，OpenCV H 范围 0–179，S/V 0–255。当前起始：

| 颜色 | 演示 BGR | H | S 下限 | V 下限 |
|---|---|---|---|---|
| yellow | 35,215,245（BGR） | 16–38 | 80 | 70 |
| green | 62,198,72 | 42–90 | 80 | 50 |
| blue | 225,102,42 | 95–132 | 90 | 50 |

调试流程：

1. 用 `capture` 或手机在**最终灯光、工作距离、底板**下拍若干张，包含略亮、略暗、反光的情况。
2. `python -m arm_software samples --input 照片目录 --show` 看标注。
3. 打开标注图/侧栏：漏检的颜色先看对应像素在 HSV 中的范围；如果色相偏离就扩 H，如果颜色发灰/发白就降 S/V 下限，如果背景也被选中就升 S/V。
4. 每次只改一个颜色的一个边界；保存前后对比，最终用 `camera-test` 看三色出现率与稳定度。

注意黄色与绿色相邻，建议保留色相空隙；若真实绿色在暖光下偏黄，应同时收窄黄色上界/绿色下界，避免同一点落入两类。

### 1.2 目标形状门槛 `detector.*`

| 参数 | 默认 | 调大后 | 调小后 | 适用问题 |
|---|---:|---|---|---|
| `blur_kernel` | 3 | 更平滑，抗噪但可能抹掉小像素 | 1=不模糊，保留细节但也留噪声 | 低光噪声；小目标边缘 |
| `morph_kernel` | 3 | 去小噪点/补洞更强，但小目标可能变形 | 1=不形态学处理 | 亮点碎边/小孔 |
| `min_area_px` | 200 | 少误检，但漏更小/更远目标 | 抓更小目标，噪声风险↑ | 最直接的表观面积门槛 |
| `max_area_px` | 160000 | 允许更近/更大目标 | 去掉大面积彩色干扰 | 大块背景色干扰 |
| `min_side_px` | 10.0 | 只保留更大表观目标 | 允许更小目标 | `sqrt(w*h)` 尺度门槛 |
| `max_side_px` | 400.0 | 允许更大目标 | 排除近处整块干扰 | 过大物体 |
| `min_squareness` | 0.60 | 更“方”，但斜拍/小像素略变形会漏 | 容错更多，长条反光可能误检 | 长条反光、边缘碎片 |
| `min_solidity` | 0.80 | 更饱满，抗缺口 | 容忍反光缺口但噪声↑ | 破碎亮斑 |
| `min_fill_ratio` | 0.55 | 更实心，排除空心/细条 | 容忍中空反光但噪声↑ | 环形反光 |

建议先保证 `min_area_px` ≤ 实际最小投影面积的约1/2再逐步测，不要为了“零误检”把门限卡到真实方块也过不了。

### 1.3 实体尺寸 `cube.side_mm`

当前 50.0 mm。只影响相机报告中的 `estimated_mm_per_px_if_square = side_mm/side_px` 和说明；不会让未标定摄像头输出毫米坐标。换样件尺寸时同时改 `synthetic.blocks[].side_mm`。

### 1.4 相机选型门槛 `camera_eval`

当前是起步值，**不是场地验收标准**：

| 参数 | 默认 | 含义 |
|---|---:|---|
| `requested_width/height/fps` | 1920/1080/30 | 给相机的请求值；实际以报告的 negotiated 为准 |
| `sample_seconds` / `warmup_frames` | 5.0 / 12 | 预热后测量时长和丢弃帧数 |
| `min_fps` | 15 | 实测含处理帧率下限 |
| `min_cube_side_px` | 20 px | 每色平均表观边长下限（50 mm 方块的目标稳定值） |
| `min_presence_ratio` | 0.80 | 稳定静止放置时，颜色出现的帧比例下限 |
| `max_center_jitter_px` | 1.5 | 静止目标中心 RMS 抖动上限 |
| `max_orientation_jitter_deg` | 8.0 | 静止目标朝向 std 上限 |
| `max_latency_p95_ms` | 50 | 单帧视觉处理延迟 P95 上限 |
| `min_brightness` | 50/255 | 平均亮度下限，防全黑/太暗 |
| `max_overexposed_fraction` | 0.05 | 灰度≥250 的像素比例上限 |
| `max_underexposed_fraction` | 0.20 | 灰度≤10 的像素比例上限 |
| `min_sharpness` | 20 | 灰度 Laplacian 方差中位数下限（需结合实际相机调） |

如果场地要求更严格/更宽松，只改这里。`camera-compare` 只汇总已有报告，不会用新门槛自动重评旧报告；改门槛后需要重新运行 `camera-test`。

### 1.5 名义离线几何（不是实机参数）

`field`、`calibration`、`workspace`、`bins`、`motion`、`synthetic` 只用于 `demo` 的合成图和接口演练。当前为场地 700×500×400 mm、名义 1.2 px/mm、场地中心原点、50 mm 方块；实机不要套用 `SIM-NOMINAL-50MM`、料位、Z 值。真实标定阶段另建版本。

## 2. 代码级扩展点

| 你想做什么 | 改哪里 | 保持的约定 |
|---|---|---|
| 加去噪/白平衡/镜头畸变校正 | [`arm_software/vision.py`](../arm_software/vision.py) `preprocess_frame` | 输入/返回 H×W×3 BGR；不要在这里输出毫米 |
| 改用 Lab/HSV 自适应/颜色分类模型 | `vision.py::color_mask` 或替换 `_raw_contours` 的前段 | 返回每色 mask/候选轮廓；后续几何接口不变 |
| 改目标形状判据 | `vision.py::_shape_metrics` 和 `_image_detections` 的门槛判断 | 先改配置；只有要加新指标才改代码 |
| 加遮挡/粘连拆分、跨帧跟踪 | `vision.py::_image_detections` 之后或 `VisionPipeline.analyze` | 保留 `Detection` 的数据字段；跟踪状态不要混进 `contracts.py` |
| 接入真实毫米标定 | `pipeline.py::VisionPipeline` 新增 `calibrated`；`vision.py::analyze_nominal` 是适配模板 | 保留九字段 `VisionTarget`、单位和 `calib_id` 语义；不要复用模拟 `calib_id` |
| 改相机评分/选型门槛 | `camera_eval.py::_class_checks` + `config.demo.json camera_eval` | 只做筛选，不把指标写成标定精度 |
| 换摄像头采集 SDK（非 UVC/OpenCV） | `camera.py::VideoSource` | 暴露 `read/describe/release` 即可复用 `camera-test` |
| 改显示布局/配色 | `render.py`、`drawing.py` | 不要在这里修改检测数值 |
| 加相机曝光/白平衡调节 | `camera.py::VideoSource.__init__` 里增加显式参数，别默默改 | 注意 Windows 驱动可能持久保存设置，使用后恢复自动模式 |

## 3. 一段推荐的实拍调参顺序

1. **先保证相机画面正常**：镜头无遮挡、光线足够，`camera-test` 不再是 `rejected_sensor`，亮度/清晰度/FPS 达标。
2. 放一块黄色 50 mm 方块在视场中心，保存样图，`samples --show` 确认能检出；依次测绿色、蓝色，再检查取放区四角。
3. 三色分开都能检出后，再同时摆三块，检查间隙、反光、粘连、串色。
4. 固定光照与距离，跑 `camera-test` 看每个颜色的 `presence_ratio/side_px/center_jitter/orientation_jitter`；哪项不达标就调相应 HSV 或形状门槛，**一次只改一个变量**。
5. 用其他候选摄像头在相同条件下重复同一步，`camera-compare` 形成选型依据。最终选型还要结合场地要求（安装距离、视场、帧率、接口、价格）及实物抓取验证，而不是只看分类通过。

## 4. 文件与关键行索引

具体定义用函数名搜索最快：

- 预处理/分割：`vision.py` → `preprocess_frame`、`color_mask`
- 目标几何：`vision.py` → `_shape_metrics`、`_image_detections`
- 真实/名义输出：`vision.py` → `label_sample`、`analyze_nominal`、`pipeline.py`
- 相机读帧与评分：`camera.py` → `VideoSource`、`camera_eval.py` → `evaluate_camera`
- 阈值配置：`config/demo.json` + `config.py` 对数据类的说明

任何参数修改后建议重新跑 `python -m unittest discover -s tests -v`；真实相机测试报告是实验记录，不要手工改结果冒充实测。
