# 智能仰卧起坐计数与动作规范检测系统

一个面向毕业设计的离线视频分析系统。  
基于 **MediaPipe Pose + OpenCV + NumPy + Gradio**，实现仰卧起坐自动计数与动作规范检测，并输出可复核的标注视频和结构化报告。

---

## 项目亮点

- **自动计数**：基于两态状态机（`down -> up -> down`）统计完整动作次数。
- **动作质量评估**：支持三类违规检测：
  - 双手离开头部
  - 起身幅度不足
  - 下落未完全着地
- **可解释结果**：输出叠加关键点、角度、状态与计数的标注视频。
- **可复现实验**：导出 JSON 报告，包含参数快照与处理元信息。
- **本地化部署**：无需云端，普通笔记本即可运行。

---

## 效果展示（预留图片区）

> 将图片放到 `docs/images/` 目录后，替换下方占位图路径即可。

### 1) 系统界面
![系统界面占位图](docs/images/ui-placeholder.png)

### 2) 标注视频帧示例
![标注视频帧占位图](docs/images/overlay-placeholder.png)

### 3) 结果报告示例
![结果报告占位图](docs/images/report-placeholder.png)

---

## 技术架构

```text
输入视频 -> 姿态估计(Pose) -> 状态机计数/违规检测 -> 可视化叠加 -> 结果导出
```

- **姿态估计层**：提取肩、髋、膝、手腕、鼻子等关键点。
- **分析层**：根据角度阈值与连续帧防抖进行状态切换与违规统计。
- **可视化层**：绘制关键点、骨架线、角度、状态和实时计数。
- **交互层**：Gradio 页面上传视频、调整参数、查看结果与下载报告。

---

## 项目结构

```text
sit_up_analyzer/
├── app.py                         # Gradio 入口
├── requirements.txt               # 依赖列表
├── README.md
├── outputs/                       # 分析结果输出目录
└── situp_analyzer/
    ├── __init__.py
    ├── analysis.py                # 状态机与违规检测逻辑
    ├── config.py                  # 参数配置
    ├── io_utils.py                # 报告读写工具
    ├── pose_estimator.py          # 姿态关键点提取
    ├── video_processor.py         # 视频主流程
    └── visualization.py           # 标注绘制
```

---

## 环境要求

- Python 3.10 / 3.11（推荐 3.11）
- Windows 10/11、macOS 或 Linux
- 摄像视频建议为单人侧视角，光照充足，人物完整入镜

---

## 安装与启动

```bash
cd sit_up_analyzer
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

浏览器访问：`http://127.0.0.1:7860`

---

## 使用说明

1. 上传本地视频（`mp4` / `avi` / `mov`）。
2. 按需调整参数（可先使用默认值）。
3. 点击「开始分析」。
4. 查看：
   - 总次数与违规统计
   - 可选标注视频预览
   - JSON 报告下载

---

## 输出结果

分析完成后会在 `outputs/` 目录生成：

- `outputs/<视频名>_report.json`
- `outputs/<视频名>_annotated*.mp4`（勾选“生成标注视频”时）

`JSON` 报告关键字段：

- `video_name`：输入视频名
- `total_count`：仰卧起坐总次数
- `violations`：三类违规计数
- `parameters`：本次分析参数
- `meta`：帧数、有效帧、编码信息等元数据

---

## 参数说明（核心）

- `angle_up_threshold`：进入坐起状态阈值（角度小于该值）。
- `angle_down_threshold`：回到躺下状态阈值（角度大于该值）。
- `range_threshold`：周期最小角度仍大于该值，判定幅度不足。
- `consecutive_frames_for_switch`：状态切换所需连续帧数（防抖）。
- `hand_detection_offset_ratio`：手部离头检测区域比例。
- `shoulder_landing_ratio`：下落到位判定比例。

---

## 常见问题

### 1. 页面打不开
- 请访问 `http://127.0.0.1:7860`，不要使用 `0.0.0.0`。

### 2. 有结果但预览视频空白
- 项目已内置转码流程；若仍异常，请检查浏览器是否拦截本地视频播放，或直接查看 `outputs/` 内的视频文件。

### 3. 统计结果偏差较大
- 优先保证拍摄角度为**侧视**、人物完整入镜、动作连续无遮挡。
- 可适当微调角度阈值和连续帧参数。

---

## 免责声明

本项目用于课程学习与毕业设计展示，不作为医疗诊断或专业运动评测依据。
