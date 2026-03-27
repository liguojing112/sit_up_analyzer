"""项目名称：基于深度学习的智能仰卧起坐计数与动作规范检测系统

作者信息：李国敬

GitHub：liguojing112

创建日期：2026/3/27

许可证：MIT"""

from dataclasses import dataclass


@dataclass
class AnalyzerConfig:
    """分析器配置项。

    该配置类集中管理计数与违规检测的关键阈值，便于在不同拍摄角度、
    不同人群或不同视频分辨率下快速调参，而无需改动核心逻辑代码。
    """

    # down -> up 的角度阈值：当肩-髋-膝夹角连续小于该值时，进入坐起状态。
    angle_up_threshold: float = 90.0
    # up -> down 的角度阈值：当夹角连续大于该值时，回到躺下状态并完成一次计数。
    angle_down_threshold: float = 160.0
    # 坐起幅度判定阈值：一个周期内最小角度仍大于该值，则判定“幅度不足”。
    range_threshold: float = 80.0
    # 手部违规检测比例：基于肩-髋垂直距离定义“头部区域”下边界。
    hand_detection_offset_ratio: float = 0.2
    # 下落到位比例：当前肩部 y 小于参考 y * 比例时，判定“未完全着地”。
    shoulder_landing_ratio: float = 0.95
    # 防抖参数：状态切换需连续满足阈值条件的帧数。
    consecutive_frames_for_switch: int = 3
    # 关键点最小可见性：低于该值的关键点会被视为无效。
    min_landmark_visibility: float = 0.3
    # 躺平参考肩部高度估计所需的预热帧数。
    warmup_frames_for_reference: int = 30
    # 是否输出带关键点和文本叠加的标注视频。
    draw_annotations: bool = True
