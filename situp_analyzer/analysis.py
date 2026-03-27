"""项目名称：基于深度学习的智能仰卧起坐计数与动作规范检测系统

作者信息：李国敬

GitHub：liguojing112

创建日期：2026/3/27

许可证：MIT"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .config import AnalyzerConfig
from .pose_estimator import Point2D, PoseFrameData


@dataclass
class FrameAnalysisResult:
    """单帧分析结果。

    该结构用于可视化与调试：
    - angle: 当前帧躯干角度（若关键点无效则为 None）
    - state: 当前状态机状态（down / up）
    - count: 当前累计完整动作次数
    - in_cycle_hands_violation: 当前周期是否已触发手部违规
    - in_cycle_min_angle: 当前周期最小角度（仅在 up 阶段有效）
    """

    angle: Optional[float]
    state: str
    count: int
    in_cycle_hands_violation: bool
    in_cycle_min_angle: Optional[float]


class SitUpStateMachine:
    """仰卧起坐状态机。

    采用两态状态机进行计数：
    - down：躺下阶段
    - up：坐起阶段

    并在“完整周期（down -> up -> down）”粒度统计违规，避免逐帧重复告警。
    """

    def __init__(self, config: AnalyzerConfig) -> None:
        """初始化状态机与统计变量。"""
        self.config = config
        self.state: str = "down"
        self.count: int = 0

        # 三类违规累计计数。
        self.hands_off_head_count: int = 0
        self.insufficient_range_count: int = 0
        self.incomplete_landing_count: int = 0

        # 连续帧计数器：用于状态切换防抖。
        self._up_frame_streak: int = 0
        self._down_frame_streak: int = 0

        # 当前周期内的临时统计。
        self._cycle_hands_violation: bool = False
        self._cycle_min_angle: float = 180.0
        # 前若干帧肩部高度用于估计躺平参考位。
        self._reference_shoulder_y_values: list[float] = []
        self.reference_shoulder_y: Optional[float] = None

    @staticmethod
    def calculate_angle_deg(shoulder: Point2D, hip: Point2D, knee: Point2D) -> float:
        """计算肩-髋-膝三点夹角（度）。

        角度越小通常表示躯干越接近坐起，角度越大通常表示越接近躺平。
        """
        vector_shoulder = np.array([shoulder[0] - hip[0], shoulder[1] - hip[1]], dtype=np.float32)
        vector_knee = np.array([knee[0] - hip[0], knee[1] - hip[1]], dtype=np.float32)

        norm_shoulder = np.linalg.norm(vector_shoulder)
        norm_knee = np.linalg.norm(vector_knee)
        if norm_shoulder < 1e-6 or norm_knee < 1e-6:
            return 180.0

        cosine = float(np.dot(vector_shoulder, vector_knee) / (norm_shoulder * norm_knee))
        cosine = float(np.clip(cosine, -1.0, 1.0))
        angle_rad = np.arccos(cosine)
        return float(np.degrees(angle_rad))

    def _is_hands_off_head(self, pose_data: PoseFrameData) -> bool:
        """检测“手离开头部区域”违规。

        判定思路：
        1) 以肩中心 y 为基准；
        2) 以肩-髋垂直距离的比例定义头部区域下边界；
        3) 任一手腕 y 小于该边界（更靠上）即视为手离头。
        """
        if (
            pose_data.shoulder_center is None
            or pose_data.hip_center is None
            or pose_data.wrist_left is None
            or pose_data.wrist_right is None
        ):
            return False

        shoulder_y = pose_data.shoulder_center[1]
        shoulder_hip_vertical = abs(pose_data.hip_center[1] - shoulder_y)
        head_region_bottom_y = shoulder_y - self.config.hand_detection_offset_ratio * shoulder_hip_vertical

        left_above_head_region = pose_data.wrist_left[1] < head_region_bottom_y
        right_above_head_region = pose_data.wrist_right[1] < head_region_bottom_y
        return left_above_head_region or right_above_head_region

    def _update_reference_shoulder_y(self, shoulder_y: float) -> None:
        """更新躺平参考肩部高度。

        在分析初期累计若干帧肩部 y，取均值作为参考高度，用于
        “下落未完全着地”判定。
        """
        if self.reference_shoulder_y is not None:
            return
        self._reference_shoulder_y_values.append(shoulder_y)
        if len(self._reference_shoulder_y_values) >= self.config.warmup_frames_for_reference:
            self.reference_shoulder_y = float(np.mean(self._reference_shoulder_y_values))

    def _finalize_cycle(self, current_shoulder_y: float) -> None:
        """在一个完整周期结束时结算计数与违规。"""
        # 完成一次 up -> down，计作一个完整仰卧起坐。
        self.count += 1

        if self._cycle_hands_violation:
            self.hands_off_head_count += 1

        # 周期内最小角度仍偏大，说明起身高度不足。
        if self._cycle_min_angle > self.config.range_threshold:
            self.insufficient_range_count += 1

        if self.reference_shoulder_y is not None:
            # y 轴向下为正：若当前 y 明显更小，表示肩部仍偏高，未完全落下。
            if current_shoulder_y < self.reference_shoulder_y * self.config.shoulder_landing_ratio:
                self.incomplete_landing_count += 1

        # 清空周期临时变量，为下一次动作做准备。
        self._cycle_hands_violation = False
        self._cycle_min_angle = 180.0

    def process_frame(self, pose_data: PoseFrameData) -> FrameAnalysisResult:
        """处理单帧并推进状态机。

        Parameters
        ----------
        pose_data:
            当前帧关键点数据。

        Returns
        -------
        FrameAnalysisResult
            返回可视化所需的当前角度、状态、计数和周期标记信息。
        """
        if (
            not pose_data.visibility_ok
            or pose_data.shoulder_center is None
            or pose_data.hip_center is None
            or pose_data.knee_center is None
        ):
            # 关键点不完整时不更新状态，仅返回当前状态快照。
            return FrameAnalysisResult(
                angle=None,
                state=self.state,
                count=self.count,
                in_cycle_hands_violation=self._cycle_hands_violation,
                in_cycle_min_angle=self._cycle_min_angle if self.state == "up" else None,
            )

        shoulder = pose_data.shoulder_center
        hip = pose_data.hip_center
        knee = pose_data.knee_center
        angle = self.calculate_angle_deg(shoulder, hip, knee)

        shoulder_y = shoulder[1]
        self._update_reference_shoulder_y(shoulder_y)

        hands_off_head = self._is_hands_off_head(pose_data)
        if self.state == "up" and hands_off_head:
            # 周期内只要出现一次手部违规，就保持该标记到周期结束。
            self._cycle_hands_violation = True

        if self.state == "down":
            # 满足坐起条件则累计连续帧，否则清零。
            if angle < self.config.angle_up_threshold:
                self._up_frame_streak += 1
            else:
                self._up_frame_streak = 0

            if self._up_frame_streak >= self.config.consecutive_frames_for_switch:
                # 进入 up：记录当前周期初始信息。
                self.state = "up"
                self._up_frame_streak = 0
                self._cycle_hands_violation = hands_off_head
                self._cycle_min_angle = angle

        else:
            # up 阶段持续跟踪该周期最小角度，用于幅度不足判定。
            self._cycle_min_angle = min(self._cycle_min_angle, angle)
            if angle > self.config.angle_down_threshold:
                self._down_frame_streak += 1
            else:
                self._down_frame_streak = 0

            if self._down_frame_streak >= self.config.consecutive_frames_for_switch:
                self._down_frame_streak = 0
                self.state = "down"
                # 返回 down 时结算完整周期。
                self._finalize_cycle(current_shoulder_y=shoulder_y)

        return FrameAnalysisResult(
            angle=angle,
            state=self.state,
            count=self.count,
            in_cycle_hands_violation=self._cycle_hands_violation,
            in_cycle_min_angle=self._cycle_min_angle if self.state == "up" else None,
        )

    def get_violations(self) -> Dict[str, int]:
        """获取三类违规累计结果。"""
        return {
            "hands_off_head": self.hands_off_head_count,
            "insufficient_range": self.insufficient_range_count,
            "incomplete_landing": self.incomplete_landing_count,
        }
