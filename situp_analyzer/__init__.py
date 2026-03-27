"""项目名称：基于深度学习的智能仰卧起坐计数与动作规范检测系统

作者信息：李国敬

GitHub：liguojing112

创建日期：2026/3/27

许可证：MIT"""

from .config import AnalyzerConfig
from .video_processor import process_video

__all__ = ["AnalyzerConfig", "process_video"]
