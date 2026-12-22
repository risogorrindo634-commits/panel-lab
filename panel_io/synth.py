"""01§10：旧开发脚本的兼容入口。正式读写及校验不加载合成工具。"""

from data_tools.synth import SynthConfig, SynthPanel, make_panel

__all__ = ["SynthConfig", "SynthPanel", "make_panel"]
