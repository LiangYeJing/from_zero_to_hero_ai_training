"""跨章节实验工具：仅依赖公开数据和 checkpoint 契约。"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
# 允许直接运行各章入口，不要求重复安装内部包。
for name in ('02_classical_neural_networks','03_convolutional_neural_networks','04_transformer'):
    path = str(ROOT / name)
    if path not in sys.path:
        sys.path.insert(0, path)
DATA = ROOT / '01_data_collection/data/processed/processed'
