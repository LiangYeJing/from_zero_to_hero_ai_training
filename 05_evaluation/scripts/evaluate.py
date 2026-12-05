"""章节命令行入口；实际逻辑位于共享 ai_training 包。"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ai_training.evaluation import main
if __name__ == "__main__":
    main()
