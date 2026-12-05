"""第四章视觉 Transformer：注入模型，复用第三章训练入口。"""
from pathlib import Path
import sys, importlib.util
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import ai_training
from transformer_chapter.models.vit import VisionTransformer
if __name__ == "__main__":
    spec=importlib.util.spec_from_file_location("image_train",ROOT/"03_convolutional_neural_networks/scripts/train_cnn.py")
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    mod.main(extra_models={"vit":VisionTransformer}, default_model="vit",default_output=str(ROOT/"04_transformer/artifacts"))
