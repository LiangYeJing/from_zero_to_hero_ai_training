from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from transformer_chapter.data.bpe_tokenizer import ByteBPETokenizer
from transformer_chapter.models import TransformerEncoderClassifier


def main():
    parser = argparse.ArgumentParser(description="使用训练好的 Transformer Encoder 预测文本情感。")
    parser.add_argument("--checkpoint", required=True, help="best.pt 路径")
    parser.add_argument("--tokenizer", default=None, help="tokenizer.json；默认从 Checkpoint 同目录读取")
    parser.add_argument("--text", required=True, help="待预测文本")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    tokenizer_path = Path(args.tokenizer) if args.tokenizer else (checkpoint_path.parent.parent if checkpoint_path.parent.name == "checkpoints" else checkpoint_path.parent) / "tokenizer.json"
    checkpoint = torch.load(
        checkpoint_path,
        map_location=args.device,
        weights_only=False,
    )
    tokenizer = ByteBPETokenizer.load(tokenizer_path)

    model = TransformerEncoderClassifier(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(args.device)
    model.eval()

    experiment_config = checkpoint["experiment_config"]
    max_length = int(experiment_config["model_config"]["max_length"])
    token_ids = tokenizer.encode(
        args.text,
        add_cls=True,
        add_eos=True,
        max_length=max_length,
    )
    input_ids = torch.tensor(token_ids, dtype=torch.long).unsqueeze(0).to(args.device)

    with torch.no_grad():
        logits = model(input_ids)
        probabilities = torch.softmax(logits, dim=-1)[0]
        predicted_id = int(probabilities.argmax().item())

    id_to_label = experiment_config["id_to_label"]
    label_names = experiment_config.get("label_names", {})
    raw_label = id_to_label[str(predicted_id)]
    display_label = label_names.get(raw_label, raw_label)

    result = {
        "text": args.text,
        "predicted_class_id": predicted_id,
        "predicted_label": raw_label,
        "display_label": display_label,
        "probabilities": {
            id_to_label[str(index)]: float(probability)
            for index, probability in enumerate(probabilities)
        },
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
