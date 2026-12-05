from __future__ import annotations

import argparse
from pathlib import Path

import torch

from transformer_chapter.data.bpe_tokenizer import ByteBPETokenizer
from transformer_chapter.models import GPTLanguageModel


def main():
    parser = argparse.ArgumentParser(description="使用训练好的 Decoder-only GPT 自回归生成文本。")
    parser.add_argument("--checkpoint", required=True, help="best.pt 路径")
    parser.add_argument("--tokenizer", default=None, help="tokenizer.json；默认从 Checkpoint 同目录读取")
    parser.add_argument("--prompt", default="The history of")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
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

    model = GPTLanguageModel(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"])
    model.to(args.device)
    model.eval()

    prompt_ids = tokenizer.encode(args.prompt, add_bos=True)
    if len(prompt_ids) > model.block_size:
        prompt_ids = prompt_ids[-model.block_size:]
    input_ids = torch.tensor(prompt_ids, dtype=torch.long).unsqueeze(0).to(args.device)

    generated = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
    )[0].tolist()

    print("生成结果：")
    print(tokenizer.decode(generated))


if __name__ == "__main__":
    main()
