from __future__ import annotations

import argparse

from transformer_chapter.data.bpe_tokenizer import ByteBPETokenizer


def main():
    parser = argparse.ArgumentParser(description="检查已训练 BPE Tokenizer 的分词结果。")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--text", required=True)
    args = parser.parse_args()

    tokenizer = ByteBPETokenizer.load(args.tokenizer)
    token_ids = tokenizer.encode(args.text)
    print(f"词表大小：{tokenizer.vocab_size}")
    print(f"Token 数量：{len(token_ids)}")
    print(f"Token IDs：{token_ids}")
    print("分词结果：")
    for token_id in token_ids:
        print(f"  id={token_id:5d}  token={tokenizer.token_text(token_id)!r}")
    print(f"还原文本：{tokenizer.decode(token_ids)!r}")


if __name__ == "__main__":
    main()
