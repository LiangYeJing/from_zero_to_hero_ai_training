from __future__ import annotations

import json
import re
import random
from collections import Counter
from pathlib import Path
from typing import Iterable


class ByteBPETokenizer:
    """
    一个便于阅读的 Byte-level BPE 实现。

    这里采用“词边界内合并”的简化 Byte-BPE：
    1. UTF-8 字节作为初始符号，因此不会因为未登录字符而丢失文本；
    2. 统计训练语料中相邻字节符号对的频率；
    3. 每轮合并频率最高的一对符号；
    4. 编码时按照学习到的 Merge Rank 重放合并规则。

    它用于理解 BPE 的基本机制，不声称与 GPT-2 / tiktoken 的正则预分词、
    字节映射和完整词表完全等价。
    """

    SPECIAL_TOKENS = ("<pad>", "<unk>", "<bos>", "<eos>", "<cls>")
    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3
    CLS_ID = 4
    BYTE_OFFSET = len(SPECIAL_TOKENS)
    BYTE_COUNT = 256
    _SPLIT_PATTERN = re.compile(r"\s+|\S+", flags=re.UNICODE)

    def __init__(
        self,
        merges: list[tuple[bytes, bytes]] | None = None,
        *,
        requested_vocab_size: int | None = None,
        max_training_words: int | None = None,
        sampling_seed: int = 42,
    ) -> None:
        self.merges = list(merges or [])
        self.requested_vocab_size = requested_vocab_size
        self.max_training_words = max_training_words
        self.sampling_seed = sampling_seed
        self.id_to_bytes: list[bytes | None] = [None] * self.BYTE_OFFSET
        self.id_to_bytes.extend(bytes([value]) for value in range(256))
        self.token_to_id: dict[bytes, int] = {
            token: index
            for index, token in enumerate(self.id_to_bytes)
            if token is not None
        }
        self.merge_ranks: dict[tuple[bytes, bytes], int] = {}

        # Merge 的顺序就是 BPE Rank；相同字节串只保留一个词表 ID。
        for rank, pair in enumerate(self.merges):
            self.merge_ranks[pair] = rank
            merged = pair[0] + pair[1]
            if merged not in self.token_to_id:
                self.token_to_id[merged] = len(self.id_to_bytes)
                self.id_to_bytes.append(merged)

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        *,
        vocab_size: int = 2048,
        min_frequency: int = 2,
        max_training_words: int = 200_000,
        sampling_seed: int = 42,
    ) -> "ByteBPETokenizer":
        """只用传入的训练文本学习 BPE 词表，避免验证集和测试集泄漏。"""
        minimum_size = cls.BYTE_OFFSET + cls.BYTE_COUNT
        if vocab_size < minimum_size:
            raise ValueError(
                f"vocab_size 至少为 {minimum_size}，当前为 {vocab_size}"
            )
        if min_frequency < 1:
            raise ValueError("min_frequency 必须大于等于 1")
        if max_training_words < 1:
            raise ValueError("max_training_words 必须大于 0")

        # Reservoir Sampling 从整个训练语料中均匀抽取词元，避免只使用语料开头。
        rng = random.Random(sampling_seed)
        sampled_words: list[str] = []
        observed_words = 0
        for text in texts:
            for word in re.findall(r"\S+", text, flags=re.UNICODE):
                if not word:
                    continue
                observed_words += 1
                if len(sampled_words) < max_training_words:
                    sampled_words.append(word)
                else:
                    replacement_index = rng.randrange(observed_words)
                    if replacement_index < max_training_words:
                        sampled_words[replacement_index] = word

        # Counter 合并重复单词，后续 Pair Frequency 仍按抽样词频加权。
        word_counts: Counter[tuple[bytes, ...]] = Counter(
            tuple(bytes([value]) for value in word.encode("utf-8"))
            for word in sampled_words
        )
        if not word_counts:
            raise ValueError("没有可用于训练 BPE 的文本词元。")

        merges: list[tuple[bytes, bytes]] = []
        max_merges = vocab_size - minimum_size

        for _ in range(max_merges):
            pair_counts: Counter[tuple[bytes, bytes]] = Counter()

            # 统计相邻符号对，使用词频加权，而不是只统计唯一单词数量。
            for symbols, frequency in word_counts.items():
                for left, right in zip(symbols, symbols[1:]):
                    pair_counts[(left, right)] += frequency

            if not pair_counts:
                break

            # 频率相同时按字节内容排序，保证相同输入得到相同词表。
            best_pair, best_frequency = min(
                pair_counts.items(),
                key=lambda item: (-item[1], item[0][0], item[0][1]),
            )
            if best_frequency < min_frequency:
                break

            merges.append(best_pair)
            merged_symbol = best_pair[0] + best_pair[1]
            updated_counts: Counter[tuple[bytes, ...]] = Counter()

            # 在所有唯一单词中应用本轮合并规则。
            for symbols, frequency in word_counts.items():
                merged_symbols: list[bytes] = []
                index = 0
                while index < len(symbols):
                    if (
                        index + 1 < len(symbols)
                        and symbols[index] == best_pair[0]
                        and symbols[index + 1] == best_pair[1]
                    ):
                        merged_symbols.append(merged_symbol)
                        index += 2
                    else:
                        merged_symbols.append(symbols[index])
                        index += 1
                updated_counts[tuple(merged_symbols)] += frequency

            word_counts = updated_counts

        return cls(
            merges,
            requested_vocab_size=vocab_size,
            max_training_words=max_training_words,
            sampling_seed=sampling_seed,
        )

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_bytes)

    def _merge_symbols(self, symbols: list[bytes]) -> list[bytes]:
        """按最早学习到的 Merge Rank 反复合并当前序列。"""
        symbols = list(symbols)
        while len(symbols) > 1:
            best_rank = None
            best_index = None

            for index in range(len(symbols) - 1):
                rank = self.merge_ranks.get((symbols[index], symbols[index + 1]))
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_index = index

            if best_index is None:
                break

            index = best_index
            symbols[index:index + 2] = [symbols[index] + symbols[index + 1]]

        return symbols

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        add_cls: bool = False,
        max_length: int | None = None,
    ) -> list[int]:
        """将文本转换为 Token ID；空格和换行也会保留为 UTF-8 字节。"""
        if not isinstance(text, str):
            raise TypeError("encode 的输入必须是字符串。")

        token_ids: list[int] = []
        if add_bos:
            token_ids.append(self.BOS_ID)
        if add_cls:
            token_ids.append(self.CLS_ID)

        for segment in self._SPLIT_PATTERN.findall(text):
            byte_symbols = [bytes([value]) for value in segment.encode("utf-8")]
            # 只在非空白片段内部应用 BPE，保留原始空白字符。
            if not segment.isspace():
                byte_symbols = self._merge_symbols(byte_symbols)
            for symbol in byte_symbols:
                token_ids.append(self.token_to_id.get(symbol, self.UNK_ID))

        if add_eos:
            token_ids.append(self.EOS_ID)

        if max_length is not None:
            if max_length < 1:
                raise ValueError("max_length 必须大于 0")
            token_ids = token_ids[:max_length]
            if add_eos and token_ids and token_ids[-1] != self.EOS_ID:
                token_ids[-1] = self.EOS_ID
        return token_ids

    def decode(self, token_ids: Iterable[int]) -> str:
        """将 Token ID 还原为 UTF-8 文本，跳过训练控制用特殊 Token。"""
        chunks: list[bytes] = []
        for token_id in token_ids:
            token_id = int(token_id)
            if token_id < 0 or token_id >= len(self.id_to_bytes):
                continue
            if token_id < self.BYTE_OFFSET:
                continue
            token_bytes = self.id_to_bytes[token_id]
            if token_bytes is not None:
                chunks.append(token_bytes)
        return b"".join(chunks).decode("utf-8", errors="replace")

    def token_text(self, token_id: int) -> str:
        """用于检查词表：显示特殊 Token 或可读的字节片段。"""
        if token_id < self.BYTE_OFFSET:
            return self.SPECIAL_TOKENS[token_id]
        value = self.id_to_bytes[token_id]
        if value is None:
            return "<unknown>"
        return value.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        """保存完整 Merge Rules；模型推理不需要重新训练 Tokenizer。"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "byte_bpe_word_boundary_v1",
            "requested_vocab_size": self.requested_vocab_size,
            "max_training_words": self.max_training_words,
            "sampling_seed": self.sampling_seed,
            "special_tokens": list(self.SPECIAL_TOKENS),
            "merges": [[left.hex(), right.hex()] for left, right in self.merges],
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != "byte_bpe_word_boundary_v1":
            raise ValueError(f"不支持的 Tokenizer 格式：{payload.get('format')!r}")
        merges = [
            (bytes.fromhex(left), bytes.fromhex(right))
            for left, right in payload["merges"]
        ]
        return cls(
            merges,
            requested_vocab_size=payload.get("requested_vocab_size"),
            max_training_words=payload.get("max_training_words"),
            sampling_seed=payload.get("sampling_seed", 42),
        )
