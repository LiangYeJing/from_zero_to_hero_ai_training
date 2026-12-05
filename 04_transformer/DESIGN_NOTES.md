# Chapter 04 design notes

- The chapter consumes only the persisted JSONL envelope produced by Chapter 01.
- Tokenizer fitting is isolated from validation and test data.
- The tokenizer is a transparent word-boundary Byte-BPE teaching implementation, not a drop-in GPT-2/tiktoken replacement.
- Encoder and decoder are separate model paths because their attention visibility rules differ.
- Attention is implemented directly instead of using `nn.TransformerEncoder`.
- The Encoder uses a `[CLS]` representation; the GPT predicts the next token at every position.
- Both training paths share checkpoint and experiment-history conventions.
- Every epoch is saved, and the best model is selected using validation loss.
- Official test data is evaluated only after best-checkpoint selection.
- Source assets and Chapter 01 processed files are read-only inputs.
