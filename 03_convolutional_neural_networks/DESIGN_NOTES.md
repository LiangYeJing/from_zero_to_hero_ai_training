# Design notes

- Core training code depends on the Chapter 01 persisted data contract, not its implementation.
- The image adapter resolves relative `asset_ref` values and rejects absolute paths/path traversal.
- Dataset transforms are training-time behavior; they do not rewrite source images.
- Validation is stratified from official train; official test is held out until the end.
- LeNet and SmallCNN share one training engine and artifact contract.
- Every epoch is immutable and saved with optimizer and RNG state.
- Every run stores input-data fingerprints and its full experiment configuration.
