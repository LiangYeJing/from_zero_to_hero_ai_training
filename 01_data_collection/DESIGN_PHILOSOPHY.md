# Design Philosophy

The project follows two principles.

## 1. Minimalism

Build only what is genuinely necessary.

- Verify that a real requirement exists before implementing a feature.
- Search for mature existing solutions before building from scratch.
- Reuse libraries and open-source implementations when they satisfy the requirement.
- Avoid unnecessary dependencies, abstractions, configuration, and architectural layers.
- If removing a component causes no meaningful loss in functionality, correctness,
  maintainability, or required extensibility, reconsider whether it should exist.
- Prefer the simplest implementation that fully satisfies the real requirement.

Do not introduce technology merely for its own sake. Do not add architecture
merely to make the architecture look sophisticated.

## 2. Uniformity

Maintain consistent contracts, conventions, and collaboration mechanisms.

- Use consistent interfaces for components with genuinely shared responsibilities.
- Keep input/output contracts, execution semantics, error handling, and experiment
  records consistent.
- Reuse common implementations when their underlying behavior is genuinely the same.
- Preserve independent implementations when tasks or modalities require different behavior.
- Do not force unrelated components into an artificial common abstraction.

Uniformity does not mean making everything identical. It means enabling
different components to cooperate without erasing their essential differences.

## 3. Combined rule

Minimalism determines what should exist. Uniformity determines how those
components should work together.

**Reuse what already works. Build what is genuinely missing. Unify what should
be consistent. Preserve what must remain different. Remove what has no
meaningful purpose.**
