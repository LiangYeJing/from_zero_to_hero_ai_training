# Architecture — Minimal, Schema-First Data Pipeline

## Scope

The project starts after a dataset is available locally. It does not manage
downloads, cloud drives, provider accounts, credentials, or data distribution.
Users may obtain data from any channel (Hugging Face, ModelScope, Baidu Netdisk,
Google Drive, an enterprise system, or elsewhere), then point the pipeline at
the local files.

The pipeline's job is to understand the data structure, inspect representative
records, extract task-relevant fields, transform and validate them, and save
the resulting dataset.

## Minimal dependency inversion

Dependency inversion is retained only at boundaries where implementations
genuinely vary:

- A dataset-handle contract describes how splits and records are exposed.
- Extractor, Transformer, Validator, and Storage contracts describe processing
  and persistence behavior.
- The application/orchestrator depends on these contracts, not on concrete
  processing classes.
- Concrete local readers and modality-specific processing implementations
  depend on the contracts.

There is deliberately no provider registry, cloud-source port, credential
port, downloader abstraction, or provider-specific branch in Core.

## Workflow

```text
Local dataset files
       |
       v
Local reader / Dataset Handle
       |
       v
Schema + raw examples preview
       |
       v
Dataset-specific Extractor
       |
       v
Composable Transformers
       |
       v
Validators
       |
       v
Shared Storage
```

## Schema-first rule

Always inspect before writing extraction/cleaning logic. The preview should
show schema/features, split names and sizes, runtime types, nested structures,
and at least two real examples per split. Inspection is observational: it
must not mutate or clean the source data.

A dataset-specific Extractor maps the observed raw structure into the stable
`DatasetEnvelope` contract. Different datasets and modalities may have
different payloads. Shared Transformers and Validators can then be reused
where their semantics genuinely match.

## Dependency direction

```text
Application orchestration
          |
          v
Core contracts / Ports
       ^        ^
       |        |
 Local readers  Extractors / Transformers / Validators / Storage
```

Concrete implementations are injected from the outside. Core does not import
Pandas, Pillow, Hugging Face, ModelScope, Google APIs, or company SDKs.
A custom file reader can implement the local Dataset Handle contract without
changing Preview or processing orchestration.

## Design rule

Abstract stable behavior, not hypothetical vendors. Add an abstraction only
when there are multiple real implementations or a clear extension requirement.
Prefer the smallest interface that lets the next stage proceed.
