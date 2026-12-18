# Extraction pipeline

Choose and configure the extractor, manage its model lifetime, and collect
low-level results. Run commands from the repository root. For setup and the
`./extract` wrapper, start with the [README](../README.md); for checkpointed PDF
execution, use [Running PDF jobs](running-jobs.md).

## Choosing a configuration

Native prose, dense tables, and scanned charts make different demands. Choose a
configuration for the source and deliverable, then check representative content
against the original. There is no verified universal PDF recipe.

The command extracts with an explicit configuration (Granite by default); it does
not investigate, select, or fuse model paths automatically. Document-specific
assessments and results stay local, as described in the
[repository policy](../README.md#repository-contents).

| Source / goal | Option to evaluate | Important qualification |
| --- | --- | --- |
| Readable native prose | Standard/native-text with Egret layout | Check reading order and missing sections, not just character availability |
| Tables | Accurate TableFormer/native-cell matching, or Granite | Check record/field associations, spans and fragmentation |
| Raster text / mixed pages | Explicit OCR configuration or Granite | Check OCR segmentation and column associations; native presence alone does not prove all content is available |
| Charts, diagrams, embedded slides | Retain original page pixels; optionally request selective Pi-auth enhancement alongside native/OCR text | Automatic notes are model-generated, not reviewed; tiny numerical detail may remain uncertain |

Native reading, geometry checks, serializers, collector safeguards, diagnostic
capture and runtime ownership are reusable regardless of the selected model path.
Prefer supported configurations before custom reconstruction. Do not repair
source wording, merge ambiguous records, or silently switch models after failure.
The low-level extractor remains Markdown-only by default. Durable PDF jobs add
linked original-page PNGs through the collector's strict asset contract, even when
hosted review is disabled. Individual figure cropping/association is not implemented.
Completion means required pages passed deterministic publication checks. It does
not mean an agent or human audited their factual accuracy.

## Preflight and rendering policy

Before allocating Colab, run:

```sh
uv run --locked python -m scripts.preflight_document \
  pdf/example.pdf --project example
```

Preflight checks the source on the CPU before you allocate a GPU. It prints the
selected settings and page metadata as JSON, writes no output files, and rejects
occupied content destinations. The runner repeats these checks on the uploaded
source before loading the model.

- PDFs: inspect each selected page's size, declared rotation, and native character
  count. Render at scale 2 (144 DPI), letting the backend honor rotation. Native
  text presence does not switch models, enable a separate OCR pipeline, or prove
  whether a page was scanned.
- Images: inspect DPI and EXIF orientation. Select scale `max(DPI_x, DPI_y) / 72`
  rather than always 1, avoiding DPI-driven downsampling. Equal DPI axes preserve
  the oriented source pixel dimensions; unequal axes preserve the metadata's
  physical aspect ratio and upsample the other axis. Missing/placeholder DPI uses
  72, matching the pinned backend. Original inputs are never rewritten.
- Tasks: default to complete-page `<doclang>`. Only an explicit content request
  should select a filter, using `--tasks` locally and matching `DOCLING_TASKS`
  remotely. Supported names are `ocr`, `layout`, `table`, `picture`, `detailed`,
  `formula`, and `code`; e.g. `table,layout` or `detailed`. These are task selectors,
  not free-form instructions or accuracy modes. Do not discard prose merely
  because a page contains a table. `detailed` adds generated picture descriptions,
  not a verified diagram graph. No semantic classifier or automatic task router
  is implemented.

The image policy changes actual inference rendering, not just a metadata report.
PDFs keep the established baseline; no quality gain is assumed from inspection.
Local dependencies cover CPU parsing and serializer tests, not Torch or model weights.

## Explicit standard-PDF configuration

The default is the Granite VLM. Docling's standard PDF pipeline is selected explicitly:

```sh
uv run --locked python -m scripts.preflight_document \
  pdf/example.pdf --project example_standard \
  --pages 8 --pipeline standard
```

Use matching `DOCLING_PIPELINE=standard` remotely. It uses native PDF cells,
Heron layout (Transformers/FP32), accurate TableFormer with cell matching, and
RapidOCR's torch/CUDA English recognizer in PDF-aware layout-region mode. OCR
prefers useful native text but can fill missing/scanned regions; a character count
alone does not determine OCR or prove the text layer is sound. All three stage
batches and maximum pages in flight are 1. This is one initialized multi-model
pipeline, not a different Granite prompt or a CPU fallback. Current remote
requirements already include the standard dependencies. No automatic retry in a
different pipeline is allowed. An explicit `--layout layout_egret_large` (matching
`DOCLING_LAYOUT=layout_egret_large`) selects Docling's supported higher-accuracy
layout alternative; Heron remains the default. Layout selection is standard-only.

The standard option currently accepts PDFs only and rejects DocLang task filters.
Its preflight reports stage scales separately: layout 1, TableFormer 2, OCR 3;
there is no single VLM-like inference scale or model prompt. Its page budget uses
Docling's per-conversion timeout, excluding pipeline initialization. Timeout does
not prove background workers stopped; reconcile the owned runtime before retrying.

Standard Markdown includes recognized text nested beneath pictures, without
inventing picture descriptions or arrow relationships. VLM serialization defaults
are unchanged. Picture descriptions/classification and other optional enrichment
models remain disabled. English OCR is an explicit initial setting, not a promise
of universal multilingual recognition.

Table detection, table-cell structure, OCR and serialization are separate stages.
A table-structure model needs detected table regions; native words alone do not
supply record associations. Tables are not a mandatory presentation format:
grouped headings/paragraphs are acceptable when complete content and correct
record/field associations survive. Neither table-looking Markdown nor readable
prose alone proves fidelity. Select model paths explicitly; do not splice outputs
or infer missing associations without source-grounded evidence.

## Table serialization

When no recognized cell has `column_header=True`, the Markdown serializer adds a
neutral empty header in a render-only table copy and keeps every original row as
body data. It never invents column names or modifies the recognized document.
Tables with any declared column headers delegate unchanged to Docling. Row-header
flags are distinct. Escaping, captions, and existing span behavior remain upstream.
CPU-only regression tests cover row retention, nonmutation, captions and escaping.

This changes serialization, not recognition. Wrong model flags remain wrong.
The page-at-a-time VLM path does not resolve table or graphic continuations;
combined Markdown preserves page boundaries rather than reconstructing them.

## Batched execution and model lifetime

Process named clumps with one pipeline configuration in a single runner invocation:

```sh
uv run --locked python -m scripts.preflight_document \
  pdf/example.pdf --project example \
  --batches 'early=6-8;charts=330-332;diagrams=222,440'
```

Set matching `DOCLING_BATCHES` remotely and omit `DOCLING_PAGES`. Each label writes
an independent `pdf/<project>_<label>/` document/page set and transfer ZIP. Every
selection and destination is checked before initialization; overlapping pages or
labels are rejected. Existing results are never overwritten.

The batch driver keeps one `LoadedPipeline` across all clumps and initializes its
converter once. It rejects configuration changes (format/rendering/tasks/layout/budget)
rather than loading another model. An execution failure stops later batches and
makes that pipeline holder unusable; completed batches and failure diagnostics
remain available. There is no automatic resume or retry.

### One runtime, clean kernels between configurations

Use one owned T4 runtime for the job, sharing installed packages, source/output
files and downloaded model artifacts. Execute `scripts/extract_document.py` once
per configuration, with all its named batches in that invocation. Before another
extractor invocation—even for the same model—use the supported CLI operation:

```text
colab restart-kernel -s NAME
```

Invoke it through the provided Colab tool. It restarts the Python kernel, not the
allocated VM. Do not confuse the notebook/session name with a fresh kernel or
assume returning from Python released model memory. No custom signal supervisor,
OS process-group signalling, cache flushing, or model/precision fallback is used.

For configuration handoffs, record a baseline with `scripts/colab_smoke.py` after
installation and before the first extraction. After restarting, verify readiness
and run it again: it reports the kernel PID, global CUDA free/total bytes and
PyTorch allocated/reserved bytes. This diagnostic initializes a CUDA context but
loads no extraction model. Compare with the context-consistent baseline before
loading another configuration; it is not a guarantee that any configuration fits VRAM.
Collect completed content/diagnostics before the restart, and release the owned
runtime after the whole job.

A client timeout or disconnection does **not** cancel remote inference. The CLI's
`exec --timeout` is an idle-output timeout, not a remote execution deadline; page
budgets are best effort. If execution is uncertain, reconcile the original session
and recover its flushed run log before restarting the kernel or stopping the owned
runtime. If readiness or termination cannot be confirmed, do not load the next
model or start a replacement job.

The low-level extractor has no watchdog or resume controller. The durable runner
adds cooperative provider-stop monitoring, checkpointed resume, and retries of
verified resource admission refusals. It does not blindly retry uncertain
inference or guarantee a hard remote deadline. Full-book throughput and free-tier
availability are not guaranteed. See [job ownership and interruption](running-jobs.md#ownership-interruption-and-budgets).

## Opt-in diagnostics

For a bounded investigation, set `DOCLING_DIAGNOSTICS=1`. The runner reports a
separate hidden `.<project>-diagnostics.zip` containing recognized page JSON,
stage predictions, available parsed native cells/raw DocLang, and the run log,
on success or failure. Some pipeline results release the parsed native page before
returning; layout-cluster cells and their geometry remain in the predictions.
Download the archive into `.cache/`, not the reading directory. Inspect geometry
and relationships without rerunning inference just to change the export.
Retain unresolved diagnostic evidence until fresh useful evidence supersedes it.
Low-level extraction publishes Markdown only unless illustration is requested;
existing diagnostic ZIPs are never overwritten. Diagnostics preserve evidence.
They do not repair or establish associations.

## Runner options and limits

Set `DOCLING_INPUT` for `colab exec -f scripts/extract_document.py`, using the
[clean-kernel policy](#one-runtime-clean-kernels-between-configurations).
Preserve the original source basename on upload. Optional environment values:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DOCLING_PROJECT` | Normalized source stem | Explicit project override |
| `DOCLING_OUTPUT_ROOT` | `/content/pdf` | Remote output root |
| `DOCLING_PAGES` | `all` | Single-job pages/ranges; do not combine non-default pages with batches |
| `DOCLING_BATCHES` | Unset | Named clumps: `early=6-8;charts=330-332`; one converter across labels |
| `DOCLING_STREAM` | `0` | Durable runner: emit each sealed batch and wait for its host checkpoint ACK; requires batches |
| `DOCLING_PAGE_SECONDS` | `600` | Best-effort generation budget per page, 1–3600 seconds |
| `DOCLING_TASKS` | `full` | VLM complete page, or supported task names; standard requires full |
| `DOCLING_PIPELINE` | `vlm` | Explicit `vlm` or `standard` (PDF only) |
| `DOCLING_DIAGNOSTICS` | `0` | Opt in with `1` to separate structured diagnostic evidence |
| `DOCLING_LAYOUT` | Heron in standard; none in VLM | Explicit standard-only layout preset: `layout_heron_default` or `layout_egret_large` |

Always T4. The default VLM uses Granite Docling V2 2B, unquantized FP32, batch 1.
Do not lower precision, change models or substitute hardware implicitly.
Each job keeps one initialized pipeline resident across sequential pages; the
standard option has separate layout/table/OCR models. Rendering follows the
pipeline-specific policy above.

Docling, docling-core, and Transformers are pinned remotely. The remaining
transitive dependencies and model downloads are not locked by uv.lock. An
individual model operation may overrun the budget.

Check content, associations, reading order, hyperlinks, and pictures against the
source. Page-wise conversion can affect cross-page tables and narrative
continuations; Markdown is not an explicit graph of arrows. Do not silently
reconstruct missing content. An exporter cannot recover what recognition missed.

## Manual collection and failure evidence

For the shared output layout, see [Reading outputs](../README.md#reading-outputs).
The runner briefly uses a remote transfer ZIP because Colab's contents API can
reinterpret direct Markdown downloads as notebook JSON. Download to scratch and
collect it using:

```sh
uv run --locked python -m scripts.collect_extraction \
  --archive .cache/example_transfer.zip --project example
```

The collector checks UTF-8, page markers, ZIP paths/member types, and existing
bytes. It can add missing page files to an identical existing combined document;
it never overwrites differing content. Importing an old archive does not clear
failure logs. Low-level scratch transfers may be removed after successful collection;
keep checkpoint artifacts while a job is active or resumable. Successful durable
jobs remove temporary inputs, replies, transfer/diagnostic ZIPs and launcher logs
automatically; they do not archive previous copies.

On failure, the runner saves `failure.log` and any completed page Markdown.
Fresh failure logs replace the old failure log; a successful fresh job supersedes
it. If a client disconnects/times out, recover the remote temporary run log before
stopping the job; client timeout does not stop remote inference. Keep prior logs
until a replacement is safely downloaded. The low-level extractor has no resume
controller; durable PDF jobs use the [checkpointed workflow](running-jobs.md).

## Code map

- `scripts/preflight_document.py`: local input checks and selected rendering/tasks.
- `scripts/extract_document.py`: shared preflight and self-contained remote extraction.
- `scripts/collect_extraction.py`: transactional Markdown/optional source-page PNG publication.
- `scripts/colab_smoke.py`: basic Python/CUDA diagnostic.
- `requirements/colab-docling.txt`: remote dependencies, separate from local uv.lock.
