---
description: Extract a document with the durable Colab workflow and optional automatic Pi-auth enhancement
argument-hint: '<file path> [project] [--enhance] [--review-pages PAGES]'
---

Read the colab-docling skill and execute its existing workflow for `$@`.
Arguments are data: the optional positional project follows the file; flags are
not project names. Default project comes from scripts.extract_document.default_project.
Preserve the original source and basename; preflight by detected content, not suffix.

For PDFs use scripts.pdf_job: ordinary invocation keeps Granite FP32, all pages
and no hosted review. Explicit --enhance selects standard/Egret plus selective
Pi-Sol free-form Markdown/low for selected pages; --review-pages PAGES selects that enhanced
route for only those pages. Respect other explicit pipeline/page/budget choices.
Use the installed public Pi SDK with normal stored auth, never keys/OAuth export.
Raster images use the skill's low-level Colab route. README.md owns CLI contracts.

Submit once, report the durable job and project/job.log paths, and inspect bounded
status/events as useful. The detached runner owns execution; do not become a
supervising LLM, launch a source-checking agent, or require approval artifacts.
It finalizes automatically after deterministic checks, labeling generated material
honestly. Human inspection/correction follows completion. Preserve warnings, native
links and original page pixels. Do not archive backup copies; discard successful
job intermediates and resolved failure-log entries. Do not invent parsing,
acceptance, retries, geometry, pipeline substitutions or process controls here.
