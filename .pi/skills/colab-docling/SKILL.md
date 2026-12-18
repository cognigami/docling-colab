---
name: colab-docling
description: Extract PDFs or page images on Colab T4; run durable PDF jobs with optional selective Pi-auth Sol enhancement and automatic Markdown/PNG publication.
---

# Extract documents

A request to extract a named source authorizes its necessary upload, T4 execution,
retrieval and cleanup. Do not ask again for routine steps. Ask about ambiguous
inputs, conflicting outputs or genuine blockers, not established job authority.
Purchases, sign-in, unrelated sources and model/hardware substitutions are excluded.

## Defaults and interfaces

- Keep originals unchanged; all pages unless a subset is requested.
- Default extractor: Colab T4, Granite Docling V2 2B, unquantized FP32, batch 1.
  An explicit standard pipeline uses CUDA layout/table/OCR stages, batch sizes 1.
  Egret is layout, not OCR. Never silently substitute a pipeline or model.
- PDFs use `scripts.pdf_job`; raster PNG/JPEG sources use the low-level route below.
  `/pdf FILE [PROJECT]` keeps Granite and no hosted review. Explicit `--enhance`
  selects standard/Egret plus automatic selective Sol; `--review-pages PAGES`
  selects that enhanced route for only those pages. Do not impose a five-page
  document limit: five is the durable baseline chunk limit, not job size.
- Use the provided uv/colab tools, never raw Colab through bash. Detailed CLI,
  output, validation, budgets and interruption contracts live in README.md.

## Durable PDF execution

1. Submit through the existing runner, which preflights before allocation:
   `uv run --locked python -m scripts.pdf_job start SOURCE --project PROJECT`.
   Match any explicitly requested pages/pipeline/layout/budget. For the enhanced
   route add `--pipeline standard --layout layout_egret_large --review auto
   --sdk PUBLIC_PI_DIST_INDEX_JS`. The SDK uses normal stored Pi auth; no API key,
   OAuth export, coding context, tools or supervising LLM. Use only the fixed
   available Sol model/low protocol, never an unavailable-model substitute.
2. Record the returned durable `jobs/JOB_ID` and `pdf/PROJECT/job.log` paths.
   Detached admission uses documented macOS launchd bootstrap; the runner owns
   execution after this conversation ends. `--foreground` is an explicit alternate
   admission mode, not a sandbox/permission workaround. If admission is denied or
   uncertain, report it; do not try privilege/domain/service-command fallbacks.
3. Inspect `status JOB_DIR` or bounded `events JOB_DIR --after ID --limit N`,
   optionally `--page N` / `--kind KIND`. Tail the project human log as needed.
   Do not continually poll, replay whole transcripts or launch a source-checking
   agent. Distinguish remote page progress from durable chunk checkpoints.
4. The coordinator streams required baseline chunks from ONE invocation with ONE
   loaded pipeline, downloading/validating/flushing/committing before each remote
   ACK. Checkpoints do not trigger reloads. It checks official kernel restart/memory
   recovery before a genuinely separate invocation and releases its T4 before
   host enhancement. It uses cheap logged routing rules, one-page Sol units,
   free-form Markdown without a JSON envelope/required headings/generated IDs,
   strict host receipts, optional-stage fallback and automatic finalization.
   Page identity comes from host metadata; never parse prose back into fields.
   Missing native text alone is not a reason to select a scanned page. Do not
   manually introduce approval artifacts, all-pages grading, Markdown fusion,
   speculative figure geometry or extra model calls.
5. Free-tier availability is dynamic; do not assume fixed GPU hours/reset times or
   convert worker tokens to subscription quota. Verified refusals/reclamation enter
   WAITING_FOR_COLAB or WAITING_FOR_SOL with persisted retry deadlines: provider
   delay if exposed, otherwise bounded exponential backoff. Successful admission
   is the observation that permits work, not proof of a full quota reset. Unknown
   allocation/request outcomes are blocked, never blindly retried. Do not rotate
   accounts, purchase compute, substitute hardware or simulate activity.
   `pause JOB_DIR` drains/checkpoints the current unit and releases resources.
   `resume JOB_DIR` verifies identities/checkpoints and honours an existing retry
   deadline. There are no default invented operator runtime/token caps; explicit
   caps and increases are safeguards only, not provider quota grants.
   `cancel JOB_DIR` is terminal and may stop the owned provider runtime. A failed/unknown remote attempt is
   not proof it never ran; never blindly resubmit or allocate around an unresolved
   owner. Use only official owned-session restart/stop, never OS signals.
6. Report actual terminal state and reading paths. Complete means deterministic
   required-page publication succeeded, not factual audit. Complete with warnings
   retains baseline/pixels where optional Sol failed or was rejected. Missing
   required baseline, integrity failures or uncertain cleanup are not complete.
   No human/agent approval gate: the user inspects and corrects output afterward.

Keep active/resumable jobs durable outside `.cache/`. Successful publication
removes temporary inputs/replies/archives and launcher logs, without backup reading
copies or archived failure logs. Keep minimal SQLite state/events and current
reading outputs, not obsolete generated copies. `job.log` is the flushed human
view; `failure.log` contains only unresolved issues. Explicit local `recover JOB_DIR`
can use verified saved legacy responses before disposal, without new calls; it is
not a blind inference retry. Detailed recovery eligibility lives in README.md. Generated text/notes are Automated/model-generated, not
Reviewed. Preserve source grammar, repeated lists/panels, native URLs and original
page renders. Do not invent chart numbers or infer connections from proximity.

## Low-level raster/manual extraction

1. Run `scripts.preflight_document SOURCE [--project PROJECT]` through uv locally.
   Use content detection, not filename suffix; preserve the basename on upload.
2. Create one uniquely named owned T4 using the colab tool, install
   `requirements/colab-docling.txt` once, and upload the unchanged source.
3. Execute `scripts/extract_document.py` with matching `DOCLING_*` settings.
   Use one invocation/initialized pipeline for same-configuration clumps. Before
   another invocation, collect useful results, officially restart that kernel and
   verify PID/readiness/context-consistent memory recovery with `colab_smoke.py`.
   Set explicit tool budgets allowing cleanup; CLI idle limits/page budgets are
   not hard remote deadlines. No custom signal/process supervisor is supported.
4. Download the temporary transfer ZIP and publish via `scripts.collect_extraction`.
   The collector handles Colab's direct-Markdown download issue, validates payloads
   and never overwrites differing bytes. Preserve useful raw diagnostics separately
   from reading output; use `.cache/` only for disposable experimental evidence.
5. Release only this job's owned runtime and confirm server absence. A client
   timeout does not stop inference: reconcile the original named session and
   recover its flushed run log through public download before cleanup when safe;
   never queue another kernel probe into uncertain execution or stop all sessions.

Low-level extraction has no checkpoint/resume controller. Retain failure evidence
and any completed pages; do not call partial extraction complete. Historical
approved pilot reproduction remains a separate legacy API, not a production gate.
Document-specific investigations belong in docs/investigations/, not this skill.
