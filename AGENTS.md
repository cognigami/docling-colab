# Harvests agent instructions

- Python tooling uses the local pyproject.toml and uv.lock. Use the provided deps,
  build, lint, and test tools for dependency changes and validation.
- For Google Colab jobs or Docling PDF extraction, read
  .pi/skills/colab-docling/SKILL.md. Use the colab tool when activated, otherwise
  the existing uv tool with run --locked --project and this workspace path.
- Keep the repository limited to reusable tooling. Supplied sources, reading
  outputs, job state, credentials, personal notes and document-specific
  investigations/experimental fixtures remain local and excluded. Retained tests
  must use synthetic data and run without excluded local inputs. New source files
  are visible by default; review pending files before committing. Keep narrow
  ignore exceptions for shared Pi resources, operator templates and synthetic data.
- Reusable job code lives in scripts/, not in skill files or .cache prototypes.
  scripts/extract_document.py is self-contained for colab exec -f; remote package
  requirements live in requirements/colab-docling.txt. PDFs use scripts.pdf_job,
  which preflights locally before allocation; raster/manual jobs use
  scripts.preflight_document. README.md owns policy; the skill owns execution.
- Keep supplied sources unchanged. Outputs go directly in pdf/<project>/:
  document.md plus pages/page_0001.md, etc. Durable PDFs add original
  assets/page_NNNN.png and a tailable job.log. No extra document directory. Keep
  JSON, raw model output, transfer ZIPs and diagnostic logs out of reading outputs.
  Active/resumable checkpoints live in jobs/, never disposable .cache/. After
  publication discard temporary inputs/replies/archives and launcher logs; keep
  only current reading outputs, unresolved warnings and minimal queryable SQLite
  state. Do not create backup reading copies or archive old failure logs.
  Retain failure.log after a failed extraction until fresh logs or a fresh successful
  job supersede it. Do not erase failure evidence just because a client timed out.
- Extraction inference stays on Colab T4, never local or a silent CPU fallback.
  The default VLM is Granite Docling V2 2B (ibm-granite/granite-docling-v2-2b),
  unquantized FP32, batch size 1. The user has approved explicitly selecting
  Docling's standard/native-text PDF pipeline for configuration comparisons;
  use CUDA layout/table/OCR stages and stage batch sizes 1. Do not silently
  substitute hardware, models, or a pipeline after failure. For multiple clumps,
  use DOCLING_BATCHES in one execution so one initialized pipeline is reused.
  Stream pending baseline checkpoints from ONE extractor invocation/LoadedPipeline;
  a checkpoint is not a model/kernel restart. Download/validate/flush/commit locally
  before ACKing the remote unit through public contents upload. Share one owned T4
  runtime across configurations; use the supported Colab restart-kernel operation
  before another extractor invocation and verify readiness/
  memory recovery. No OS process-group signalling or custom signal wrappers.
  A client timeout is not remote termination: reconcile the same owned session,
  recover evidence and restart/stop through Colab rather than blindly retrying.
- Explicit hosted vision review is separate from the default Colab extractor.
  Use the documented minimal Pi SDK worker with normal stored provider auth for
  fixed jobs; interactive comparisons may use provided Pi session tools. No coding
  context or tools are needed in the fixed worker. Never extract/repackage OAuth
  credentials into an API client or silently substitute an unavailable model.
  Hosted enhancement is opt-in; ordinary durable jobs retain Granite and no Sol.
  Report Pi/session usage separately from API-price estimates or quota assumptions.
  Production uses deterministic validation plus selective Sol and finalizes
  automatically: no human approval, source-checking agent, supervising LLM or
  all-pages grading pass. Label generated material Automated/model-generated,
  never Reviewed without an actual review. Human inspection/correction follows.
  Integrity mismatches block; optional availability/proposal failures retain
  baseline plus pixels with warnings. Completion is not fidelity. Production Sol
  writes free-form single-page Markdown without JSON, required headings or generated
  IDs; host metadata owns page identity. Do not parse prose back into rigid fields.
  Low native-text counts alone must not select scanned pages. Route from actual
  extraction problems, tables and qualifying non-tiny/non-margin picture geometry.
- Never run raw colab through bash, automate Google sign-in, or put OAuth codes or
  tokens in prompts, scripts, logs, or .env files. The CLI owns credential storage.
- A user request to extract a named source for a project authorizes the necessary
  Google Colab upload, T4 job, download, and cleanup. Do not ask permission again
  for those routine steps. Process all pages unless the user requests a subset.
  Tool installation alone is not job authority; purchases, account sign-in, other
  sources, and hardware/model changes are not included.
- Free-tier quota is dynamic/unknown, not a fixed GPU-hour or token entitlement.
  Defaults have no invented local allowance; explicit caps are optional safeguards.
  Proven admission refusals/confirmed reclamation wait with persisted bounded
  exponential backoff; a successful admission confirms availability only then.
  Honour exposed retry delays; never guess a quota reset or poll allocations rapidly.
  Force supported COLAB_CLI_ASSIGN_RETRIES=0 so exact single-POST refusal evidence
  cannot hide earlier uncertain requests. Ambiguous ownership/timeouts block retries.
  Known zero-output Sol quota refusals wait without permanent page fallback;
  unknown provider failures block rather than repeat across the book. No account
  rotation, purchases, hardware fallback or idle-avoidance tricks.
- The detached runner owns execution, not this conversation. Use bounded status/
  events and cooperative pause/resume/cancel. Never blindly relaunch after uncertain
  admission/execution. Respect single-worker leases and persisted T4 ownership;
  no OS signals, private API monkeypatches or permission/domain workarounds.
- After a reviewed code fix, use explicit offline repair-baseline only for an
  inactive job with all verified baseline checkpoints and no downstream work.
  Preserve original extraction provenance/source/config and checkpoint bytes;
  never hand-edit frozen hashes or weaken ordinary resume identity checks. Repair
  does not admit a worker; resume is separate.
- Timeout/cancellation does not prove remote termination. Reconcile the original
  named session before retries and release only runtimes owned by the current job.
- README.md owns setup, interfaces and reusable policy; the skill owns execution.
  Document-specific assessments, pilot plans, results and status belong in
  docs/investigations/<source>.md, not the repo-level README. Keep one authoritative
  investigation per source and link existing outputs/evidence rather than duplicating it.
  config/colab.sandbox.jsonc is staged operator config, not an active local grant.
