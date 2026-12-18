# Running PDF jobs

Submit, control, and recover durable PDF jobs. Run commands from the repository
root. For setup and the `./extract` wrapper, start with the [README](../README.md).
For rendering, model configuration, and low-level extraction, see the
[pipeline guide](pipeline.md).

## Submit a job

The macOS runner continues the PDF job after the agent exits. Keep the Mac logged
in, awake, and online, and store jobs on durable local disk. Logout, sleep, or host
failure does not cancel remote work.

Ordinary durable jobs use Granite FP32/batch 1 with **no hosted enhancement**.
The explicit enhanced route uses standard/Egret as a native/OCR carrier and Pi-Sol
free-form Markdown/low for selected pages. In the shell wrapper, a bare name
enables this route; explicit file paths keep ordinary defaults unless you select
`--enhance` or `--review-pages`.

Neither route requires approvals, a source-checking agent, a supervising LLM, or an
all-pages grading pass. Human inspection and correction follow. Completion is not
fidelity.

```sh
# Ordinary Granite, all pages, original-page PNGs, no hosted model request.
uv run --locked python -m scripts.pdf_job start pdf/example.pdf --project example

# Explicit enhanced route. SDK is the installed Pi public dist/index.js path.
uv run --locked python -m scripts.pdf_job start pdf/example.pdf --project enhanced \
  --pipeline standard --layout layout_egret_large --review auto --sdk "$SDK"

uv run --locked python -m scripts.pdf_job status jobs/JOB_ID
uv run --locked python -m scripts.pdf_job events jobs/JOB_ID --after 0 --limit 50
uv run --locked python -m scripts.pdf_job events jobs/JOB_ID --page 7 --limit 20
uv run --locked python -m scripts.pdf_job pause jobs/JOB_ID
uv run --locked python -m scripts.pdf_job resume jobs/JOB_ID
uv run --locked python -m scripts.pdf_job cancel jobs/JOB_ID
```

`start` prints the durable job directory and project/log paths before admission.
The output project must be fresh. `--pages` selects a subset; `--review all|none`
overrides automatic selection, and `--force-review` / `--skip-review` take disjoint
page selections when review is enabled. `--chunk-size` is 1–5 (default 5).
`--jobs-root` defaults to dedicated project-local **`jobs/`**, never `.cache/`.
While active/paused/failed, inputs, raw replies, receipts, diagnostics and immutable
checkpoints support explicit resume. After successful publication (including with
warnings), generated intermediates are discarded. The SQLite state/events remain
queryable, with `intermediates_discarded: true`; discarded checkpoints are not
reusable. No backup reading copies, old failure-log copies or duplicate archives
are retained. Sources and current deliverables are not cleanup targets.

## Ownership, interruption and budgets

Detached admission uses one unique job-owned launchd plist and documented
`launchctl bootstrap gui/UID PLIST`. There is no manager-output parsing, privilege
fallback, custom signal supervisor, process termination, or automatic process respawn.
`--foreground` on start/resume runs the same coordinator directly; `run JOB_DIR`
is the worker entry point. A bootstrap error is uncertain admission, not permission
to blindly resubmit. Inspect the job database/lease/events first.

A nonblocking worker lease prevents duplicate worker effects. One managed T4 lease
also checks persisted ownership in other jobs: a crashed worker's VM is not forgotten
when its OS lease disappears. Only the owning job reconciles that runtime; other
jobs queue. All pending baseline batches share **one extractor invocation and one
loaded pipeline**. A five-page checkpoint does not restart the kernel or reload
the model. Each batch seals both ZIPs; the host downloads, validates and flushes its
artifacts, commits SQLite, then ACKs through the public contents upload API.
Only then may that remote batch be discarded and the next begin. Contents upload
can expose an empty/partial ACK before its bytes are complete. The reader retries
JSON decoding within the original fixed 120-second deadline; file existence is not
an upload-completion signal. Duplicate fields, invalid schemas/actions and filesystem
errors still fail closed. Missing/persistently malformed ACKs time out without
starting the next batch or extending the deadline.
Before a genuinely separate extractor invocation/configuration, the backend still
uses official restart plus PID/memory recovery checks. A reclaimed VM is replaced
only after ownership reconciliation; already committed units are not extracted again.
The T4 is stopped and server absence confirmed **before** host enhancement begins.

Pause drains/checkpoints the current unit and releases resources. Resume verifies
source, recipe, executable/SDK identity and every reused checkpoint. Interrupted
attempts become UNKNOWN; missing required baseline chunks can run again only after
owned-runtime reconciliation. Verified provider unavailability can resume automatically
after its retry deadline; ambiguous allocation outcomes still require resolution.
Lost optional Sol requests are not automatically resubmitted. Cancel may stop an
active owned T4 through the provider; it is distinct from failure and is terminal.
Inactive pause/cancel either finish locally or admit an owned-resource cleanup
worker, never new inference. Completed/cancelled jobs are no-ops on later controls;
completed reading copies and subsequent human corrections are not regenerated.

### Offline baseline repair

After a reviewed code fix, `repair-baseline JOB_DIR` is an explicit **offline**
recipe adoption for inactive baseline-only jobs, followed separately by `resume`.
It verifies unchanged source, repository/Python and bound executable/SDK identity,
complete page-ordered baseline checkpoints and every saved artifact hash. Owned
runtimes, live claims, incomplete/corrupt baselines, downstream attempts/checkpoints,
publication/disposal and terminal cancellation reject repair. Only the recipe binding
is advanced; source/config/caps and checkpoint bytes stay unchanged. The original
extraction fingerprint is retained as `baseline_recipe_fingerprint`, with one SQLite
repair event recording the transition. This is not an ignore-integrity flag, does
not start inference, and does not relabel an UNKNOWN transport exit as success.
Ordinary resume remains strict. A fully saved baseline resumes host preparation
and optional Sol without a fresh T4 extraction.

### Local safeguards

Colab Free does not promise a fixed GPU-hour allowance. Limits are dynamic and
unpublished; hardware availability varies. A stated maximum VM lifetime is not an
allocation entitlement. See the [official resource-limit
FAQ](https://research.google.com/colaboratory/faq.html#usage-limits).

Job-level runtime and token caps are unset by default. `--max-runtime-minutes`
and `--max-total-tokens` are optional local safeguards. They limit this job; they
do not measure provider quota. Explicit runtime caps reserve 90 seconds for
supported cleanup.

A separate 20-minute lack-of-real-progress watchdog stops a stalled owned runtime;
local heartbeat logs do not count as progress. The per-page 600-second budget remains
best effort. No safeguard is a hard remote deadline: CLI setup/stop calls can stall.
`--extra-runtime-minutes` / `--extra-tokens` can only raise a configured local cap;
they cannot restore provider quota and are rejected when no matching cap exists.

## Availability-aware waiting, not quota prediction

Successful admission confirms that work can proceed **at that moment**. Remaining
quota and future runtime lifetime stay unknown. A verified refusal or confirmed
reclamation enters `WAITING_FOR_COLAB`; a definitive zero-output Sol
admission refusal enters `WAITING_FOR_SOL`. Locally committed work stays resumable,
no GPU is held while waiting, and a quota refusal is not checkpointed as a permanent
baseline fallback. Source/runtime identity is checked again before continuing.

The runner honours an explicit provider retry delay. Otherwise it waits
15 minutes, 30 minutes, 1 hour, 2 hours, then at most 4 hours, with small jitter.
This is **when we next ask**, not when quota resets.

The deadline, attempt counter, and reason live in SQLite; process restart plus
explicit resume preserves them. The existing detached worker waits locally and
can pause/cancel promptly without polling the provider. If the Mac logs out or the
worker dies, it still needs explicit resume; this is not a boot-time cloud scheduler.
Admission success resets backoff. Completed work that needs no more Colab allocation
skips an obsolete Colab wait. Status exposes `resource_waits`, `next_attempt_at` and
`provider_quota_remaining: null` rather than a fictitious free-tier meter.

The pinned CLI normally retries uncertain assignment POSTs internally. The runner
uses its supported `COLAB_CLI_ASSIGN_RETRIES=0` setting so its exact explicit
precondition-refusal response can prove no assignment was made. That narrow case
can safely clear pending ownership and wait. Timeouts, generic capacity hints and
unbound/ambiguous allocation outcomes remain **BLOCKED**, not automatically retried;
an empty server listing alone is not an ownership proof. No account rotation,
paid allocation, hardware fallback, idle-avoidance tricks or private API patches.
The same named owned runtime is reconciled before any replacement.

For Sol, the installed SDK drops structured reset metadata. Only narrowly verified
SDK admission-limit errors with no generated output are automatically retryable;
we do not guess reset times from approximate friendly prose. Unrecognized provider
failures or uncertain request outcomes block after one affected request instead of
repeating it over the whole book. Completed, saved responses interrupted before
checkpoint commit can be reused without another model call; unknown requests are
never automatically repeated.

Sol runs one page per request (8192 output-token cap, 300-second supported SDK
abort/dispose timer), with no tools, repository context, API-key bridge or automatic
retry of uncertain requests. Accounting reserves a 50,000-token proxy per request,
replacing it with SDK-reported usage when known; unknown requests retain the reserve.
Known unsubmitted/rejected requests release an unmeasured proxy. These proxies only
restrict admission when an explicit local token cap is configured. Status
`admission_proxy_tokens` is **not** a bill, subscription-quota estimate or total
engineering/session cost. Required baseline failures prevent completion; exhausted
optional-review budget retains baseline plus pixels and publishes warnings.

## Selection, validation and publication

Deterministic rules select pages with tables, qualifying picture geometry,
replacement characters, long character repetitions, and very short drafts. Lack
of native PDF text or missing structure alone does **not** select a page: clean
OCR can skip Sol.
Picture routing ignores regions below 2% of page area and modest artwork centred
in the outer top/bottom 20%; figures occupying at least 25% always qualify. This
is a coarse cost-control heuristic, not semantic proof that a picture is decorative;
force/skip overrides remain available and selection recall is not yet qualified.
Exactly uniform source views skip automatic review unless forced/all; this is not
a general blank-page classifier. Selection reasons are logged; no per-page
selector LLM or confidence-only gate is used. Visual-heavy books may still select
most pages. Selection recall and full-book throughput remain unqualified; entirely
blank extraction chunks retain the low-level extractor's existing rejection rather
than fabricated success.

The host binds source/baseline/draft/PNG bytes and strict worker receipts. Production
uses one page per response: Sol writes natural Markdown without a JSON envelope,
required headings, generated IDs or field schema. The host gets page identity from
its own manifest and treats the whole response as model-generated content; it does
not parse prose back into fields or infer uncertainty flags from headings. Model
uncertainty statements remain inline; `failure.log` cannot claim to enumerate them
from free-form prose. Separating source, interpretation, and uncertainty is a
content instruction, not a template.

Hash, source, model, receipt, or ownership mismatches block the job. A bound but
invalid optional proposal or newly introduced URL is rejected with a warning,
retaining baseline and pixels. There is no corrective model retry. Tables retain
baseline structure with generated notes alongside. Native baseline HTTP(S) links
are preserved separately and never fetched. URL-valued Markdown labels and
destinations are detected separately, with balanced delimiters and standard
punctuation escapes (such as `\\_`) interpreted without rewriting baseline bytes
or guessing source targets. This remains literal baseline-link preservation, not
verification against PDF annotations.
Original pixels stay authoritative; generated text/notes are labeled
**Automated/model-generated**, never “Reviewed” unless actually reviewed.

The collector validates complete page/image coverage, PNG decoding, exact combined/
page bodies and controlled image links (`../assets/` per page; `assets/` combined),
then publishes without overwriting differing bytes. Final reading outputs contain
only combined/per-page Markdown, original-page PNGs, `job.log` and material
`failure.log` warnings. Only current unresolved warnings remain in `failure.log`;
resolved entries are removed without backup copies. For the directory layout, see
[Reading outputs](../README.md#reading-outputs). The legacy explicitly approved
`review_document.assemble` API remains for historical pilot reproduction, not as a
production approval gate.

### Legacy result recovery

Explicit `recover JOB_DIR` can locally recover previously saved legacy JSON results
before their intermediates have been discarded. It requires verified checkpoint
hashes, a normal assistant stop, source/model/input binding, exact fields/types and
a single complete page record missing only the outer `]}`. Only those delimiters
may be completed in memory; no text/values are invented or new calls made. Current
reading files are replaced only if they match the previous publication or exact new
bytes; unexpected human edits block replacement. Successful recovery replaces stale
format warnings with genuine remaining uncertainties and discards intermediates,
without preserving an old reading copy. This is an explicit repair, not automatic
JSON patching or an inference retry.

## Status and logs

SQLite owns status, attempts, checkpoints and rich events. `job.log` is its derived,
flushed/fsynced, tailable human view, with remote page progress distinguished from
durable chunk checkpoints. `status` reports stage/page counts, owned runtime and
budget accounting; `events` is bounded to 200 entries and filterable by kind/page.
Optional failures, selection reasons, usage, artifact pointers and safe error frame
locations are queryable without replaying a transcript. Final lines are **Complete**,
**Complete with warnings**, or a clear failed/incomplete/paused/cancelled state.
Offline tests check deterministic behavior, not live cloud services. Report actual
job results separately. Passing tests are not a successful extraction.

## Code map

- `scripts/pdf_job.py`: durable PDF coordinator and submit/control/query CLI.
- `scripts/pdf_job_store.py`: authoritative SQLite state/events and derived human log.
- `scripts/pdf_job_colab.py`: one-invocation checkpoint streaming, owned T4 and reconciliation.
- `scripts/pdf_job_retry.py`: durable availability waits and bounded backoff, not a quota oracle.
- `scripts/pdf_job_launchd.py`: macOS detached admission through documented bootstrap.
- `scripts/pdf_job_runtime.py`: command progress, cooperative budgets and page routing.
- `scripts/review_document.py`: CPU whole-page preparation and automatic illustrated assembly.
- `scripts/pi_vision_worker.mjs`: isolated, tool-free Pi-auth vision proposals; standalone usage is in [Model experiments](experiments.md#standalone-pi-worker).
