# Model experiments

Compare models on fixed inputs without changing the production extractor.
Run commands from the repository root. For setup and repository policy, start
with the [README](../README.md). Production enhancement belongs to
[Running PDF jobs](running-jobs.md); this guide covers separately requested
experiments and standalone worker calls.

## Colab crop comparisons

Experimental crop comparisons use:

```sh
uv run --locked python -m scripts.prepare_vision_trials --spec FIXTURE --output CACHE
```

Both `--spec` and `--output` are required; there is no document-specific default.
Supply a local JSON fixture specifying `source`, `source_sha256`, `render_scale`
and `regions` with `id`, `page`, `crop_px` and `egret_archive`. Source and diagnostic
paths are relative to the current working directory. Optional evaluation criteria
stay in that local fixture; no source-specific fixture or diagnostic archive is
distributed. Preparation is CPU-only and requires existing baseline diagnostics,
not an implicit download or model run. Its upload bundle contains only crops and
uncorrected drafts—not evaluation answers. `scripts/trial_vision_models.py` reuses one
explicitly selected model for the input queue on T4; raw replies/metrics/failures stay
in diagnostic scratch, not the published Markdown tree. Upload the `scripts` helper
package with the trial runner. Environment: `VISION_TRIAL_INPUTS` (prepared manifest),
`VISION_TRIAL_OUTPUT`, `VISION_TRIAL_MODEL`; optional bounded `VISION_TRIAL_TOKENS` and
`VISION_TRIAL_SECONDS`. The seconds setting is best effort where supported;
Gemma's binding has no matching per-region wall limit. Preserve completed responses
even if a later one fails.

These are explicitly quantized alternative-model trials, not a change to Granite
Docling's FP32 default. Candidate dependencies and observed versions are recorded per
configuration; MiniCPM's incompatible Transformers stack runs last in the disposable
remote VM. Use supported kernel restarts and memory checks between configurations;
no model daemon, custom signal controller or CPU/model fallback. An API that returns
no termination reason is marked for completion review rather than assumed complete.
See the [kernel lifetime policy](pipeline.md#one-runtime-clean-kernels-between-configurations)
and [diagnostics](pipeline.md#opt-in-diagnostics).

## Pi quality comparisons

Separately requested OpenAI quality comparisons use fresh bounded Pi sessions
through the existing auth connection, not an API-key runner. Keep source crops,
uncorrected drafts and the evaluation prompt fixed; withhold the grading fixture.
Record exact model, session protocol and usage, including harness/tool overhead.
Those token counts measure usage, not API charges or remaining subscription quota.
Only use models exposed by the configured auth provider; unavailable models stay
unavailable rather than being silently substituted. Do not extract/repackage OAuth
credentials or add a generic API bridge. This optional evaluation stage is separate
from the default Colab extractor.

## Standalone Pi worker

The minimal headless worker uses Pi's public SDK and normal stored OAuth directly,
with an isolated in-memory session, no tools/resources/repository prompt, inline
images, low thinking, and one bounded request. No token is exported or repackaged.
Point `SDK` at the installed Pi package's public `dist/index.js` entry (or install
that SDK through the operator's normal Pi setup); the Python project does not
vendor another Pi installation. Both text and JSON candidates use the same task
instructions in `scripts/vision_prompts.json`. JSON validation checks shape, not
source fidelity. Automatic publication labels generated material honestly and preserves
source pixels; it does not claim source review.

```sh
just pi-vision INPUTS_JSON NEW_OUTPUT_DIR SDK text low
just pi-vision INPUTS_JSON DIFFERENT_NEW_OUTPUT_DIR SDK json low
```

These recipes explicitly run hosted inference. Build/lint/test do not. Input hashes,
effective task prompt, raw completion, usage and format-validation status are kept
in the new output directory; existing output is never overwritten. A timeout uses
Pi's supported abort/dispose lifecycle, not OS signalling or an automatic retry.
Pi adds its short model/cwd metadata to the explicit task prompt; unexpected extra
context or tools fail the worker's configuration check. `just pi-vision-inspect
INPUTS_JSON NEW_OUTPUT_DIR SDK` checks this setup without submitting images or
running inference. Failed setup and partial responses remain separate evidence.

## Code map

- `scripts/prepare_vision_trials.py`: prepares fixed crop inputs from local fixtures and diagnostics.
- `scripts/trial_vision_models.py`: runs explicitly selected Colab model trials.
- `scripts/pi_vision_worker.mjs`: isolated, tool-free Pi-auth vision proposals.
- `scripts/vision_prompts.json`: shared transcription instructions for standalone text/JSON candidates.
