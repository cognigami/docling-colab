# Docling on Google Colab

Extract PDFs and page images by using a Google Colab T4. Yes, this works on the 
free tier. Publish Markdown locally, with original-page PNGs for durable PDF jobs.
Keeps the source unchanged.

Python 3.12+ and uv are required. Local validation of the optional Pi worker also
requires Node.js 22.19+. Hosted review uses an authenticated Pi installation and
its public SDK; no API-key credentials are added. The detached PDF runner requires
macOS.

## Setup

```sh
uv sync --locked
uv run --locked colab version
```

The operator signs in with `uv run --locked colab sessions`. Keep authorization
codes and tokens out of agent conversations. No Drive mount or `colab auth` is
needed.

[config/colab.sandbox.jsonc](config/colab.sandbox.jsonc) is a Colab-tool
operator-config template, not an active permission grant. Replace both occurrences
of `/absolute/path/to/harvests` with the absolute path of your checkout before
installing an approved copy at
`~/.config/pi-extensions/sandbox/51-colab.jsonc`. `/reload` loads config changes.
Update both configured paths if the workspace moves. Project-local
`.pi/sandbox.jsonc` executable registrations are unsupported.

A user's request to extract a named source for a project authorizes the ordinary
upload, T4 execution, download, and cleanup. The agent must not request the same
permission again. Tool installation alone does not authorize a job or purchase.
The [skill](.pi/skills/colab-docling/SKILL.md) is the concise agent workflow.

## Project-local command

From the shell:

```sh
./extract example
./extract example another_project
./extract example --review-pages 1-3
./extract pdf/example.pdf
./extract "pdf/Example Document.pdf" another_project --enhance
```

A bare name (no slash or dot) is shorthand for `pdf/NAME.pdf`, project `NAME`,
with enhancement enabled. Thus `./extract example` expands to
`/pdf pdf/example.pdf example --enhance`. An optional project overrides
that name, and `--review-pages` retains its selected-page enhancement behavior.
Explicit file paths keep ordinary `/pdf` defaults: no hosted enhancement unless
requested. Existing reading outputs are never silently replaced.

Pi submits the detached job, prints its ID and log paths, and returns to the
shell. The runner continues extraction and enhancement; Pi does not wait for it
to finish. Keep the Mac logged in, awake, and online.

`./extract` forwards arguments to `pi --print "/pdf ..."`, preserving quoting and
loading this repository's project configuration. Relative paths resolve from the
repository, even when you invoke the script from another directory. Pi must
already be installed and authenticated, and the project must be trusted. The
wrapper never signs in or opens an interactive Pi interface. `./extract --help`
shows usage. To continue an existing job, use the durable runner's `resume JOB_DIR`
command—not a fresh submission. See [Running PDF jobs](docs/running-jobs.md) for
submission, status, controls, budgets, and recovery.

Inside an interactive Pi session, run `/reload` to load `.pi/prompts/pdf.md`, then:

```text
/pdf pdf/example.pdf
/pdf "pdf/Example Document.pdf" another_project
/pdf pdf/example.pdf enhanced_book --enhance
/pdf pdf/example.pdf enhanced_sample --review-pages 1-3
```

The optional second argument overrides the project; otherwise the project comes
from the original filename stem (lowercase, non-alphanumeric runs become
underscores). Quote paths with spaces. The command is an agent prompt that invokes
the existing workflow, not another executor or settings router.

PDFs use the durable runner. The ordinary `/pdf` command keeps Granite FP32,
all pages, and **no hosted review**. `--enhance` explicitly selects standard/Egret
plus selective Pi-Sol enhancement for the requested document; `--review-pages PAGES`
selects that route for only the named pages. Both finalize automatically, without
an approval file, supervising LLM, or per-job source-checking agent. Raster images
use the skill's single-image Colab workflow; the [pipeline guide](docs/pipeline.md)
covers its configuration and manual collection.

## Before running

- Source documents are uploaded to Google Colab. Hosted enhancement also sends
  selected page images to the model provider through Pi. Only process material
  you are allowed to send to those services.
- Extraction inference stays on Colab T4. The default VLM is Granite Docling V2 2B,
  unquantized FP32, batch 1. Hardware, models, precision, and pipelines are never
  silently substituted after failure.
- A client timeout does not prove remote termination. Reconcile the same owned
  session before retrying; release only runtimes owned by the job.
- Completion is not fidelity. Required pages must pass deterministic publication
  checks; human inspection and correction follow. Generated text and notes are
  labeled **Automated/model-generated**, not “Reviewed” without an actual review.
- Colab availability and provider quota are not guaranteed. Optional local runtime
  and token caps are safeguards, not provider balances. See
  [availability and waiting](docs/running-jobs.md#availability-aware-waiting-not-quota-prediction).

## Reading outputs

Sources stay unchanged. Content detection accepts PDFs/PNG/JPEG regardless of
filename; reserved Docling suffixes use a temporary byte-identical canonical-name
copy during conversion. For project `example`, outputs are directly:

```text
pdf/example/
  document.md
  pages/
    page_0001.md
    page_0002.md
    ...
  assets/              # durable PDF jobs; optional in low-level extraction
    page_0001.png
    ...
  job.log              # durable jobs: flushed human progress from job start
  failure.log          # material unresolved operational/fidelity issues
```

`document.md` is the assembled reading copy, with source-page markers. Individual
page files preserve each page's Markdown, including blank pages. They are content,
not debug artifacts. The combined copy is published only after all requested
pages succeed.

Apart from the durable runner's human `job.log`, no JSON, raw model output,
notebook, diagnostic log, or ZIP enters the reading tree. Active or resumable
artifacts and checkpoints live under `jobs/JOB_ID/`, not disposable `.cache/`.
After publication, intermediates are deleted; only minimal queryable SQLite state
and current reading outputs remain. Historical results stay untouched.
Publication never overwrites differing bytes. Keep unresolved failure evidence
until fresh logs or a fresh successful job supersede it.

## Guides

Run guide commands from the repository root. Each guide owns the detail for its
subject; this README is the entry point for setup, interfaces, and policy.

| Guide | What it covers |
| --- | --- |
| [Running PDF jobs](docs/running-jobs.md) | Direct CLI, controls, checkpoints, ownership, budgets, availability waits, validation, publication, and recovery |
| [Extraction pipeline](docs/pipeline.md) | Configuration choices, preflight, rendering, batches, kernel lifetime, table serialization, diagnostics, environment variables, and manual collection |
| [Model experiments](docs/experiments.md) | Crop comparisons, alternative-model trials, Pi quality comparisons, and standalone vision-worker usage |

## Repository contents

The tooling belongs here. Source documents, reading copies, credentials, and job
state stay local. The repository shares reusable code, offline tests, dependency
manifests, documentation, and Pi workflow files.

`.gitignore` excludes PDFs, collected material, reading outputs, job state, caches,
credentials, root-level notes, and document-specific investigations. Narrow
exceptions share the reviewed Pi workflow, operator template, and synthetic table
fixture. Tests must run without excluded local inputs; document-specific
experimental fixtures are not distributed. New source files are visible by
default. Check pending files before committing. Keep document-specific assessments,
pilot plans, results, and operational history in local-only `docs/investigations/`.

## Development

Use Pi's build, lint, and test tools via the Justfile. They sync/compile local
scripts and run Ruff/offline tests, without authentication or cloud execution.
