# Local-only validation: never authenticate or allocate a Colab runtime.
build:
    uv sync --locked
    uv run --locked python -m compileall -q scripts
    uv run --locked colab version
    node --check scripts/pi_vision_worker.mjs
    bash -n extract

lint *paths=".":
    uv run --locked ruff format -- {{paths}}
    uv run --locked ruff check -- {{paths}}

test path="tests":
    uv run --locked python -m unittest discover -s {{path}} -v
    just test-pi

test-pi:
    node --test tests/test_pi_vision_worker.mjs

# SDK/session diagnostics only: no model inference or image submission.
pi-vision-inspect inputs output sdk:
    node scripts/pi_vision_worker.mjs --inputs {{quote(inputs)}} --output {{quote(output)}} --sdk {{quote(sdk)}} --prompts scripts/vision_prompts.json --format text --thinking low --inspect-only

# Explicit hosted inference; never called by build, lint or test.
pi-vision inputs output sdk format="markdown" thinking="low":
    node scripts/pi_vision_worker.mjs --inputs {{quote(inputs)}} --output {{quote(output)}} --sdk {{quote(sdk)}} --prompts scripts/vision_prompts.json --format {{quote(format)}} --thinking {{quote(thinking)}}
