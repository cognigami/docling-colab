"""Inspect a document locally and choose supported extraction/rendering options."""

import argparse
import json
from pathlib import Path

from scripts.extract_document import (
    SUPPORTED_LAYOUTS,
    check_new_output,
    default_project,
    inspect_source,
    parse_batches,
    plan_batches,
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--project")
    parser.add_argument("--output-root", type=Path, default=Path("pdf"))
    parser.add_argument("--pages", default="all")
    parser.add_argument("--batches", help="Named clumps, e.g. early=6-8;charts=330-332")
    parser.add_argument("--pipeline", choices=("vlm", "standard"), default="vlm")
    parser.add_argument("--layout", choices=SUPPORTED_LAYOUTS)
    parser.add_argument(
        "--tasks",
        default="full",
        help="full or comma-separated supported DocLang tasks",
    )
    args = parser.parse_args(argv)
    try:
        project = default_project(args.source) if args.project is None else args.project
        if args.batches is not None:
            if args.pages != "all":
                raise ValueError("Choose --batches or --pages, not both")
            planned = plan_batches(
                args.source,
                args.output_root,
                project,
                parse_batches(args.batches),
                tasks=args.tasks,
                pipeline=args.pipeline,
                layout=args.layout,
            )
            report = [
                {
                    "source": str(args.source),
                    "project": name,
                    "selection": pages,
                    "output": str(args.output_root / name),
                    **plan.report(),
                }
                for name, pages, plan in planned
            ]
        else:
            output = check_new_output(args.output_root, project, source=args.source)
            plan = inspect_source(
                args.source, args.pages, args.tasks, args.pipeline, args.layout
            )
            report = {
                "source": str(args.source),
                "project": project,
                "output": str(output),
                **plan.report(),
            }
    except (OSError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
