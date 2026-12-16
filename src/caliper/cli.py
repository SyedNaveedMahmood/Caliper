"""Run from the checkout with python -m caliper.cli."""

import argparse

import yaml

from caliper.config import load_config
from caliper.data.mvtec_ad import MVTecAD
from caliper.runlog import create_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m caliper.cli")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in (
        "env-report",
        "check-data",
        "build-gt",
        "objectmask-sheet",
        "gt-sheet",
        "defect-type-sheet",
        "compare-objectmasks",
    ):
        command = commands.add_parser(name)
        command.add_argument("--machine", choices=("dev", "lab"), default="dev")
        if name == "env-report":
            command.add_argument("--allow-dirty", action="store_true")
        else:
            command.add_argument("--data", choices=("mvtec_ad",), required=True)
            if name == "objectmask-sheet":
                command.add_argument("--category", required=True)
    args = parser.parse_args(argv)
    try:
        config = load_config(args.machine, getattr(args, "data", None))
        if args.command == "env-report":
            path = create_run(config, args.command, allow_dirty=args.allow_dirty) / "env.json"
            print(path.read_text(encoding="utf-8"), path)
            return 0
        if args.command == "defect-type-sheet":
            from caliper.review import defect_type_sheet

            print(defect_type_sheet(config))
            return 0
        data = MVTecAD.load(config)
        if args.command == "compare-objectmasks":
            from caliper.review import compare

            print(compare(config, data.samples))
            return 0
        if args.command == "build-gt":
            from caliper.ground_truth import build_gt

            print(build_gt(config, data.samples))
            return 0
        if args.command in {"objectmask-sheet", "gt-sheet"}:
            from caliper.sheets import gt_sheet, objectmask_sheet

            path = (
                objectmask_sheet(config, data.samples, args.category)
                if args.command == "objectmask-sheet"
                else gt_sheet(config, data.samples)
            )
            print(path)
            return 0
        good = sum(s.is_good for s in data.samples)
        print(
            f"train/good files: {data.train_good_count}, selected test: {len(data.samples)}, "
            f"good: {good}, anomalous masks: {len(data.samples) - good}"
        )
    except (OSError, ValueError, TypeError, ImportError, RuntimeError, yaml.YAMLError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
