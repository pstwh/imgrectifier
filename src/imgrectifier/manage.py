import argparse
import json
import sys
from pathlib import Path

from .models import download, load_manifest, model_version, problems, resolve


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m imgrectifier.manage", description="Manage the imgrectifier models")
    parser.add_argument("command", choices=["path", "download", "verify", "show"])
    parser.add_argument("--dir", default=None, help="models folder (default: the bundled folder or the user cache)")
    args = parser.parse_args(argv)
    if args.command == "show":
        print(json.dumps(load_manifest(), indent=2))
        return 0
    if args.command == "download":
        print(download(args.dir))
        return 0
    folder = Path(args.dir) if args.dir else resolve(quiet=args.command == "path")
    if args.command == "path":
        print(folder)
        return 0
    found = problems(folder)
    for problem in found:
        print(problem, file=sys.stderr)
    print(f"{folder} ({model_version()}): {'ok' if not found else f'{len(found)} problem(s)'}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
