"""Makes the project's data split on this computer and writes its folder, once, before any model is built.

The command reads the project's item list from data.py, chooses each item's part with data.py's rule, checks that
every unit sits whole in one part, and writes <artifacts>/data/<dataset>/splits/<name>/ with the three part files,
split.json and report.md. It prints the report, which names every class with fewer independent test images than the
target. A class below the target stops nothing: the choice for it is written down in the project's decision record,
or in the experiment's findings.md. A split folder never changes, so a name that is taken is refused; a changed
split is a new split with a new name. For MNIST, data.mnist_items and data.choose_parts give the items and the parts;
a project with its own dataset replaces those two functions in data.py and keeps this file as it is.

Reads: the command line, the dataset's files through data.py (the note decides the data mode unless --data-mode
says it), and the file of shown item ids that --shown names, one id per line.
Writes or returns: the split folder; prints the report; exit code 0 when the folder was written.
Used by: a person or Claude at stage 1 of the pipeline (`python make_split.py --name mnist-v1`), and
tests/test_data_split.py.
"""
import argparse
import datetime
import sys
from pathlib import Path

import data
import datastore
import paths
import splitfolder
import splitreport
import splitting


def read_shown(path):
    """Returns the item ids in the file at `path` as a frozenset: one id per line, blank lines skipped."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return frozenset(line.strip() for line in lines if line.strip())


def parse_args(argv=None):
    """Parses the command line of make_split.py."""
    parser = argparse.ArgumentParser(description="Write a project's data split folder and print its report.")
    parser.add_argument("--name", required=True, help="the split's name, one plain folder name such as mnist-v1")
    parser.add_argument("--dataset", default=data.MNIST_NAME, help="the dataset folder under the artifacts' data/")
    parser.add_argument("--target", type=int, default=splitreport.DEFAULT_TARGET,
                        help="independent test images a class needs before a result for it can be judged")
    parser.add_argument("--seed", type=int, default=data.MNIST_SEED, help="the seed of the draw")
    parser.add_argument("--shown", default=None, help="a file of item ids already shown to a person, one per line")
    parser.add_argument("--artifact-root", default=None, help="defaults to paths.artifact_root()")
    parser.add_argument("--data-mode", choices=datastore.MODES, default=None,
                        help="fetch or store; by default the dataset's source note decides")
    return parser.parse_args(argv)


def main(argv=None):
    """Writes the split folder and prints its report; returns 0. Raises SystemExit with the reason when it cannot."""
    args = parse_args(argv)
    root = args.artifact_root
    try:
        # 1. Refuse a name that is taken before the dataset is read, because a split folder never changes.
        folder = paths.split_dir(root, args.dataset, args.name)
        if folder.exists():
            raise SystemExit(f"The split {args.name} of {args.dataset} exists already. {splitfolder.NEVER_CHANGES}")
        shown = read_shown(args.shown) if args.shown else frozenset()
        # 2. The items and their parts, from the project's own rule in data.py.
        items = data.mnist_items(paths.data_dir(root), mode=args.data_mode)
        assignment, way = data.choose_parts(items, seed=args.seed, shown=shown, dataset=args.dataset)
        # 3. The checked split, its report, and the folder written whole or not at all.
        split = splitfolder.build_split(args.dataset, args.name, items, assignment, way=way, seed=args.seed,
                                        target=args.target, made=datetime.date.today(), shown=shown)
        report = splitreport.render(splitreport.numbers(split, args.target))
        written = splitfolder.write_split(folder.parent, split, report)
    except (splitting.SplitError, ValueError, OSError) as problem:
        raise SystemExit(f"The split was not written: {problem}") from problem
    print(report)
    print(f"Written to {written}. A class below the target stops nothing; write down the choice for each one before "
          f"the first training run.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
