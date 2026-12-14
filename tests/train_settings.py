"""Settings files for the tests that run train.py, which refuses to start without one.

Reads: nothing.
Writes or returns: a settings file with a task in [experiment] and the given [train] lines, written into a folder;
its path is returned as text, ready for --spec.
Used by: tests/test_parity.py, test_epoch_files.py, test_train_args.py, test_train_stopping.py and
test_train_format.py.
"""
from pathlib import Path


def settings_file(folder, train="", task="digit recognition", extra="", name="settings.toml"):
    """Writes <folder>/<name> with [experiment] task (left out when task is None), the [train] lines and any extra
    tables, and returns its path as text."""
    path = Path(folder) / name
    head = f'[experiment]\ntask = "{task}"\n\n' if task else ""
    path.write_text(f"{head}[train]\n{train}\n{extra}", encoding="utf-8")
    return str(path)
