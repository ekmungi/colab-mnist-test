"""Command-line training run for the Colab workflow (stage 5): builds data and model, calls the shared fit(), writes the run folder.

Everything it writes goes to <artifact-root>/<exp>/<run-id>/: config.json, env.json, git.txt, packages.txt,
specification.toml, items.jsonl and run.json (written at the first start, run.json last), attempts.jsonl and
metrics_history.jsonl (only appended to), epochs/ (one small file per finished epoch, never changed), heartbeat.json
(overwritten), train.log, checkpoints/, the one kept model (best.pt or final.pt), predictions/validation.model.jsonl.gz,
metrics.json and a DONE marker. Every reason to refuse a start is checked before anything is written. Running it again
with the same run id resumes from the newest checkpoint, and stops when the run would differ from its run.json or
config.json in anything but the trial and saving settings. Training ends by the written rules (epochs, watch, wait,
min_change, final_model, val_every). The kept model is then scored on the validation data and on a training sample.
A failed run says so in the heartbeat and attempts.jsonl and writes no metrics.json or DONE. The script never loads
the test part: only run_eval.py does. The split named in [data] split decides the training and validation images:
the script reads only its training.tsv and validation.tsv, and refuses to start before anything is written when the
split folder or its report.md is missing. --train-limit and --val-limit take a seeded subset of a part for a short
run; the [train] settings train_size and val_size of earlier versions are refused. A run in an experiment folder
starts only when the experiment's card.json allows it and the code's measures.toml holds the measures it names
(rungate.py); a smoke run in scratch/ needs no card.

Reads: the experiment's card.json and the code's measures.toml, the command line, the settings file named by --spec, which is required (its task, its [train] values as the
defaults and its [data] table as the data mode and the split), the split's training and validation part files, the
MNIST training file through data.py, and the newest checkpoint.
Writes or returns: the run folder's files listed above; exit code 0 when the run finished.
Used by: a Colab machine for every full run and smoke test (`python train.py --spec specs/exp-001_<slug>.toml --exp
exp-001 --run-id run-001`), started by launch_run.py, and tests/test_train_args.py, test_parity.py,
test_epoch_files.py, test_train_stopping.py and test_train_format.py.
"""
import argparse
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

import callbacks
import data
import datastore
import models
import paths
import runanswers
import runlib
import runresult
import runstart
import rungate
import trainer
import trainformat


def spec_data_mode(spec, default="fetch"):
    """Returns the data mode that the specification's [data] table, or its list of [[data]] tables, asks for.

    A table with no `mode` means `default`. With several tables they must all agree, because one training run uses one
    mode; otherwise this raises SystemExit naming each table's mode and telling the user to pass --data-mode.
    """
    # 1. Treat one [data] table and a list of [[data]] tables alike, labelling each by its name or position
    tables = spec.get("data", {})
    tables = tables if isinstance(tables, list) else [tables]
    labelled = [(t["name"] if isinstance(t.get("name"), str) else f"data[{i}]", t.get("mode", default))
                for i, t in enumerate(tables) if isinstance(t, dict)]
    # 2. Refuse tables that disagree, naming each one's mode
    modes = {mode for _, mode in labelled}
    if len(modes) > 1:
        listing = ", ".join(f"{label}: {mode}" for label, mode in labelled)
        raise SystemExit(f"the specification's [[data]] tables use different modes ({listing}), and a run uses one. "
                         f"Pass --data-mode fetch or --data-mode store to choose the mode for this run.")
    return modes.pop() if modes else default


def parse_bool(text):
    """Reads true/false (also yes/no, on/off, 1/0, any case) from a command-line value; raises ArgumentTypeError otherwise."""
    lowered = str(text).strip().lower()
    if lowered in ("true", "yes", "on", "1"):
        return True
    if lowered in ("false", "no", "off", "0"):
        return False
    raise argparse.ArgumentTypeError(f"{text!r} is not true or false")


def train_table(spec):
    """Returns the specification's [train] table with every key written with underscores.

    A hyphen and an underscore mean the same option (max-steps is max_steps). Raises SystemExit when [train] is not a table,
    when a key is written both ways (the message names both spellings), or when a key cannot be an option name.
    """
    table = spec.get("train", {})
    if not isinstance(table, dict):
        raise SystemExit(f"the specification's train entry must be a [train] table, not {type(table).__name__}")
    keys, result = {}, {}  # keys remembers each name's original spelling, for the error message
    for key, value in table.items():
        name = key.replace("-", "_")
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name):
            raise SystemExit(f"[train] key {key!r} cannot be a command-line option: use letters, digits, hyphens and "
                             f"underscores, starting with a letter")
        if name in result:
            raise SystemExit(f"[train] has both {keys[name]!r} and {key!r}, which are the same option "
                             f"(hyphens and underscores are interchangeable). Keep one of them.")
        keys[name], result[name] = key, value
    return result


def add_train_option(parser, name, value):
    """Adds the option --name for a [train] value, taking its type from the value.

    true/false is a flag (--name alone means true, --name false turns it off), a number or text is a single value, and a
    non-empty list of one kind of number or text takes one or more values. Anything else raises SystemExit naming the key.
    """
    flag = f"--{name.replace('_', '-')}"
    if isinstance(value, bool):  # checked first, because True is also an int in Python
        parser.add_argument(flag, type=parse_bool, nargs="?", const=True, default=value)
    elif type(value) in (int, float, str):
        parser.add_argument(flag, type=type(value), default=value)
    elif isinstance(value, list) and value and len({type(v) for v in value}) == 1 and type(value[0]) in (int, float, str):
        parser.add_argument(flag, type=type(value[0]), nargs="+", default=list(value))
    else:
        raise SystemExit(f"[train] {name} = {value!r} cannot be a command-line option. Use true/false, a number, text, "
                         f"or a non-empty list of numbers or of text.")


def parse_args(argv=None):
    """Parses the command line; values from --spec's [train] table are used as defaults.

    A [train] key that matches a fixed option (model, augment, exp, ...) becomes that option's default; any other key
    becomes a new option of its own (see add_train_option). Hyphens and underscores in [train] keys are interchangeable.
    --data-mode on the command line beats the specification's [data] mode.
    """
    # 1. A first pass finds --spec and whether --data-mode was given, before the real parser exists
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--spec", default=None)
    pre.add_argument("--data-mode", default=None)   # only read here, to know whether the user chose a mode; checked below
    known, _ = pre.parse_known_args(argv)
    # 2. The built-in defaults, then the specification's values over them; the sizes of earlier versions are refused
    defaults = dict(epochs=3, batch_size=128, lr=1e-3, seed=0, checkpoint_every=100, heartbeat_every_s=5.0)
    data_mode, split = "fetch", None
    if known.spec:
        spec = runlib.load_spec(known.spec)
        table = train_table(spec)
        trainformat.refuse_old_sizes(table)
        defaults.update(table)
        split = trainformat.spec_split(spec)
        if known.data_mode is None:
            data_mode = spec_data_mode(spec, data_mode)
    # 3. The fixed options
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, help="settings file (TOML); its task is recorded and its [train] values are the defaults")
    parser.add_argument("--data-mode", choices=datastore.MODES, default=data_mode,
                        help="fetch: download the dataset onto the machine's disk each session; store: read the kept copy in artifacts/data")
    parser.add_argument("--exp", default="exp-001", help="experiment folder, exp-NNN, or scratch for smoke runs")
    parser.add_argument("--run-id", default="run-001", help="run-NNN, or smoke-NNN inside scratch")
    parser.add_argument("--artifact-root", default=None, help="defaults to paths.artifact_root()")
    parser.add_argument("--split", default=split, help="the split folder to read, by name; defaults to [data] split")
    parser.add_argument("--train-limit", type=int, default=0,
                        help="train on a seeded subset of this many training items (0 = the whole part), for short runs")
    parser.add_argument("--val-limit", type=int, default=0,
                        help="measure a seeded subset of this many validation items (0 = the whole part)")
    parser.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (0 = no limit), for smoke tests")
    parser.add_argument("--step-sleep", type=float, default=0.0, help="seconds to sleep per step, to make a short run last longer")
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    parser.add_argument("--model", choices=models.MODEL_NAMES, default="cnn")
    parser.add_argument("--augment", type=parse_bool, nargs="?", const=True, default=False,
                        help="random shift and rotation on the training images; --augment false turns off what the specification turns on")
    # The rules that end a run besides --epochs; fixed options, so that each keeps its type whatever the specification writes
    parser.add_argument("--watch", default="val_loss", help="the validation measure that decides whether the model improved")
    parser.add_argument("--wait", type=int, default=5, help="validation measurements in a row without an improvement before the run ends; 0 turns the rule off")
    parser.add_argument("--min-change", type=float, default=0.0, help="the smallest change that counts as an improvement")
    parser.add_argument("--final-model", default="best", help="best: keep the model of the best measurement as best.pt; last: keep the model at the end as final.pt")
    parser.add_argument("--val-every", type=int, default=1, help="measure the validation data every this many epochs; the last epoch is always measured")
    # The settings of the run format: the main score, the predictions kept, and the training sample scored at the end
    parser.add_argument("--headline", default="accuracy", help="the name of the main score, measured on the validation data")
    parser.add_argument("--confidence-limit", type=float, default=0.01, help="predictions less confident than this are not saved")
    parser.add_argument("--train-score-items", type=int, default=5000, help="the size of the training sample scored after training")
    # 4. Each default either sets a fixed option or becomes an option of its own
    fixed = {action.dest for action in parser._actions}  # every declared option, read without parsing a command line
    for name, value in defaults.items():
        if name in fixed:
            parser.set_defaults(**{name: value})
        else:
            add_train_option(parser, name, value)
    args = parser.parse_args(argv)
    # 5. A default does not go through `choices`, so a bad value from the specification is checked here.
    if args.model not in models.MODEL_NAMES:
        parser.error(f"model {args.model!r} is not one of {list(models.MODEL_NAMES)}")
    if args.data_mode not in datastore.MODES:
        parser.error(f"data mode {args.data_mode!r} is not one of {list(datastore.MODES)}")
    return args


def set_seeds(seed):
    """Seeds Python, NumPy and torch so a run with the same arguments repeats."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


now_iso = runresult.now_iso  # the time format of the history files, shared with the record of a failure


class LogCallback(trainer.Callback):
    """Records each finished epoch: one log line, one line in metrics_history.jsonl and one small file in epochs/ that never changes."""

    def __init__(self, say, run_dir, attempt):
        """Takes the function that prints and logs a line, the run folder, and which start of the run this is (1 for the first)."""
        self.say = say
        self.run_dir = Path(run_dir)
        self.attempt = attempt
        self.step_losses = []  # the losses of the steps taken since the last finished epoch

    def on_step(self, state, loss, model, optimizer):
        """Remembers the step's loss for the epoch's mean training loss."""
        self.step_losses.append(loss)

    def on_epoch_end(self, state, metrics, model, optimizer):
        """Logs the epoch and saves its numbers in the history and in a file of their own.

        An epoch without a validation measurement has its training loss only, in the log line and in the files.
        """
        # The mean over the steps costs nothing, while measuring the whole training set again would slow every epoch down.
        # A resume can finish an epoch whose steps were all taken before it; that epoch then has no training loss.
        trained = {"train_loss": sum(self.step_losses) / len(self.step_losses)} if self.step_losses else {}
        self.step_losses = []
        row = {"time": now_iso(), "epoch": state.epoch, "step": state.step, **trained, **metrics}  # a measured train_loss wins
        shown = "".join(f" {name}={row[name]:.4f}" for name in ("train_loss", "val_loss", "val_acc") if name in row)
        self.say(f"epoch {state.epoch} done step={state.step}{shown}")
        runlib.append_jsonl(self.run_dir / "metrics_history.jsonl", row)
        runlib.write_epoch_file(self.run_dir, state.epoch, self.attempt, row)

def run(args, train_set, val_set, say=print, train_plain=None, *, rows):
    """Trains (or resumes) on the given datasets and returns the metrics dict that was written to metrics.json.

    The datasets are passed in, so tests can use small synthetic ones and the script uses MNIST. `rows` is (training
    rows, validation rows) of the split, one splitfolder.SplitRow per item of each dataset in the same order: they
    give the item and unit keys that run.json, items.jsonl and the predictions record. There is no test set:
    only the test script reads test data, so that no training choice can depend on it. `train_plain` holds the
    training images without random changes, for scoring the training sample; it defaults to train_set. Every reason
    to refuse the start is checked before anything is written. Any error after run.json is written writes the
    heartbeat "failed" and a "failed" line in attempts.jsonl, writes no metrics.json and no DONE, and is raised again.
    """
    # 1. The refusals, before anything is written: the six settings that end the run, the settings of the format,
    #    the task, a folder of the older scripts, and a description that differs from the one saved under this number
    rule = runresult.check_settings(args)
    trainformat.check_settings(args)
    task = trainformat.read_task(args.spec)
    root = Path(args.artifact_root) if args.artifact_root else paths.artifact_root()
    run_dir = paths.run_dir(args.exp, args.run_id, root)
    runstart.refuse_old_folder(run_dir)
    parts = trainformat.describe(*rows, args.split, root)
    code, uncommitted = runstart.code_state(paths.project_root())
    run_doc = runstart.plain(trainformat.build_run(args, task, parts, runstart.start_time(), uncommitted))
    config = {k: v for k, v in vars(args).items()}
    runstart.refuse_bad_start(run_dir, run_doc, config)

    # 2. A fresh, seeded model, then the describing files, the attempts line and run.json last
    checkpoint_dir = run_dir / "checkpoints"
    set_seeds(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.build_model(args.model).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    resume_from, gpu = runlib.latest_checkpoint(checkpoint_dir), runstart.gpu_name()
    runresult.check_best_checkpoint(checkpoint_dir, resume_from, args.final_model)   # refused before the first write
    runstart.write_start(run_dir, run=run_doc, config=config, code=code, spec_path=args.spec, parts=parts,
                         env=runlib.environment_info({"torch": torch.__version__, "device": str(device), "gpu": gpu}),
                         attempt={"step": trainformat.checkpoint_step(resume_from), "checkpoint": resume_from.name
                                  if resume_from else None, "device": str(device), "code": code, "gpu": gpu})
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    if run_doc["overlap"][0]["items"]:
        say(f"warning: the training and validation data share {run_doc['overlap'][0]['items']} items")

    # 3. The callbacks: an epoch's line and file come before its checkpoint, and position remembers where training
    #    stands, so that a failure can say it
    checkpoints = callbacks.CheckpointCallback(checkpoint_dir, args.checkpoint_every, args.keep_checkpoints)
    heartbeat = callbacks.HeartbeatCallback(run_dir / "heartbeat.json", args.heartbeat_every_s, lambda: checkpoints.last)
    position = runresult.Position(trainer.TrainState(rule=rule))
    try:
        # 4. The heartbeat says "running" before the old results go; then resume from the newest checkpoint
        runstart.clear_old_results(run_dir, lambda: heartbeat.finish(position.state, None, "running"))
        state = trainer.TrainState(rule=rule)
        if resume_from is not None:
            state = callbacks.CheckpointCallback.load(resume_from, model, optimizer, device, rule=rule)
            checkpoints.last = resume_from.name
            ended = f"; training had already ended ({state.reason}), so only the results are written" if state.reason else ""
            say(f"resumed from {resume_from.name} at step {state.step}{ended}")
        position.state = state
        say(f"start device={device} torch={torch.__version__} model={args.model} epochs={args.epochs} batch={args.batch_size} seed={args.seed}")

        # 5. Train with the shared loop until a rule ends the run; a state that holds a reason trains nothing, and
        #    eval_train=False skips measuring the whole training set each epoch, to save time
        runanswers.rehearse(model, val_set, device)
        started = time.time()
        log = LogCallback(say, run_dir, runlib.attempt_number(run_dir / "attempts.jsonl"))
        history, state, reason = trainer.fit(
            model, optimizer, train_set, val_set, args.epochs, args.batch_size, device, args.seed, state,
            [position, log, checkpoints, heartbeat], args.max_steps, args.step_sleep, eval_train=False,
            val_every=args.val_every)

        # 6. Keep one model and score it on the validation data and a training sample; the validation predictions
        #    are saved first. metrics.json is checked before it is written, then the last heartbeat, line and DONE
        kept = runresult.keep_model(run_dir, checkpoint_dir, model, state, args.final_model)
        model.load_state_dict(torch.load(run_dir / kept["file"], map_location=device, weights_only=True))
        scores = trainformat.score(model, train_plain or train_set, val_set, parts, args, device, run_dir)
        metrics = trainformat.build_metrics(run_doc, reason=reason, seconds=round(time.time() - started, 1),
                                            state=state, kept=kept, scores=scores)
        runlib.write_json_atomic(run_dir / "metrics.json", metrics)
        heartbeat.finish(state, history["step_loss"][-1] if history["step_loss"] else None, "done")
        runlib.append_jsonl(run_dir / "attempts.jsonl", {
            "time": now_iso(), "event": "stopped" if reason == "step limit" else "finish", "step": state.step})
        (run_dir / "DONE").write_text("finished\n")
        headline = [r for r in metrics["results"] if (r["name"], r["role"], r["group"]) == (args.headline, "validation", "all")]
        shown = f", validation {args.headline} = {headline[0]['value']:.4f}" if headline else ""
        say(f"finished: {reason}, kept {kept['file']} from epoch {kept['epoch']}{shown}")
        return metrics
    except BaseException as error:
        # 7. Any error after the start was accepted: drop metrics.json and DONE, which an error in the last writes
        #    would leave, say "failed" in the heartbeat and attempts.jsonl, then raise it again
        runstart.remove_finished(run_dir)
        runresult.record_failure(run_dir, heartbeat, error, position)
        raise


def main(argv=None):
    """Command line entry point: reads the split's training and validation parts of MNIST, then calls run()."""
    # 1. Read the arguments and check the split folder and its report, before anything is written
    args = parse_args(argv)
    root = Path(args.artifact_root) if args.artifact_root else paths.artifact_root()
    split_dir = trainformat.split_folder(root, data.MNIST_NAME, args.split)
    # The experiment's card must allow the run, before any data is read or the run folder exists, so a refusal is
    # quick and leaves no folder behind
    run_dir = paths.run_dir(args.exp, args.run_id, root)
    notes = rungate.check(run_dir, task=trainformat.read_task(args.spec), kind="training")

    # 2. Load the MNIST training images only and take the split's two parts, with any limit; the training sample is
    #    scored on the same images without random changes
    train_full, val_source = data.load_training_data(paths.data_dir(root), args.augment, mode=args.data_mode)
    try:
        train_set, val_set, train_rows, val_rows = data.split_sets(
            split_dir, train_full, val_source, train_limit=args.train_limit, val_limit=args.val_limit, seed=args.seed)
    except ValueError as problem:   # a changed part file, a negative limit, or a split of other images
        raise SystemExit(f"the split {args.split!r} cannot be used: {problem}") from problem

    # 3. Open the log in the run folder, say which limit took a whole part, and train
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "train.log", "a", buffering=1)  # line-buffered, so each line reaches the file at once

    def say(message):
        """Prints a message and appends it, with the time, to train.log."""
        line = f"{time.strftime('%H:%M:%S')} {message}"
        print(line, flush=True)
        log.write(line + "\n")

    for note in notes + trainformat.limit_notes(args, train_rows, val_rows):
        say(note)
    run(args, train_set, val_set, say, train_plain=Subset(val_source, train_set.indices), rows=(train_rows, val_rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
