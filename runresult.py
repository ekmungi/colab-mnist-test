"""How a training run ends: the six settings that end it, the one model file it keeps, and the record of a failure.

The six settings (epochs, watch, wait, min_change, final_model, val_every) are checked before anything is written,
so a refused start leaves the run folder as it was. When training ends, one model is the result: best.pt holds the
weights of the best validation measurement, and final.pt the weights at the end of training. Each file is written
atomically and holds the weights only (a state_dict), and metrics.json names it with its SHA-256 checksum and its
epoch. When a run fails after its start was accepted, the heartbeat says "failed" and attempts.jsonl gets a line with
the error, the epoch and the step, so nobody takes the run for a finished or a running one.

Reads: train.py's settings, the training state, the model, the checkpoint of the best epoch, and before a resume the
checkpoint it resumes from (for the best epoch it names).
Writes or returns: the stopping rule the settings describe; a refusal, before anything is written, of a resume whose
best epoch's checkpoint is missing; best.pt or final.pt in the run folder and the model entry {"file", "sha256",
"epoch"}; the "failed" heartbeat and a "failed" line in attempts.jsonl.
Used by: train.py, and tests/test_train_stopping.py.
"""
import datetime
import hashlib
import math
import numbers
import os
from pathlib import Path

import torch

import callbacks
import runlib
import trainer
from stopping import VALIDATION_MEASURES, StopRule, check_watch

FINAL_MODELS = ("best", "last")  # which epoch gives the model: the best validation measurement, or the end of training
BEST_FILE = "best.pt"            # the kept model when it comes from the best measurement
FINAL_FILE = "final.pt"          # the kept model when it comes from the end of training


def now_iso():
    """Returns the current UTC time as an ISO 8601 string, for the history files."""
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _whole(value):
    """True for a whole number; True and False are not numbers here, although Python counts them as such."""
    return isinstance(value, int) and not isinstance(value, bool)


def check_settings(settings):
    """Checks the six settings that end a run and returns the stopping rule they describe.

    Args:
        settings: an object with the attributes epochs, watch, wait, min_change, final_model and val_every, such as
            train.py's parsed arguments.

    Raises SystemExit, naming the setting, when watch names a measure the training loop does not calculate (the
    message lists the known ones), final_model is not "best" or "last", epochs or val_every is not a whole number of
    at least 1, wait is not a whole number of at least 0, or min_change is not a finite number of at least 0.
    """
    better = check_watch(settings.watch, VALIDATION_MEASURES)
    if settings.final_model not in FINAL_MODELS:
        raise SystemExit(f'final_model = {settings.final_model!r} must be "best" or "last"')
    for name in ("epochs", "val_every"):
        value = getattr(settings, name)
        if not _whole(value) or value < 1:
            raise SystemExit(f"{name} = {value!r} must be a whole number of at least 1")
    if not _whole(settings.wait) or settings.wait < 0:
        raise SystemExit(f"wait = {settings.wait!r} must be a whole number of at least 0; 0 turns the rule off")
    change = settings.min_change
    if isinstance(change, bool) or not isinstance(change, numbers.Real) or not math.isfinite(change) or change < 0:
        raise SystemExit(f"min_change = {change!r} must be a number of at least 0")
    return StopRule(settings.watch, better, settings.wait, float(change))


def sha256_of(path):
    """Returns the SHA-256 checksum of a file, read in blocks so a large model needs little memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_weights(path, state_dict):
    """Writes a model's weights (a state_dict, nothing else) to path atomically and returns the file's SHA-256.

    The weights go to a temporary file first and are renamed into place in one move, so a crash never leaves half a file.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state_dict, tmp)
    os.replace(tmp, path)
    return sha256_of(path)


def _missing_best(path, epoch, step):
    """Returns the message for a missing checkpoint of the best epoch, naming the file."""
    return (f'final_model = "best" needs {path.name}, the checkpoint of the best epoch {epoch} (step {step}), and it '
            f"is missing from checkpoints/, so the result would come from another epoch. Start the run again under a "
            f"new run number.")


def check_best_checkpoint(checkpoint_dir, resume_from, final_model):
    """Refuses a resume whose best epoch's checkpoint is missing, before anything is written to the run folder.

    Args:
        checkpoint_dir: the run's checkpoints folder.
        resume_from: the checkpoint the run resumes from, or None for a first start.
        final_model: "best" or "last".

    With "best", the checkpoint resumed from names the best measurement so far, if there is one. When that
    measurement's checkpoint is gone, the run would train on (or, if it had ended, delete its results) and fail only
    when it keeps its model, so this raises SystemExit naming the missing file and the folder stays as it was.
    """
    if resume_from is None or final_model != "best":
        return
    saved = torch.load(resume_from, map_location="cpu", weights_only=True).get("stop") or {}
    if saved.get("best_epoch") is None or saved.get("best_step") is None:
        return  # no measurement yet, or a checkpoint written before the rule was saved
    path = runlib.checkpoint_path(checkpoint_dir, saved["best_step"])
    if not path.exists():
        raise SystemExit(_missing_best(path, saved["best_epoch"], saved["best_step"]))


def keep_model(run_dir, checkpoint_dir, model, state, final_model):
    """Writes the run's one model file and returns its entry for metrics.json: {"file", "sha256", "epoch"}.

    Args:
        run_dir, checkpoint_dir: the run folder, where the file goes, and its checkpoints folder.
        model: the model as training left it; it is not changed.
        state: the TrainState at the end, whose rule knows the best measurement.
        final_model: "best" or "last".

    With "best" and a rule that has a best measurement, the weights of the best epoch's checkpoint become best.pt;
    when that checkpoint is missing this raises SystemExit, because the result would otherwise come from another
    epoch without any sign of it. Otherwise, as for "last" or a short trial that ended before its first measurement,
    the model as it is now becomes final.pt, and its epoch is the number of finished epochs, which can be 0.
    """
    rule = state.rule
    if final_model == "best" and rule is not None and rule.best_epoch is not None:
        path = callbacks.best_checkpoint(checkpoint_dir, rule)
        if path is None:
            missing = runlib.checkpoint_path(checkpoint_dir, rule.best_step)
            raise SystemExit(_missing_best(missing, rule.best_epoch, rule.best_step))
        weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
        name, epoch = BEST_FILE, rule.best_epoch
    else:
        weights, name, epoch = model.state_dict(), FINAL_FILE, state.epoch
    return {"file": name, "sha256": write_weights(Path(run_dir) / name, weights), "epoch": epoch}


class Position(trainer.Callback):
    """Remembers the newest training state and step loss, so that a failure can say where training stood."""

    def __init__(self, state):
        """Takes the state training starts from."""
        self.state = state
        self.loss = None

    def on_step(self, state, loss, model, optimizer):
        """Remembers the state and loss after each step."""
        self.state, self.loss = state, loss

    def on_epoch_end(self, state, metrics, model, optimizer):
        """Remembers the state after each epoch, which counts the epoch as finished."""
        self.state = state

    def on_train_end(self, state, model, optimizer):
        """Remembers the state that holds the reason training ended."""
        self.state = state


def failure_position(error, state):
    """Returns (epoch, step) where a failed run stood.

    For a loss that is not a finite number, the epoch (counted from 1) and the step of that loss. Otherwise the epoch
    in progress counted from 1, or the last finished one between epochs, and the last step taken.
    """
    if isinstance(error, trainer.NonFiniteLoss):
        return error.epoch, error.step
    return (state.epoch + 1 if state.batch_in_epoch else state.epoch), state.step


def record_failure(run_dir, heartbeat, error, position):
    """Saves that the run failed: the heartbeat "failed" and a line in attempts.jsonl.

    Args:
        run_dir: the run folder.
        heartbeat: the run's callbacks.HeartbeatCallback.
        error: the exception that ended the run; it is not handled here, and the caller raises it again.
        position: the run's Position callback, which knows the newest state and loss.

    The line is {"time", "event": "failed", "error", "epoch", "step"}; the error reads "<kind>: <message>".
    """
    epoch, step = failure_position(error, position.state)
    message = f"{type(error).__name__}: {error}" if str(error) else type(error).__name__
    heartbeat.finish(position.state, position.loss, "failed")
    runlib.append_jsonl(Path(run_dir) / "attempts.jsonl",
                        {"time": now_iso(), "event": "failed", "error": message, "epoch": epoch, "step": step})
