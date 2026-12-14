"""Callbacks for the shared training loop: checkpoints with exact resume, and a heartbeat file for observers.

A checkpoint is written every few steps, at the end of each epoch whose validation measurement is the best so far,
and once at the end of training with the reason the run ended. The newest two are kept, and so is every checkpoint
that one of them names as the best, so the weights of the best epoch survive many later checkpoints.

Reads: the training state, loss, model and optimizer that trainer.fit hands to each callback, and on resume a
checkpoint file from the run folder.
Writes or returns: checkpoint files in the run folder's checkpoints/, the path of the best epoch's checkpoint, and
heartbeat.json, which `colabtool run-status` reads to show a run's progress.
Used by: train.py, and tests/test_callbacks.py and test_trainer.py.
"""
import random
import time

import numpy as np
import torch

import runlib
from trainer import Callback, TrainState


def _numpy_state_for_checkpoint():
    """Returns NumPy's random state in a form that torch.load(weights_only=True) accepts, which refuses NumPy arrays:
    the generator's keys as a tensor of whole numbers, and its position and cached Gaussian value as plain numbers."""
    _, keys, pos, has_gauss, gauss = np.random.get_state()
    return {"keys": torch.from_numpy(keys.astype(np.int64)), "pos": int(pos), "has_gauss": int(has_gauss),
            "gauss": float(gauss)}


def _restore_numpy_state(saved):
    """Sets NumPy's random state from what _numpy_state_for_checkpoint returned."""
    keys = saved["keys"].cpu().numpy().astype(np.uint32)  # NumPy's generator keeps its keys as 32-bit numbers
    np.random.set_state(("MT19937", keys, saved["pos"], saved["has_gauss"], saved["gauss"]))


def best_checkpoint(checkpoint_dir, rule):
    """Returns the path of the checkpoint written at the end of the best epoch, or None.

    None means the rule is None, the rule has no best measurement yet, or that checkpoint is missing from the folder.
    """
    if rule is None or rule.best_step is None:
        return None
    path = runlib.checkpoint_path(checkpoint_dir, rule.best_step)
    return path if path.exists() else None


class CheckpointCallback(Callback):
    """Saves a checkpoint every `every` steps, at the end of each best epoch and at the end of training into run_dir,
    keeping the newest `keep` and every checkpoint that one of those names as the best."""

    def __init__(self, run_dir, every=100, keep=2):
        """Takes the run folder, the number of steps between checkpoints and how many of the newest to keep."""
        self.run_dir = run_dir
        self.every = every
        self.keep = keep
        self.last = None        # file name of the newest checkpoint written by this object
        self._best_steps = {}   # checkpoint file name -> the step of the best checkpoint it names, or None

    def on_step(self, state, loss, model, optimizer):
        """Saves a checkpoint when the step number is a multiple of `every`; the loss is not used."""
        if state.step % self.every == 0:
            self.save(state, model, optimizer)

    def on_epoch_end(self, state, metrics, model, optimizer):
        """Saves a checkpoint when this epoch's measurement is the best so far; a step checkpoint of the same step is
        replaced, because this one is further along (the next epoch, batch 0)."""
        if state.rule is not None and state.rule.last_was_best:
            self.save(state, model, optimizer)

    def on_train_end(self, state, model, optimizer):
        """Saves the last checkpoint, which holds the reason the run ended, so a later start trains nothing."""
        self.save(state, model, optimizer)

    def save(self, state, model, optimizer):
        """Writes a checkpoint for `state` atomically, prunes old ones and returns the new path."""
        # 1. Write everything an exact resume needs, including the random states and the rule's count, to a temporary file
        path = runlib.checkpoint_path(self.run_dir, state.step)
        tmp = path.with_name(path.name + ".tmp")
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "step": state.step, "epoch": state.epoch, "batch_in_epoch": state.batch_in_epoch,
            "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
            "numpy_rng": _numpy_state_for_checkpoint(),
            "stop": state.rule.to_dict() if state.rule is not None else None, "reason": state.reason,
        }, tmp)
        # 2. Rename it into place in one move, so a crash mid-write never leaves a half-written checkpoint
        tmp.replace(path)
        self._best_steps[path.name] = state.rule.best_step if state.rule is not None else None
        # 3. Keep the newest checkpoints and the best ones they name
        self._prune()
        self.last = path.name
        return path

    def _prune(self):
        """Deletes old checkpoints, keeping the newest `keep` and each checkpoint that one of them names as the best."""
        kept = runlib.list_checkpoints(self.run_dir)[-self.keep:]
        protect = set()
        for _, path in kept:
            if path.name not in self._best_steps:
                # A checkpoint written before a resume: read what it names as the best once, then remember it
                saved = torch.load(path, map_location="cpu", weights_only=True)
                self._best_steps[path.name] = (saved.get("stop") or {}).get("best_step")
            if self._best_steps[path.name] is not None:
                protect.add(runlib.checkpoint_path(self.run_dir, self._best_steps[path.name]).name)
        for removed in runlib.prune_checkpoints(self.run_dir, self.keep, frozenset(protect)):
            self._best_steps.pop(removed.name, None)

    @staticmethod
    def load(path, model, optimizer, device, rule=None):
        """Restores model, optimizer and random-number state from a checkpoint and returns its TrainState.

        Args:
            path, model, optimizer, device: the checkpoint file, and the model and optimizer to fill on `device`.
            rule: the stopping rule built from this run's settings, or None; it gets the count the checkpoint saved.

        The state holds the saved reason, which ends a later fit at once, and the rule with its count. A checkpoint
        written before the NumPy state, the count and the reason were saved still loads; it gives no reason and the
        rule unchanged. weights_only=True refuses to unpickle arbitrary objects, so a tampered checkpoint cannot run code.
        """
        # 1. Restore the weights, the optimizer and the random states
        saved = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        random.setstate(saved["python_rng"])
        torch.set_rng_state(saved["torch_rng"].cpu())  # the random state must live on the CPU, whatever the device
        if saved.get("numpy_rng") is not None:
            _restore_numpy_state(saved["numpy_rng"])
        # 2. Return the position, the reason and the rule with the saved count
        return TrainState(saved["step"], saved["epoch"], saved["batch_in_epoch"], reason=saved.get("reason"),
                          rule=rule.restored(saved.get("stop")) if rule is not None else None)


class HeartbeatCallback(Callback):
    """Writes the heartbeat file at most every `every_s` seconds, and once more when finish() is called."""

    def __init__(self, path, every_s=5.0, last_checkpoint=lambda: None, clock=time.time):
        """Takes the heartbeat file's path, the least number of seconds between writes, a function that names the
        newest checkpoint, and the clock to use."""
        self.path = path
        self.every_s = every_s
        self.last_checkpoint = last_checkpoint  # a function returning the newest checkpoint name
        self.clock = clock                      # replaced in tests
        self._last_write = float("-inf")         # minus infinity, so the first step always writes

    def on_step(self, state, loss, model, optimizer):
        """Writes a "running" heartbeat when at least `every_s` seconds have passed since the last one."""
        now = self.clock()
        if now - self._last_write >= self.every_s:
            runlib.write_heartbeat(self.path, state.step, state.epoch, loss, self.last_checkpoint(), "running", now=now)
            self._last_write = now

    def finish(self, state, loss, status="done"):
        """Writes the final heartbeat with status "done" or "failed"."""
        runlib.write_heartbeat(self.path, state.step, state.epoch, loss, self.last_checkpoint(), status, now=self.clock())
