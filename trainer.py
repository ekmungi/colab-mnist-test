"""The one training loop shared by the notebook and train.py, with exact resume, written rules that end a run, and callbacks.

Because both the notebook and the script call fit(), a loop that works in the notebook is the loop that runs in the script.

Reads: the model, optimizer, datasets, settings and callbacks passed to fit, and a TrainState when resuming; the state
can carry the stopping rule (stopping.StopRule) whose count a checkpoint saved.
Writes or returns: the trained model (changed in place), the history of losses and accuracies, the final TrainState
and the reason the run ended ("maximum epochs", "no improvement" or "step limit"); the callbacks write the
checkpoints and the heartbeat. A loss that is not a finite number raises NonFiniteLoss.
Used by: notebooks/02_pipeline.ipynb (the training cell), train.py, callbacks.py (TrainState and Callback), and
tests/test_trainer.py, test_callbacks.py and test_parity.py.
"""
import dataclasses
import math
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import quicktrain
from stopping import StopRule, end_reason, is_measured


@dataclasses.dataclass(frozen=True)
class TrainState:
    """Where training stands: the global step, the epoch counted from 0, the batches already done in that epoch, the
    reason the run ended (None while it goes on) and the stopping rule with its count (None when there is no rule)."""

    step: int = 0
    epoch: int = 0
    batch_in_epoch: int = 0
    reason: str | None = None
    rule: StopRule | None = None


class NonFiniteLoss(RuntimeError):
    """Raised when a loss is "not a number" or infinite, because training on it would damage the model.

    Attributes:
        what: "training loss" or "validation loss".
        epoch: the epoch in which it happened, counted from 1, as in the epoch files and the history.
        step: the global step, counted from 1: the step whose loss it was, or the last step before the validation.
    """

    def __init__(self, what, epoch, step, value):
        """Takes which loss it was, the epoch counted from 1, the global step and the value itself."""
        super().__init__(f"the {what} is {value} at epoch {epoch}, step {step}; the run stops, because training on it "
                         "would damage the model")
        self.what = what
        self.epoch = epoch
        self.step = step


class Callback:
    """Base class for hooks; override the ones you need. Each hook receives the current TrainState."""

    def on_step(self, state, loss, model, optimizer):
        """Called after every optimizer step with the training loss of that step."""

    def on_epoch_end(self, state, metrics, model, optimizer):
        """Called after every epoch with a dict of train_loss and train_acc (when measured), and val_loss and val_acc
        on the epochs whose validation data is measured; state.rule holds the rule after this epoch."""

    def on_train_end(self, state, model, optimizer):
        """Called once when the maximum or the stopping rule ends training, with the reason in state.reason.

        Not called at the step limit, so that a short trial can still be resumed."""


@dataclasses.dataclass(frozen=True)
class _Loop:
    """The parts of one fit() call that stay the same while it runs, so the helpers need only this and the state."""

    model: torch.nn.Module
    optimizer: torch.optim.Optimizer
    train_set: object
    batch_size: int
    device: object
    seed: int
    callbacks: tuple
    max_steps: int
    step_sleep: float
    history: dict
    start_states: tuple  # the random states at the start of fit, set again after the batches a resume skips


def epoch_loader(train_set, batch_size, seed, epoch):
    """Returns the loader for one epoch; the shuffle depends only on seed and epoch, so a resumed run sees the same order."""
    return DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed + epoch))


def _random_states():
    """Returns the Python, NumPy and torch random states, to be set again with _set_random_states."""
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def _set_random_states(states):
    """Sets the Python, NumPy and torch random states returned by _random_states."""
    python_state, numpy_state, torch_state = states
    random.setstate(python_state)
    np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state)


def fit(model, optimizer, train_set, val_set, epochs, batch_size, device, seed=0, state=None,
        callbacks=(), max_steps=0, step_sleep=0.0, eval_train=True, *, val_every=1):
    """Trains model until a written rule ends the run, starting from `state` when resuming; returns (history, state, reason).

    Args:
        model, optimizer: the model and its optimizer, already on `device`; a resumed run passes ones loaded from a checkpoint.
        train_set, val_set: map-style datasets.
        epochs: the maximum number of epochs, counting epochs already done in `state`.
        batch_size, seed: the shuffle of epoch k depends on seed + k only.
        state: a TrainState to resume from, or None to start at step 0. Its `rule` is the stopping rule (None for no
            rule); a state that already holds a reason returns at once without training.
        callbacks: Callback objects called after each step, after each epoch and at the end of training.
        max_steps: stop after this global step (0 = no limit); used by short trials. The reason is then "step limit",
            the returned state holds no reason and on_train_end is not called, so the trial can be resumed.
        step_sleep: seconds to sleep after each step, to make a short run last longer.
        eval_train: also measure loss and accuracy over the whole training set at each epoch end.
        val_every: measure the validation data every `val_every` epochs; the last epoch is always measured.

    The history holds "step_loss" (one value per step taken in this call), one value per epoch for "train_loss" and
    "train_acc", and for the measured epochs only, in the same order, "val_epoch", "val_loss" and "val_acc".
    Raises NonFiniteLoss when a training or validation loss is not a finite number.
    """
    # 1. Start from the given state, or from step 0; a run that already ended trains nothing
    state = state or TrainState()
    history = {"step_loss": [], "train_loss": [], "train_acc": [], "val_epoch": [], "val_loss": [], "val_acc": []}
    if state.reason is not None:
        return history, state, state.reason
    if val_every < 1:
        raise ValueError(f"val_every must be at least 1, got {val_every}")
    loop = _Loop(model, optimizer, train_set, batch_size, device, seed, tuple(callbacks), max_steps, step_sleep,
                 history, _random_states())
    measure = {"train": DataLoader(train_set, batch_size=1000) if eval_train else None,  # measuring only, so large
               "val": DataLoader(val_set, batch_size=1000)}                               # batches and no shuffle
    # A state at the end of an epoch may already have reached the end, as after a checkpoint of the final epoch
    reason = None if state.batch_in_epoch else end_reason(state.epoch, epochs, state.rule)
    model.train()
    while reason is None:
        # 2. Train on the rest of this epoch; the step limit ends the call without ending the training
        state, limited = _train_epoch(loop, state)
        if limited:
            return history, state, "step limit"
        # 3. End the epoch: measure, update the rule, let the callbacks write the epoch's numbers and checkpoint
        state = _end_epoch(loop, measure, state, epochs, val_every)
        reason = end_reason(state.epoch, epochs, state.rule)
    # 4. Save the reason in the state and let the callbacks write the last checkpoint
    state = dataclasses.replace(state, reason=reason)
    for callback in loop.callbacks:
        callback.on_train_end(state, model, optimizer)
    return history, state, reason


def _train_epoch(loop, state):
    """Trains the batches of the current epoch that are not done yet; returns (state, True when the step limit was reached)."""
    skip = state.batch_in_epoch
    for index, (x, y) in enumerate(epoch_loader(loop.train_set, loop.batch_size, loop.seed, state.epoch)):
        # 1. Skip the batches trained before the checkpoint. Loading them used random numbers, as a random image
        #    change does, so the random states of the start are set again after the last one.
        if index < skip:
            if index == skip - 1:
                _set_random_states(loop.start_states)
            continue
        # 2. Take one step; a loss that is not finite stops the run before it can change the weights
        x, y = x.to(loop.device), y.to(loop.device)
        loop.optimizer.zero_grad()
        loss = F.cross_entropy(loop.model(x), y)
        value = loss.item()
        if not math.isfinite(value):
            raise NonFiniteLoss("training loss", state.epoch + 1, state.step + 1, value)
        loss.backward()
        loop.optimizer.step()
        state = dataclasses.replace(state, step=state.step + 1, batch_in_epoch=index + 1)
        loop.history["step_loss"].append(value)
        if loop.step_sleep:
            time.sleep(loop.step_sleep)
        # 3. Let the callbacks act on the step: a checkpoint, a heartbeat
        for callback in loop.callbacks:
            callback.on_step(state, value, loop.model, loop.optimizer)
        if loop.max_steps and state.step >= loop.max_steps:
            return state, True
    return state, False


def _end_epoch(loop, measure, state, epochs, val_every):
    """Measures the epoch just finished, updates the stopping rule, calls on_epoch_end and returns the new state."""
    # 1. Count the epoch as finished, and measure the whole training set when asked
    state = dataclasses.replace(state, epoch=state.epoch + 1, batch_in_epoch=0)
    metrics, rule = {}, state.rule
    if measure["train"] is not None:
        metrics["train_loss"], metrics["train_acc"] = quicktrain.evaluate(loop.model, measure["train"], loop.device)
        loop.history["train_loss"].append(metrics["train_loss"])
        loop.history["train_acc"].append(metrics["train_acc"])
    # 2. Measure the validation data on measured epochs only, and let the rule judge the watched value
    if is_measured(state.epoch, epochs, val_every):
        metrics["val_loss"], metrics["val_acc"] = quicktrain.evaluate(loop.model, measure["val"], loop.device)
        if not math.isfinite(metrics["val_loss"]):
            raise NonFiniteLoss("validation loss", state.epoch, state.step, metrics["val_loss"])
        for name in ("val_loss", "val_acc"):
            loop.history[name].append(metrics[name])
        loop.history["val_epoch"].append(state.epoch)
        rule = rule.update(state.epoch, state.step, metrics[rule.watch]) if rule is not None else None
    elif rule is not None:
        rule = dataclasses.replace(rule, last_was_best=False)  # an epoch without a measurement is never the best
    state = dataclasses.replace(state, rule=rule)
    # 3. Let the callbacks write the epoch's numbers and, after them, a checkpoint
    for callback in loop.callbacks:
        callback.on_epoch_end(state, metrics, loop.model, loop.optimizer)
    return state
