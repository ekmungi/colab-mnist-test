"""Tests for the checkpoint and heartbeat callbacks: what a checkpoint holds, which ones are kept, and resuming from them."""
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import callbacks  # noqa: E402
import models  # noqa: E402
import runlib  # noqa: E402
import stopping  # noqa: E402
import trainer  # noqa: E402
from synthetic import make_dataset  # noqa: E402


def build(seed=0):
    """Returns a fresh MLP made with `seed` and an Adam optimiser for it."""
    torch.manual_seed(seed)
    model = models.MLP()
    return model, torch.optim.Adam(model.parameters(), lr=1e-3)


def loss_rule(wait=5):
    """Returns a stopping rule that watches the validation loss and waits `wait` measurements."""
    return stopping.StopRule("val_loss", "lower", wait, 0.0)


def rising_validation(size=64):
    """Returns a training set and a validation set with swapped labels, whose loss rises as the model learns."""
    images, labels = make_dataset(size).tensors
    # The validation labels are swapped, so the validation loss rises while the model learns and the best epoch is the first.
    return torch.utils.data.TensorDataset(images, labels), torch.utils.data.TensorDataset(images, 1 - labels)


def same_weights(a, b):
    """Says whether models `a` and `b` hold exactly the same weights."""
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


class EpochWeights(trainer.Callback):
    """Keeps a copy of the model's weights at the end of each epoch."""

    def __init__(self):
        """Starts with no weights kept."""
        self.by_epoch = {}

    def on_epoch_end(self, state, metrics, model, optimizer):
        """Keeps a copy of the model's weights under the number of the epoch that ended."""
        self.by_epoch[state.epoch] = {name: value.clone() for name, value in model.state_dict().items()}


def test_checkpoints_are_saved_at_the_interval_and_old_ones_pruned(tmp_path):
    data = make_dataset(64)
    model, optimizer = build()
    saver = callbacks.CheckpointCallback(tmp_path, every=3, keep=2)
    trainer.fit(model, optimizer, data, data, 2, 16, "cpu", callbacks=[saver])  # 8 steps: saves at 3 and 6, and at the end
    assert [s for s, _ in runlib.list_checkpoints(tmp_path)] == [6, 8]
    assert saver.last == "checkpoint-00000008.pt"


def test_load_restores_the_weights_and_returns_the_position(tmp_path):
    model, optimizer = build()
    saver = callbacks.CheckpointCallback(tmp_path)
    path = saver.save(trainer.TrainState(step=40, epoch=2, batch_in_epoch=7), model, optimizer)
    other, other_opt = build()
    for p in other.parameters():
        p.data.add_(1.0)
    state = callbacks.CheckpointCallback.load(path, other, other_opt, "cpu")
    assert state == trainer.TrainState(40, 2, 7)
    assert same_weights(model, other)


def test_best_checkpoint_survives_many_later_ones(tmp_path):
    train_set, val_set = rising_validation()
    model, optimizer = build()
    saver, weights = callbacks.CheckpointCallback(tmp_path, every=2, keep=2), EpochWeights()
    _, state, reason = trainer.fit(model, optimizer, train_set, val_set, 20, 16, "cpu",
                                   state=trainer.TrainState(rule=loss_rule(wait=6)), callbacks=[saver, weights])
    assert reason == "no improvement"
    best_step, last_step = state.rule.best_step, state.step
    assert last_step - best_step >= 20  # ten or more checkpoints were written after the best one
    assert [s for s, _ in runlib.list_checkpoints(tmp_path)] == [best_step, last_step - 2, last_step]
    best = callbacks.best_checkpoint(tmp_path, state.rule)
    assert best == runlib.checkpoint_path(tmp_path, best_step)
    saved = torch.load(best, weights_only=True)
    assert all(torch.equal(saved["model"][name], value) for name, value in weights.by_epoch[state.rule.best_epoch].items())


def test_best_checkpoint_is_none_without_a_best_or_its_file(tmp_path):
    assert callbacks.best_checkpoint(tmp_path, None) is None
    assert callbacks.best_checkpoint(tmp_path, loss_rule()) is None
    assert callbacks.best_checkpoint(tmp_path, loss_rule().update(1, 40, 0.5)) is None  # checkpoint-00000040.pt is missing


def test_resume_from_the_one_before_when_newest_is_missing(tmp_path):
    train_set, val_set = rising_validation()
    rule = loss_rule(wait=3)
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
    # 1. The uninterrupted run
    model_a, opt_a = build()
    _, state_a, reason_a = trainer.fit(model_a, opt_a, train_set, val_set, 20, 16, "cpu", state=trainer.TrainState(rule=rule),
                                       callbacks=[callbacks.CheckpointCallback(tmp_path / "a", every=3, keep=2)])
    # 2. A run whose machine is lost at step 15, and whose newest checkpoint never reached Google Drive
    run_b = tmp_path / "b"
    model_b, opt_b = build()
    trainer.fit(model_b, opt_b, train_set, val_set, 20, 16, "cpu", state=trainer.TrainState(rule=rule),
                callbacks=[callbacks.CheckpointCallback(run_b, every=3, keep=2)], max_steps=15)
    runlib.latest_checkpoint(run_b).unlink()
    # 3. The resume, from the checkpoint before it, with a new callback that has not seen the earlier checkpoints
    model_c, opt_c = build(seed=99)
    state = callbacks.CheckpointCallback.load(runlib.latest_checkpoint(run_b), model_c, opt_c, "cpu", rule=rule)
    assert state.step == 12 and state.rule.best_epoch == 1
    _, state_c, reason_c = trainer.fit(model_c, opt_c, train_set, val_set, 20, 16, "cpu", state=state,
                                       callbacks=[callbacks.CheckpointCallback(run_b, every=3, keep=2)])
    assert (reason_c, state_c.epoch, state_c.rule) == (reason_a, state_a.epoch, state_a.rule)
    assert same_weights(model_a, model_c)
    assert callbacks.best_checkpoint(run_b, state_c.rule) == runlib.checkpoint_path(run_b, state_a.rule.best_step)


def test_numpy_random_state_is_restored(tmp_path):
    model, optimizer = build()
    np.random.seed(7)
    np.random.standard_normal()  # leaves a cached Gaussian value, which is part of NumPy's state
    path = callbacks.CheckpointCallback(tmp_path).save(trainer.TrainState(step=3), model, optimizer)
    expected = (np.random.standard_normal(), np.random.random(3))
    np.random.seed(123)
    callbacks.CheckpointCallback.load(path, model, optimizer, "cpu")
    restored = (np.random.standard_normal(), np.random.random(3))
    assert restored[0] == expected[0] and np.array_equal(restored[1], expected[1])


def test_last_checkpoint_holds_the_reason(tmp_path):
    data = make_dataset(64)
    model, optimizer = build()
    saver = callbacks.CheckpointCallback(tmp_path, every=100)
    _, state, _ = trainer.fit(model, optimizer, data, data, 2, 16, "cpu", state=trainer.TrainState(rule=loss_rule()),
                              callbacks=[saver])
    last = runlib.latest_checkpoint(tmp_path)
    assert last.name == saver.last == "checkpoint-00000008.pt"
    saved = torch.load(last, weights_only=True)
    assert saved["reason"] == "maximum epochs" and saved["stop"] == state.rule.to_dict()
    other, other_opt = build(seed=5)
    loaded = callbacks.CheckpointCallback.load(last, other, other_opt, "cpu", rule=loss_rule())
    assert loaded == state  # the same position, reason and count
    _, again, reason = trainer.fit(other, other_opt, data, data, 2, 16, "cpu", state=loaded)
    assert reason == "maximum epochs" and again == state


def test_step_limit_writes_no_last_checkpoint(tmp_path):
    data = make_dataset(64)
    model, optimizer = build()
    trainer.fit(model, optimizer, data, data, 3, 16, "cpu", state=trainer.TrainState(rule=loss_rule()),
                callbacks=[callbacks.CheckpointCallback(tmp_path, every=2)], max_steps=5)
    assert [s for s, _ in runlib.list_checkpoints(tmp_path)] == [2, 4]
    assert torch.load(runlib.latest_checkpoint(tmp_path), weights_only=True)["reason"] is None


def test_old_checkpoint_without_new_fields_still_loads(tmp_path):
    model, optimizer = build()
    old = runlib.checkpoint_path(tmp_path, 40)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": 40, "epoch": 2,
                "batch_in_epoch": 7, "python_rng": random.getstate(), "torch_rng": torch.get_rng_state()}, old)
    other, other_opt = build(seed=3)
    assert callbacks.CheckpointCallback.load(old, other, other_opt, "cpu") == trainer.TrainState(40, 2, 7)
    state = callbacks.CheckpointCallback.load(old, other, other_opt, "cpu", rule=loss_rule())
    assert state == trainer.TrainState(40, 2, 7, rule=loss_rule())
    # Later checkpoints read the old one to find what it names as the best, and prune it without trouble
    saver = callbacks.CheckpointCallback(tmp_path, keep=2)
    saver.save(trainer.TrainState(step=50, epoch=2, batch_in_epoch=17, rule=loss_rule()), other, other_opt)
    saver.save(trainer.TrainState(step=60, epoch=2, batch_in_epoch=27, rule=loss_rule()), other, other_opt)
    assert [s for s, _ in runlib.list_checkpoints(tmp_path)] == [50, 60]


def test_heartbeat_is_written_at_most_once_per_interval_and_finished_with_a_status(tmp_path):
    times = iter([0.0, 1.0, 6.0, 7.0])
    beat = callbacks.HeartbeatCallback(tmp_path / "hb.json", every_s=5.0, last_checkpoint=lambda: "checkpoint-00000002.pt",
                                       clock=lambda: next(times))
    state = trainer.TrainState
    beat.on_step(state(1, 0, 1), 0.9, None, None)  # written (first call)
    beat.on_step(state(2, 0, 2), 0.8, None, None)  # skipped, only 1 s later
    assert runlib.read_heartbeat(tmp_path / "hb.json")["step"] == 1
    beat.on_step(state(3, 0, 3), 0.7, None, None)  # written, 6 s after the first
    heartbeat = runlib.read_heartbeat(tmp_path / "hb.json")
    assert heartbeat["step"] == 3 and heartbeat["last_checkpoint"] == "checkpoint-00000002.pt"
    beat.finish(state(4, 1, 0), 0.6, "done")
    assert runlib.read_heartbeat(tmp_path / "hb.json")["status"] == "done"
