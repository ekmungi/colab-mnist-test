"""Tests for trainer.fit: history shape, the reason a run ends, callbacks, losses that are not finite, and exact resume."""
import pytest

torch = pytest.importorskip("torch")

import callbacks  # noqa: E402
import models  # noqa: E402
import stopping  # noqa: E402
import trainer  # noqa: E402
from synthetic import NoisyDataset, make_dataset  # noqa: E402


def build(seed=0):
    """Returns a fresh MLP made with `seed` and an Adam optimiser for it."""
    torch.manual_seed(seed)
    model = models.MLP()
    return model, torch.optim.Adam(model.parameters(), lr=1e-3)


def loss_rule(wait=5):
    """Returns a stopping rule that watches the validation loss and waits `wait` measurements."""
    return stopping.StopRule("val_loss", "lower", wait, 0.0)


def same_weights(a, b):
    """Says whether models `a` and `b` hold exactly the same weights."""
    return all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


class Recorder(trainer.Callback):
    """Records what each epoch end and the end of training receive."""

    def __init__(self):
        """Starts with no epochs and no ends recorded."""
        self.epochs, self.ends = [], []

    def on_epoch_end(self, state, metrics, model, optimizer):
        """Records the epoch, the names of its measures and whether it was the best so far."""
        self.epochs.append((state.epoch, sorted(metrics), state.rule.last_was_best if state.rule else None))

    def on_train_end(self, state, model, optimizer):
        """Records the state at the end of training."""
        self.ends.append(state)


class BadOutput(torch.nn.Module):
    """A stand-in model whose output is not a number at a chosen training step, or whenever it is measured."""

    def __init__(self, train_step=None, when_measured=False):
        """Wraps a fresh MLP and remembers when its output should stop being a number."""
        super().__init__()
        self.inner = models.MLP()
        self.train_step, self.when_measured, self.calls = train_step, when_measured, 0

    def forward(self, x):
        """Returns the MLP's logits, turned to NaN at the chosen training step or whenever measured."""
        logits = self.inner(x)
        if self.training:
            self.calls += 1
            bad = self.calls == self.train_step
        else:
            bad = self.when_measured
        return logits * float("nan") if bad else logits


def test_fit_records_one_loss_per_step_and_one_metric_per_epoch():
    data = make_dataset(64)
    model, optimizer = build()
    history, state, reason = trainer.fit(model, optimizer, data, data, epochs=2, batch_size=16, device="cpu")
    assert len(history["step_loss"]) == 8
    assert all(len(history[k]) == 2 for k in ("train_loss", "train_acc", "val_loss", "val_acc"))
    assert history["val_epoch"] == [1, 2]
    assert state == trainer.TrainState(step=8, epoch=2, batch_in_epoch=0, reason="maximum epochs")
    assert reason == "maximum epochs"


def test_reason_is_maximum_epochs():
    data, recorder = make_dataset(64), Recorder()
    model, optimizer = build()
    _, state, reason = trainer.fit(model, optimizer, data, data, 3, 16, "cpu", callbacks=[recorder])
    assert reason == state.reason == "maximum epochs"
    assert [end.reason for end in recorder.ends] == ["maximum epochs"] and recorder.ends[0].epoch == 3


def test_reason_is_no_improvement():
    images, labels = make_dataset(64).tensors
    train_set = torch.utils.data.TensorDataset(images, labels)
    val_set = torch.utils.data.TensorDataset(images, 1 - labels)  # swapped labels: the validation loss rises as the model learns
    recorder = Recorder()
    model, optimizer = build()
    _, state, reason = trainer.fit(model, optimizer, train_set, val_set, 20, 16, "cpu", state=trainer.TrainState(rule=loss_rule(wait=2)),
                                   callbacks=[recorder])
    assert reason == state.reason == "no improvement"
    assert state.epoch == 3 and state.rule.best_epoch == 1 and state.rule.best_step == 4 and state.rule.since_best == 2
    assert [last_was_best for _, _, last_was_best in recorder.epochs] == [True, False, False]
    assert len(recorder.ends) == 1 and recorder.ends[0].reason == "no improvement"


def test_reason_is_step_limit_without_train_end():
    data, recorder = make_dataset(64), Recorder()
    model, optimizer = build()
    history, state, reason = trainer.fit(model, optimizer, data, data, 3, 16, "cpu", callbacks=[recorder], max_steps=5)
    assert reason == "step limit"
    assert state == trainer.TrainState(step=5, epoch=1, batch_in_epoch=1)  # no reason in the state, so it can be resumed
    assert len(history["step_loss"]) == 5 and recorder.ends == []


def test_unmeasured_epoch_has_no_validation_values():
    data, recorder = make_dataset(64), Recorder()
    model, optimizer = build()
    history, state, _ = trainer.fit(model, optimizer, data, data, 5, 16, "cpu", state=trainer.TrainState(rule=loss_rule(wait=0)),
                                    callbacks=[recorder], val_every=2)
    assert history["val_epoch"] == [2, 4, 5]  # the last epoch is always measured
    assert len(history["val_loss"]) == len(history["val_acc"]) == 3 and len(history["train_loss"]) == 5
    metric_names = {epoch: names for epoch, names, _ in recorder.epochs}
    assert metric_names[1] == metric_names[3] == ["train_acc", "train_loss"]
    assert metric_names[2] == ["train_acc", "train_loss", "val_acc", "val_loss"]
    last_was_best = [flag for _, _, flag in recorder.epochs]
    assert last_was_best[1] is True  # the first measurement, at epoch 2, is the best so far
    assert last_was_best[0] is False and last_was_best[2] is False  # an epoch without a measurement is never the best
    assert state.rule.since_best == sum(1 for epoch in (2, 4, 5) if epoch > state.rule.best_epoch)  # only measurements count


def test_non_finite_training_loss_raises_with_epoch_and_step():
    data = make_dataset(32)  # two steps per epoch
    torch.manual_seed(0)
    model = BadOutput(train_step=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    with pytest.raises(trainer.NonFiniteLoss) as raised:
        trainer.fit(model, optimizer, data, data, 3, 16, "cpu", eval_train=False)
    assert (raised.value.what, raised.value.epoch, raised.value.step) == ("training loss", 2, 3)
    assert all(torch.isfinite(p).all() for p in model.parameters())  # stopped before the bad loss changed the weights


def test_non_finite_validation_loss_raises_with_epoch_and_step():
    data = make_dataset(32)
    torch.manual_seed(0)
    model = BadOutput(when_measured=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    with pytest.raises(trainer.NonFiniteLoss) as raised:
        trainer.fit(model, optimizer, data, data, 3, 16, "cpu", eval_train=False)
    assert (raised.value.what, raised.value.epoch, raised.value.step) == ("validation loss", 1, 2)


def test_state_with_reason_trains_nothing():
    data, recorder = make_dataset(64), Recorder()
    model, optimizer = build()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    ended = trainer.TrainState(step=8, epoch=2, reason="no improvement", rule=loss_rule())
    history, state, reason = trainer.fit(model, optimizer, data, data, 5, 16, "cpu", state=ended, callbacks=[recorder])
    assert (state, reason) == (ended, "no improvement")
    assert all(values == [] for values in history.values())
    assert recorder.epochs == [] and recorder.ends == []
    assert all(torch.equal(before[name], value) for name, value in model.state_dict().items())


def test_callbacks_are_called_after_every_step_and_epoch():
    class Counter(trainer.Callback):
        """Counts the steps and the epochs that fit reports to its callbacks."""
        def __init__(self):
            """Starts with no steps and no epochs counted."""
            self.steps, self.epochs = [], []

        def on_step(self, state, loss, model, optimizer):
            """Records the number of the step that ended."""
            self.steps.append(state.step)

        def on_epoch_end(self, state, metrics, model, optimizer):
            """Records the number of the epoch that ended."""
            self.epochs.append(state.epoch)

    data, counter = make_dataset(32), Counter()
    model, optimizer = build()
    trainer.fit(model, optimizer, data, data, 2, 16, "cpu", callbacks=[counter])
    assert counter.steps == [1, 2, 3, 4]
    assert counter.epochs == [1, 2]


def test_eval_train_false_skips_the_training_set_metrics():
    data = make_dataset(32)
    model, optimizer = build()
    history, _, _ = trainer.fit(model, optimizer, data, data, 1, 16, "cpu", eval_train=False)
    assert history["train_acc"] == [] and len(history["val_acc"]) == 1


def test_a_run_resumed_from_a_checkpoint_matches_an_uninterrupted_run_exactly(tmp_path):
    data = make_dataset(64)
    model_a, opt_a = build()
    history_a, _, _ = trainer.fit(model_a, opt_a, data, data, 3, 16, "cpu")  # 12 steps, uninterrupted

    model_b, opt_b = build()
    saver = callbacks.CheckpointCallback(tmp_path, every=5, keep=2)
    trainer.fit(model_b, opt_b, data, data, 3, 16, "cpu", callbacks=[saver], max_steps=7)  # "crashes" at step 7

    model_c, opt_c = build(seed=99)  # a different initialisation, to prove the checkpoint restores everything
    state = callbacks.CheckpointCallback.load(tmp_path / saver.last, model_c, opt_c, "cpu")
    assert state == trainer.TrainState(step=5, epoch=1, batch_in_epoch=1)
    history_c, final, _ = trainer.fit(model_c, opt_c, data, data, 3, 16, "cpu", state=state)

    assert history_c["step_loss"] == history_a["step_loss"][5:]
    assert final.step == 12
    assert same_weights(model_a, model_c)


@pytest.mark.parametrize("every, max_steps", [(5, 7), (4, 6)])  # a checkpoint inside an epoch, and one after its last batch
def test_resume_with_augmentation_is_exact(tmp_path, every, max_steps):
    data, val = NoisyDataset(make_dataset(64)), make_dataset(32, seed=1)  # each read of an item draws new noise
    model_a, opt_a = build()
    trainer.fit(model_a, opt_a, data, val, 3, 16, "cpu")  # uninterrupted

    model_b, opt_b = build()
    saver = callbacks.CheckpointCallback(tmp_path, every=every, keep=2)
    trainer.fit(model_b, opt_b, data, val, 3, 16, "cpu", callbacks=[saver], max_steps=max_steps)  # stops at the step limit

    model_c, opt_c = build(seed=99)
    state = callbacks.CheckpointCallback.load(tmp_path / saver.last, model_c, opt_c, "cpu")
    assert state.batch_in_epoch > 0  # the resume skips batches it already trained
    trainer.fit(model_c, opt_c, data, val, 3, 16, "cpu", state=state)
    assert same_weights(model_a, model_c)
