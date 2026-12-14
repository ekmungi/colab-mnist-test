"""Tests that test data is read only by a test run, where it is counted: the role of every part must be the table's role.

The project's evaluation.py says which role each data part has. The test script refuses a part whose role differs
from the [evaluate] table's role before it writes anything, so a validation run cannot read the test part uncounted.

Reads: the stand-in evaluation module of eval_standin.py, and for the MNIST case the stand-in MNIST of test_data_modes.py.
Writes or returns: nothing outside pytest's temporary folders.
Used by: pytest, as part of the template's test suite.
"""
import dataclasses

import pytest

import paths
import run_eval
from eval_standin import StandIn, plates, settings, trained_model


@pytest.fixture(autouse=True)
def code(tmp_path, monkeypatch):
    """Makes tmp_path/code the project's code folder, where the readings listed by hand are kept."""
    folder = tmp_path / "code"
    (folder / "specs").mkdir(parents=True)
    monkeypatch.setattr(paths, "project_root", lambda: folder)
    monkeypatch.delenv("ARTIFACT_ROOT", raising=False)
    return folder


class OtherRole(StandIn):
    """A stand-in evaluation module whose describe gives every part the role `role`, whatever the table says."""

    def __init__(self, data, role):
        """Keeps the invented data and the role every described part gets."""
        super().__init__(data)
        self.role = role

    def describe(self, table, root):
        """Returns the stand-in's parts, each with the role this stand-in was given."""
        return [dataclasses.replace(part, role=self.role) for part in super().describe(table, root)]


def start(tmp_path, text, project, *, exp="exp-002", run_id="run-001"):
    """Writes the settings file and runs run_eval.run with the artifacts folder tmp_path/art; returns its metrics."""
    spec = tmp_path / "spec.toml"
    spec.write_text(text, encoding="utf-8")
    argv = ["--spec", str(spec), "--exp", exp, "--run-id", run_id, "--artifact-root", str(tmp_path / "art")]
    return run_eval.run(run_eval.parse_args(argv), project, say=lambda message: None)


@pytest.mark.parametrize("table_role, part_role, exp, run_id", [("validation", "test", "scratch", "smoke-001"),
                                                                ("test", "validation", "exp-002", "run-001")])
def test_a_part_described_in_another_role_is_refused_before_any_write(tmp_path, table_role, part_role, exp, run_id):
    model = trained_model(tmp_path / "art")
    project = OtherRole({("plates", "holdout"): plates()}, part_role)
    text = settings([model], role=table_role, data=(("plates", "holdout"),))
    with pytest.raises(SystemExit, match=f"role.*{part_role}"):
        start(tmp_path, text, project, exp=exp, run_id=run_id)
    assert not paths.run_dir(exp, run_id, tmp_path / "art").exists()
    assert project.loaded == [] and project.scored == 0


def test_a_validation_run_on_the_mnist_test_part_is_refused_and_opens_no_test_image(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    import data
    import evaluation
    import models
    import runstart
    from test_data_modes import stored_mnist  # a stand-in MNIST of 6 training and 4 test images

    # 1. A model file, and a spy on the function that loads the test images
    root = tmp_path / "art"
    stored_mnist(root / "data")
    torch.save(models.build_model("mlp").state_dict(), root / "m.pt")
    model = {"name": "m", "architecture": "mlp", "source": "made here", "file": "m.pt",
             "sha256": runstart.sha256_of(root / "m.pt")}
    calls = []
    monkeypatch.setattr(data, "load_test_data", lambda *a, **k: calls.append("load_test_data"))
    # 2. role = "validation" on the part "test", as a trial in scratch: refused, and nothing is read or written
    text = settings([model], role="validation", data=(("MNIST", "test"),))
    with pytest.raises(SystemExit, match="test"):
        start(tmp_path, text, evaluation, exp="scratch", run_id="smoke-001")
    assert calls == []
    assert list(root.rglob("run.json")) == []
