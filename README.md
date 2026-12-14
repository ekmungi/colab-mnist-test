# colab-mnist-test

A small MNIST project that exercises the Jeeves Colab research workflow: write code here, check it in notebooks,
run it on a rented Google Colab machine, and keep a record of every run. The experiment is a plumbing test, not a
research question; `specs/exp-001_colab-plumbing.toml` states what is being tested.

## Where things live

One project has three places, and each place has one job.

| Place | Location on this computer | Synced with | Holds |
|---|---|---|---|
| Notes | `<vault>\01 PROJECTS\Colab MNIST Test\` | Obsidian | the plan, decisions, tasks and research notes |
| Code (this repository) | `C:\Users\<you>\Dev\colab-mnist-test\` | GitHub (public) | everything below except artifacts |
| Artifacts | `C:\Users\<you>\ResearchArtifacts\colab-mnist-test\` | Google Drive (two-way) | the generated map, every dataset, the experiments and their runs, the exports, and scratch work |

A Colab machine gets the code by cloning this public repository and reads and writes artifacts through the mounted Drive.
Nothing from the artifacts folder is ever committed, so the repository holds no data, checkpoints or patient information. Notebook
outputs are never committed either: run `python tools/strip_notebook_outputs.py` before a commit (`--check` only reports).

### This repository

| Folder or file | What it holds |
|---|---|
| Helper scripts at the root, `train.py` | `data.py`, `make_split.py`, `datastore.py`, `sourcenote.py`, `augment.py`, `models.py`, `models_extra.py`, `trainer.py`, `callbacks.py`, `checks.py`, `quicktrain.py`, `runlib.py`, `paths.py` |
| The run format | `stopping.py`, `runresult.py`, `runstart.py`, `trainformat.py`, `runanswers.py`, `runmaps.py`, `runtruths.py`, `rundata.py`, `runformat.py`, `scoring.py`, `intervals.py`: what a run folder holds, how training ends, the scores and their 95% intervals |
| The data split | `splitting.py`, `splitfolder.py`, `splitreport.py` and `make_split.py`: they write a split once, on this computer, and read it back with its checksums checked |
| The experiment files | `measures.toml` (the measures this project agreed), `measures.py`, `expcard.py`, `afterwards.py` and `rungate.py`: a run in an experiment folder starts only when the experiment's `card.json` allows it, and a test run only with the agreed targets; a card recorded afterwards for an older experiment is closed, so it takes no new run |
| `run_eval.py`, `evalrun.py` | the test script (`pipeline = "evaluate"`), the only script that reads test data, which scores finished models on test or validation data |
| `evaluation.py` | what the test script calls to describe, predict and score your data, in the MNIST version that you replace with your own |
| `specs/` | `exp-NNN_<slug>.toml`, one specification per experiment, with `exp-002_test-run.toml` as the settings of a test run, and `earlier_test_readings.toml` for test readings made before the run format, if there were any |
| `notebooks/` | `01_helpers.ipynb` (stage 2), `02_pipeline.ipynb` (stages 3 and 4) |
| `tests/`, `tools/` | unit tests; `run_notebook_local.py` runs a notebook cell by cell on this computer; `strip_notebook_outputs.py` |
| `README.md`, `docs/figures/` | the method in words; result pictures copied here by hand after review, and the diagrams the notebooks link, each a `.json` description and the `.png` drawn from it |

### Data: fetch or store

Every dataset is a folder under the artifacts folder's `data/`, holding `source.md`, `raw/` and `prepared/`. Its own
`source.md` gives its mode, and the mode says who fills `raw/`.

| Mode | Use it for | Who fills `raw/` |
|---|---|---|
| `fetch` | Public data with a direct link, such as the torchvision datasets | the data store, from the links the note lists, when `raw/` is empty |
| `store` | Data behind a login or a form, and data too large to download per machine | you, once |

`raw/` holds the files exactly as the source publishes them, and the note records a checksum and a size for each of
them. `prepared/` is the unpacked or converted copy, built from `raw/` by the project's own `prepare` function, and
it is rebuilt whenever it is empty, so it can be deleted at any time. On this computer it is kept only below 5,000
files, because Google Drive syncs every one of them: a larger set is prepared on a Colab machine's own disk instead,
and a run here that needs one stops with that reason.

In both modes every file is checked against the note before a run reads it, and a missing, changed or unlisted file
stops the run naming the file. The experiment specification's `[data] mode` and `--data-mode` still exist, but the
note decides: when either disagrees with it the run stops and names both. A dataset behind a login is downloaded by
the person who holds the login and recorded in store mode; credentials are never stored.

Write a dataset's note with `colabtool datarecord`, which downloads the links once in fetch mode or reads what you
put in `raw/`, then records the checksums.

### The data split

A split says which item of a dataset goes to training, validation or test, with every unit (what several items come from
together, such as a plate, a micrograph or a source image) whole in one part. A split is a folder that never changes,
`data/<dataset>/splits/<name>/`: `training.tsv`, `validation.tsv` and `test.tsv` (one line per item: item, unit, classes,
shown, digest), `split.json` (how it was made, the checksum of each part file and the item count) and `report.md`. It is
written once, on this computer, at stage 1, and a changed split is a new folder with a new name:

```
python make_split.py --name mnist-v1
colabtool splitcheck <artifacts>/data/MNIST/splits/mnist-v1
```

`make_split.py` has the options `--dataset`, `--target`, `--seed`, `--shown`, `--artifact-root` and `--data-mode`. It prints
the report, which names each class with fewer independent test images (units that contain the class) than the target,
40 unless `--target` says otherwise. A class below the target stops nothing; write down the choice for each one before the
first training run. In the MNIST example the test part is the published test file, fixed, and the training and validation
parts are drawn from the published training file with seed 0, 55,000 and 5,000 images. MNIST does not say which source an
image comes from, so the report shows units that cannot be identified. The digest of an MNIST image is the SHA-256 of its 784
pixel bytes. A project with its own dataset replaces `mnist_items` and `choose_parts` in `data.py` and keeps `make_split.py`;
for a file that is a whole item, the SHA-256 in the dataset's `source.md` may serve as its digest.

`[data] split` in the experiment specification names the split, and so does the `split` of each `[[evaluate.data]]` entry.
`train.py` reads only the training and validation parts, and refuses to start when the split folder or its `report.md` is
missing. The notebooks show `report.md` and print PASS when every unit is in one part.

### The artifacts folder

Everything this project produces that is not code is in that one folder, datasets included. A `<target>` level appears
only in a project with several detection tasks, listed in `TARGETS` in `paths.py`; with one task there is no target
level.

```
ResearchArtifacts/colab-mnist-test/
  project.md                    the generated map of everything below; write it with `colabtool map`, never by hand
  data/<dataset>/
    source.md                   where it came from, its mode, its licence, a checksum and size per file of raw/
    raw/                        the files exactly as downloaded or delivered
    prepared/                   the unpacked or converted copy, rebuilt from raw/
    splits/<name>/              a data split, written once by make_split.py and never changed:
                                training.tsv validation.tsv test.tsv split.json report.md
  experiments/[<target>/]
    exp-NNN/
      exp.md  findings.md       the question and conclusion; what was learned, for blog posts
      analysis/                 notebooks run on the results, tables and plots for the write-up
      run-NNN/
        config.json env.json git.txt     written once, never changed, with packages.txt, specification.toml,
        items.jsonl run.json             items.jsonl and run.json (written last, after every check passed)
        attempts.jsonl metrics_history.jsonl train.log    only appended to (run_eval.log for the test script)
        epochs/                          one small file per finished epoch, never changed
        heartbeat.json                   overwritten (latest state)
        checkpoints/                     rolling: the newest two are kept
        best.pt or final.pt              the one kept model
        predictions/                     the kept model's predictions on the validation data (or the test data)
        metrics.json DONE                written when the run ends, after metrics.json passed its check
        record.md                        written afterwards, from the results
        figures/ stdout.log              optional: made only by your own code or notebooks
  exports/[<target>/]
    models/<model id>/          a trained model packaged for use elsewhere; the id is <exp>-<run>
    inferra/                    pictures, case files and ground truth a viewer project reads
  scratch/[<target>/]           smoke-NNN runs, notebook-out/, figures/: throwaway, may be deleted
```

`runformat.py` defines the fields of `run.json` and `metrics.json`, and the Jeeves colab-research skill describes every file in
its `references/run-format.md`. Check a run folder on this computer with `colabtool runcheck <run folder> --files`.

`exp-NNN` and `run-NNN` numbers are never reused. A resume keeps its run id, and a new attempt gets a new one. A test run is never
resumed: every reading of the test data takes a new run number, also after a crash. Smoke tests live in
`scratch/[<target>/]smoke-NNN`. `paths.py` is the only place that knows where the artifacts folder is: `ARTIFACT_ROOT` if set,
otherwise the Drive folder on Colab, otherwise `~/ResearchArtifacts/colab-mnist-test` here. Nothing else builds a path: ask
`paths.py` for `run_dir`, `dataset_dir`, `raw_dir`, `prepared_dir`, `split_dir`, `model_export_dir` or `figure_dir`.

## The five-stage development pipeline

| Stage | What | Files | Gate before moving on |
|---|---|---|---|
| 1 | Helper scripts and the data split | `data.py`, `make_split.py`, `augment.py`, `models.py`, `runlib.py`, `paths.py` | `pytest` passes and the split folder is written |
| 2 | Small runs of each helper | `notebooks/01_helpers.ipynb` | The pictures look right, the split's report was shown and the checks print PASS |
| 3 | The training loop, written once | `trainer.py`, `callbacks.py` | The notebook calls `trainer.fit`; nothing is copied |
| 4 | A few epochs with logic checks | `notebooks/02_pipeline.ipynb`, `checks.py` | Restart and Run All, every check prints PASS |
| 5 | Deploy from the script | `train.py` | 200-step smoke test, checkpoint and resume, parity with the notebook |

## Run it

On this computer (CPU, small settings):

```
uv run --extra local pytest
uv run --extra local python tools/run_notebook_local.py notebooks/02_pipeline.ipynb
```

On Colab: push the code first, because the machine clones what is on GitHub. Then open `notebooks/02_pipeline.ipynb` in VS Code,
choose Select Kernel, Colab, New Colab Server, GPU, T4 (never TPU), and run the first code cell. It clones this repository into
`/content/colab-mnist-test` and mounts Drive for the artifacts; approve the Drive prompt within two minutes. A script run:

```
python train.py --spec specs/exp-001_first-experiment.toml --exp exp-001 --run-id run-001
python train.py --spec specs/exp-001_first-experiment.toml --exp scratch --run-id smoke-001 --max-steps 200
```

For a short run, `--train-limit` and `--val-limit` (or `train_limit` and `val_limit` in `[train]`) take a seeded subset of the
training and validation parts, 0 meaning the whole part; a subset never adds an item or moves one between parts. The notebooks
use `TRAIN_LIMIT` and `VAL_LIMIT` for the same purpose: 20,000 and 5,000 on Colab, 2,000 and 1,000 on this computer. Both
commands need `--spec`, so the smoke test also tries the settings of the real run. Six settings in `[train]` end a
training run: `epochs`, `watch` (`val_loss`), `wait` (5), `min_change` (0), `final_model` (`best`) and `val_every` (1).
Experiments that are compared use the same six settings. The run keeps one model, `best.pt` or `final.pt`, and scores it on
the validation data and a training sample. The training script never reads the test data.

The test script scores finished models and trains nothing:

```
python run_eval.py --spec specs/exp-002_test-run.toml --exp exp-002 --run-id run-001
```

It counts each reading of the test data before it opens the data. It needs the synced Drive folder, or a folder named with
`--artifact-root`, so that the next test run can count this reading. A test run never runs in `scratch`, whose folders may be
deleted. Its log is `run_eval.log`, and it writes `metrics.json` with one result per target (passed, failed, or not shown
either way) and `DONE`.
