# Unified training and evaluation

One command trains and evaluates T2A/A2T retrieval for any of the four models
on Rasa Hindi, with IndicVoices Hindi as a fixed out-of-domain probe.

```bash
python models/train.py --model laion_clap                  # defaults: gender=both
python models/train.py --model voiceclap --gender female
python models/train.py --model all --seed 42
```

Run `python models/train.py --help` for the full flag list.

## Status

| Model | Runs today | Baseline (Rasa T2A R@1 / IndicVoices T2A R@1) | Blocker |
|---|---|---|---|
| `laion_clap` | yes | 0.847 / 0.133 | — |
| `voiceclap` | yes | 0.929 / 0.348 | — |
| `mga_clap` | no | 0.968 / 0.548 | `HTSAT_AudioSet_Saved_6.ckpt` |
| `slap` | no | 0.953 / 0.391 | data module + config + marker + checkpoint |

Baselines are from the committed logs (`*/train_log.txt`,
`mga_clap/outputs/.../output.txt`, `slap/logs/xps/4e404023/train_log.txt`).
SLAP's figure is its `ema predictions` space at epoch 170 of a 240-epoch run.

`python models/train.py --model <name>` reports any missing asset up front,
with the reason, rather than failing partway through.

## Prerequisites

1. **HuggingFace access.** Both `ai4bharat/Rasa` and `ai4bharat/indicvoices_r`
   are gated (auto-approve). Run `hf auth login` and accept both dataset terms.
2. **Disk.** Budget ~200 GB. Rasa Hindi is ~8–17 GB, and LAION-CLAP caches one
   `.pt` per example (~1 MB each, so ~26 GB for the 25,713-row train split).
3. **GPU.** 24 GB is the reference (MGA-CLAP states a single RTX 3090; the
   baselines above were produced on comparable hardware).

## The `--gender` flag

`--gender {male,female,both}`, default `both`.

Filters **Rasa train and Rasa test** so training and in-domain evaluation are
scored on the same population. **IndicVoices is never filtered** — holding it
constant keeps that column comparable across gender settings.

Matching is case- and whitespace-insensitive, because the on-disk spelling in
Rasa Hindi is unverified. Every run logs its before/after counts, and an empty
result is a hard error rather than a silent zero-row training set.

### Unresolved: what Rasa Hindi actually contains

Three sources in this repo disagree, and it has not yet been settled empirically:

- The root `README.md` said training on male+female is wrong for speaker
  consistency, implying the fix is to train on **one** gender.
- The current default is **both**, i.e. no gender bias in training.
- `rasa_model_comparison/rasa_model_comparison.py:35` says
  `genders = ["Male"] # Rasa Hindi has no female samples`.

If the last is right, `--gender female` will fail immediately with a message
listing the gender values actually present. That is the intended behavior, not
a bug. Note also that before this change **no model filtered by gender at all** —
all four loaded the Rasa Hindi split unmodified.

To settle it, once you have a working HF token:

```python
from common.data import gender_distribution, load_rasa
print(gender_distribution(load_rasa("train", "both")))
```

## The `--seed` flag

Omitting `--seed` preserves each model's existing behavior:

| Model | `--seed` omitted | `--seed N` |
|---|---|---|
| `laion_clap` | unseeded | seeds python/numpy/torch |
| `voiceclap` | unseeded | same |
| `mga_clap` | 20, from `settings/pretrain.yaml` | overrides to N |
| `slap` | 1, via Hydra | overrides to N |

LAION-CLAP and VoiceCLAP contain no seeding code, so their committed baselines
are **not reproducible run-to-run**. Pass `--seed` for any result you intend to
report. The seed actually used is written to the log header and into every
checkpoint.

## What is shared, and what is not

`common/` holds only what should never have differed between models:

- `data.py` — Rasa/IndicVoices loading and gender filtering
- `metrics.py` — one retrieval implementation for all four
- `logging_utils.py` — one log-line format
- `seeding.py`, `runtime.py`, `cli.py`

Each model keeps its own architecture, audio preprocessing (48 kHz / 16 kHz /
32 kHz; 10 s / 13 s windows), optimizer and precision. Those differences are the
experiment.

The metric definitions already agreed across all four — same A2T/T2A
conventions, same R@k, and `mean(1/rank)` reported as mAP (equivalent to MRR
given one relevant item per query). Only presentation differed: MGA-CLAP alone
reported R@50, and computed MedR as `floor(median)+1` over 0-indexed ranks
while the others took a torch median over 1-indexed ranks. The unified module
uses the ordinary median of 1-indexed ranks and always emits R@50.
`models/tests/test_metrics.py` checks the unified implementation against
verbatim copies of all three legacy versions.

## Known divergence, deliberately not fixed

**VoiceCLAP never clamps `logit_scale`.** LAION-CLAP calls
`model.clamp_logit_scale()` after every optimizer step; VoiceCLAP's otherwise
near-identical copy dropped that line, and its `CLAPModel` has no such method,
so the temperature can grow unbounded.

This is a real bug. It is left in place because fixing it would change
VoiceCLAP's results for a reason unrelated to the gender work, making any
delta impossible to attribute. Fix it as an isolated change if you want it.

## Why the launcher uses subprocesses

Not incidental — required:

- `laion_clap/` and `voiceclap/` both contain `clap_model.py`,
  `clap_dataset.py` and `train_clap.py`. In one process, the second model
  would silently receive the first's cached modules.
- `mga_clap/` imports its own subpackage as `from models.ase_model import ASE`,
  which collides with the top-level `models/` directory.
- `slap/` needs its own directory as cwd for Hydra config discovery and the
  `.project-root` marker.

## Tests

No GPU, no credentials, no downloads:

```bash
python models/tests/test_metrics.py   # unified metrics == legacy implementations
python models/tests/test_data.py      # gender filtering, including single-gender data
```

## SLAP's missing files

SLAP cannot run until these exist under `models/slap/`:

| Path | What it is |
|---|---|
| `src/data/rasa_dataset.py` | `RasaDataModule`. Absent from every branch. |
| `configs/data/rasa.yaml` | The `data=rasa` config group. `configs/data/` does not exist. |
| `.project-root` | Empty marker for `rootutils`. Just `touch` it. |
| `pretrained/HTSAT_AudioSet_Saved_6.ckpt` | HTS-AT AudioSet weights. Also needed by MGA-CLAP. |

The archived config at `slap/logs/xps/4e404023/.hydra/config.yaml` proves all
four existed together when the 170-epoch run happened, so the original working
tree is the best source. If `rasa_dataset.py` has to be rewritten instead, the
contract recoverable from the surviving code is:

- `batch` is `(xa, xt, descriptions)`
- `xa` is a raw **32 kHz** waveform batch, uniformly shaped (HTS-AT computes its
  own mel; `precomputed_lms: false`)
- `xt` is a dict of `input_ids` / `attention_mask` (`bert.py:62` does
  `self.model(**tokens)`)
- `__init__` must accept and store a `tokenizer`; the model injects the real HF
  tokenizer into it during `on_fit_start` (`src/models/base.py:36-38`), so
  nothing may be tokenized before then
- `val_dataloader()` must return a **list** of loaders, `[Rasa, IndicVoices]`

**Not recoverable:** the fixed audio crop length in seconds. It appears in no
config, log or comment, and it changes the HTS-AT input size — so a rewritten
data module may not reproduce the logged 0.953. For reference, VoiceCLAP uses
13 s and MGA-CLAP uses 10 s.
