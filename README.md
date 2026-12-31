# PhonoEEG-Verify

**Checking the reliability of EEG data and imagined speech decoding**

PhonoEEG-Verify helps researchers check whether the brain signals used in an experiment are the signals they intended to analyse. It was developed for a study of imagined speech: the ability to distinguish speech sounds from brain activity when a person imagines speaking without producing audible speech.

An EEG experiment records brain activity continuously. Researchers then extract short sections of the recording around individual trials. If these sections start at the wrong time, contain repeated data, or share the same recorded samples between model training and testing, the results may be misleading. A high classification score alone cannot establish that a model has learned the intended speech information.

This study investigates how such problems affect the reliability of speech decoding. The accompanying software helps researchers locate the original recording segments, identify timing inconsistencies and repeated or overlapping data, and review which trials need attention before an analysis is trusted. It can also produce a separate corrected event table when independent timing evidence supports an adjustment. It never changes the original EEG recordings.

The software is written in Python, runs locally on a CPU and does not require a large language model, deep learning or a GPU. Although the study focuses on speech, the core checks can also be applied to other EEG experiments when compatible recording and trial files are available.

[Research manuscript](manuscript/article.md) · [Study methods](docs/study.md) · [Example audit report](docs/example/report.html) · [Release notes](CHANGELOG.md)

![PhonoEEG-Verify graphical abstract](docs/figures/graphical_abstract.png)

## Contents

- [What the study found](#what-the-study-found)
- [Installation](#installation)
- [Part I — Reproduce the study](#part-i--reproduce-the-study)
- [Part II — Use the tool on your own EEG data](#part-ii--use-the-tool-on-your-own-eeg-data)
- [Repository structure](#repository-structure)
- [Limitations, data and citation](#limitations-data-and-citation)

## What the study found

The research began with a public Mandarin imagined-speech dataset (MSEEG) and subsequently examined three independent speech datasets: 3M-CPSEED, Kara One and UGR-MINDVOICE.

![Summary of observed and controlled changes in decoding performance](docs/figures/Fig13_synthesis.png)

| Research question | Main observation |
|---|---|
| RQ1 — Were the correct parts of the recording extracted? | 944 of 3,393 exported MSEEG trials started earlier than expected. The offsets matched preceding recording concatenation boundaries. Reconstructing the windows changed balanced accuracy by +0.86 percentage points (95% interval −4.23 to +6.51, 714 matched trials). |
| RQ2 — Can the model distinguish B and F in new speech contexts? | Balanced accuracy was 51.90% (48.15–55.08%, 764 trials) when both the recording block and vowel were held out. Chance is 50% for the binary comparison. |
| RQ2.3 — Does a different decoding method help? | Among 22 configurations, the highest observed balanced accuracy was 54.40% (beta-band covariance). All 21 paired intervals for differences from the reference included zero. This does not establish a superior model. |
| RQ3 — Could experimental structure explain the predictions? | Adding EEG to metadata changed balanced accuracy by +3.47 points (−1.65 to +8.25). Listening-phase results were sensitive to filtering; listening-to-imagery transfer was close to chance. |
| RQ4 — Does decoding transfer to unseen tones? | Holding out both block and tone yielded 48.18%; holding out block, tone and vowel yielded 52.11%. Evidence for robust transfer remained limited. |
| RQ5 — Do the checks and their consequences extend to other datasets? | Across 48 recording IDs, the basic controlled benchmark detected 1,152/1,152 injected determinate faults, recovered 720/720 simple shifts, flagged none of 144 intact controls and abstained on 144 ambiguous copies. Equivalent enhanced MNE and Neo checks matched these outcomes. More complex errors were harder to resolve. |

A separate controlled experiment showed why these checks matter: copying about 10% of held-out trials into training increased apparent balanced accuracy by 4.61 points in Kara One (six eligible participants) and 5.40 points in UGR-MINDVOICE (15 participants). These copies were deliberately injected, not evidence that the original dataset authors contaminated their models. Restoring the original independent training sets recovered the reference predictions in that experiment.

Balanced accuracy gives equal weight to each class; percentage points express an absolute difference between percentages. The intervals above describe uncertainty, and the model comparisons are exploratory. The findings do not show that correcting timing always improves decoding or that exact sample matching establishes the physical onset of imagined speech.

See [full estimates](results/estimates.csv), [22-model comparison](docs/robustness.md), [external validation](docs/validation.md), [extended decoding experiments](docs/extension.md) and [figure legends](docs/figures.md).

## Installation

### Option A: full research environment (recommended for reproducing the article)

Requirements: Git, 64-bit Python 3.12, and a terminal. VS Code with the Python and Jupyter extensions is recommended for notebooks. An internet connection is needed for installation. The included results can be inspected without downloading EEG recordings.

**1. Download the repository.** Open PowerShell (Windows), or a terminal (Linux/macOS), in the folder where you want to keep the project:

```sh
git clone https://github.com/tiagosoutorocha-neuro/PhonoEEG-Verify.git
cd PhonoEEG-Verify
git checkout v0.3.0
```

The tag pins the software and released results used for this guide. If you already have the repository, open its root (the folder containing `run.py`) instead. Do not switch branches with uncommitted work. GitHub's ZIP download of the [tagged version](https://github.com/tiagosoutorocha-neuro/PhonoEEG-Verify/tree/v0.3.0) is also sufficient.

**2. Create the environment and install the dependencies.** On Windows PowerShell:

```powershell
.\setup.ps1
$Python = (Resolve-Path '.\.venv312\Scripts\python.exe').Path
& $Python --version
```

If local script execution is disabled, use these manual commands rather than changing the system-wide execution policy:

```powershell
py -3.12 -m venv .venv312
$Python = (Resolve-Path '.\.venv312\Scripts\python.exe').Path
& $Python -m pip install -r requirements-rq5.txt .
& $Python -m pip check
```

On Linux or macOS:

```bash
python3.12 -m venv .venv312
source .venv312/bin/activate
python -m pip install -r requirements-rq5.txt .
python -m pip check
```

All the remaining examples use PowerShell from the repository root. On Linux/macOS with the environment activated, replace `& $Python` with `python` and use forward slashes in paths. Run commands in order and stop if one reports an error.

### Option B: install only the reusable audit tool

If you only need to inspect a new recording, Python 3.11 or later is supported. From the repository root, in an activated virtual environment:

```sh
python -m pip install .
phono-verify --help
phono-review --help
```

This installs the lightweight package (NumPy and pandas dependencies), without the complete research environment. Release 0.3.0 deliberately retains the 0.2.0 audit core to preserve the original benchmark checksums; the `phono-verify --version` command therefore reports the core version. Use `python -m phono_verify` or `python -m phono_review` as an alternative to the installed commands. For standalone installations, place input and output paths explicitly as described in Part II. The full study notebooks and benchmarks require Option A.

## Part I — Reproduce the study

Choose the level of reproduction you need:

| Level | What is repeated? | EEG downloads? |
|---|---|---|
| A. Offline verification | Verify included results and reproduce tables, figures and notebook displays | No |
| B. MSEEG signal-level analysis | Obtain original recording files, reconstruct windows, repeat model fitting and temporal checks | Yes |
| C. External validation | Repeat checks and sensitivity experiments on independent datasets | Yes |
| D. Computational benchmark | Measure timing and memory on your machine using synthetic recordings | No |

### A. Verify and reproduce the released results offline

**Step A1 — Run the verification suite.** In the research environment:

```powershell
$Python = (Resolve-Path '.\.venv312\Scripts\python.exe').Path
& $Python check_project.py
& $Python -m rq5plus check
& $Python -m evaluation.verify
```

The checks cover the software tests, source-coordinate map, main MSEEG estimates, model comparisons, and the supplied external results. They verify stored evidence and recompute selected statistics; they do not constitute a fresh analysis of original recordings.

**Step A2 — Run the notebooks in VS Code.** Open the repository folder. Open a notebook from `notebooks/`, select **Select Kernel → Python Environments**, and choose the interpreter in `.venv312/Scripts/python.exe` (Windows) or `.venv312/bin/python` (Linux/macOS). Restart the kernel and select **Run All**.

| Notebook | What it does |
|---|---|
| [MSEEG.ipynb](notebooks/MSEEG.ipynb) | Main study, model comparison and consolidated results |
| [RQ5.ipynb](notebooks/RQ5.ipynb) | External technical checks and decoding sensitivity |
| [Benchmark.ipynb](notebooks/Benchmark.ipynb) | Computational cost and optional local benchmark |
| [Tutorial.ipynb](notebooks/Tutorial.ipynb) | Practical example of the audit and how to interpret its output |

Alternatively, evaluate the project notebook cells from the terminal:

```powershell
& $Python -m evaluation.notebooks
```

**Step A3 — Rebuild the article's tables and figures.**

```powershell
& $Python -m manuscript.tables
& $Python -m manuscript.figures
& $Python -m manuscript.supplement
& $Python -m evaluation.figures
```

Look for regenerated outputs under `outputs/manuscript/` and `outputs/final/`. The reference tables in `results/` and the released figures in [`docs/figures/`](docs/figures/) are already included. Locally generated outputs do not replace the frozen evidence. Fonts and rendering can differ between platforms.

### B. Repeat the MSEEG signal-level analysis

**Step B1 — Retrieve the original data and check their integrity.** The study uses MSEEG version 1 ([Zenodo record](https://doi.org/10.5281/zenodo.10797879)), not an unspecified later release. The next command explicitly downloads the files needed for the imagined-speech analysis (including ten continuous SET/FDT pairs), reuses verified files in `data/`, and checks the publisher's MD5 digests.

```powershell
& $Python run.py fetch --scope all
& $Python run.py inventory
```

Inspect `outputs/inventory.json`. Resolve missing or unverified files before proceeding. Allow sufficient disk space for both the recordings and extracted arrays. The derived epoch map is already included in `annotations/epochs.csv.gz`.

**Step B2 — Test the computer and perform the main analyses.** The CPU-based pipeline uses a balanced worker profile. A ceiling of four workers is a conservative starting point; use two or one on a lower-memory or shared machine. The benchmark can select fewer workers. Run stages individually rather than simultaneously.

```powershell
& $Python run.py bench --max-workers 4
& $Python run.py epochs --max-workers 4
& $Python run.py continuous --max-workers 4
```

Keep the output folders printed by each stage. `epochs` analyses the original concordant subset, while `continuous` reconstructs windows from the continuous recordings. Leave amplitude thresholds disabled unless physical units have been independently confirmed. Do not use the optional `--unit-uv` flag without that confirmation.

**Step B3 — Independently check the source signals.** Replace `RUN_ID` with the actual identifier reported by the completed continuous stage. Use a fresh, timestamped audit directory.

```powershell
$Run = '.\outputs\continuous\RUN_ID'
$Audit = Join-Path 'outputs' ('audit-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $Python audit_temporal.py trace --results $Run --out $Audit
& $Python audit_temporal.py mseeg-raw --results $Run --out $Audit --workers 2
```

This compares the recorded timing evidence and independently rereads the signal windows. Review participant coverage and the source checks before interpreting the results.

**Step B4 — Repeat the robustness analysis.** The repository retains summaries of all 22 configurations. The following commands verify the frozen consolidation, rebuild the archived model summary from the completed continuous run and refit the additional configurations against that run:

```powershell
& $Python -m manuscript.consolidated
$Dest = Join-Path 'outputs' ('archived-rq23-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $Python -m manuscript.robustness --run $Run --rebuild $Dest
& $Python -m manuscript.refit --run $Run --workers 4
```

Consult the [detailed reproduction guide](docs/reproduction.md) to regenerate the main snapshot and consolidate the two completed model runs in a new directory. The historical `focal`, `pilot` and `offline` comparisons need the original local pilot archive, which is not distributed here. They are not prerequisites for the public offline verification or the continuous reconstruction. Keep historical results separate from freshly fitted ones.

### C. Repeat the external validation and decoding sensitivity

The three independent datasets are [3M-CPSEED](https://openneuro.org/datasets/ds006465/versions/2.0.0), [Kara One](https://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html) and [UGR-MINDVOICE](https://digibug.ugr.es/handle/10481/111524). The full technical benchmark uses 19, 14 and 15 recording IDs, respectively. The downstream decoding analyses use task-specific eligibility rules and smaller cohorts where appropriate.

**Step C1 — Review the data terms.** In particular, Kara One is restricted to eligible academic non-profit use. Read the [source terms](docs/validation.md#sources-and-terms) before requesting a replay. The main external replay requests approximately 33 GB; keep at least 35 GB free for its cache and allow additional space for other experiments and outputs. Do not publish the recordings or local caches.

**Step C2 — Replay the extended technical evaluation.** Only if you meet the source conditions:

```powershell
& $Python -m rq5plus replay --academic-use --workers 2
```

Use `fetch` instead of `replay` if you only want to populate and verify the cache. The default cache is `data_external/rq5_v2/`. The replay checks source digests and compares regenerated results with the released snapshot. Increasing to four workers is optional; resolve any source or numerical discrepancy instead of replacing the reference results.

**Step C3 — Repeat the additional external decoding experiments.** After the source replay or cache fetch, use the Kara One cache. The UGR command requests only the necessary records and metadata. The following output directories must be fresh for a new run.

```powershell
& $Python -m evaluation.ugr data_external/ugr --workers 2
& $Python -m evaluation.decoding ugr data_external/ugr outputs/ugr
& $Python -m evaluation.intervention outputs/ugr
& $Python -m evaluation.exposure ugr data_external/ugr outputs/ugr outputs/ugr

& $Python -m evaluation.decoding kara data_external/rq5_v2/kara outputs/kara
& $Python -m evaluation.intervention outputs/kara
& $Python -m evaluation.exposure kara data_external/rq5_v2/kara outputs/kara outputs/kara
```

The experiments introduce known shifts, jitter, label changes and shared test samples to assess their effects. The low-exposure analysis tests whether protecting the original training/test separation recovers the reference predictions. Compare regenerated outputs with `results/final/`; do not treat deliberate contamination as a valid decoding score. See [experiment definitions and exclusions](docs/extension.md) and [the replay guide](docs/reproduction.md).

### D. Repeat the computational benchmark

With the full environment installed, choose a new output directory. Start with the smaller workload before running the full benchmark:

```powershell
& $Python -m evaluation.cost outputs/benchmark-quick --quick
& $Python -m evaluation.cost outputs/benchmark-full
```

Inspect `benchmark_runs.csv`, `benchmark_summary.csv` and `environment.json` in the output directory. They contain execution times, peak process memory, throughput and software/hardware details for equivalent operations. Expect different timings on different computers. The published benchmark is in [`results/final/cost/`](results/final/cost/), and the protocol is described in [the extension guide](docs/extension.md).

## Part II — Use the tool on your own EEG data

### Step 1 — Try a complete example before using real recordings

From the repository root with the full environment installed:

```powershell
$Python = (Resolve-Path '.\.venv312\Scripts\python.exe').Path
$Example = Join-Path 'outputs' ('examples-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $Python -m evaluation.examples $Example
Start-Process (Join-Path $Example 'synthetic/audit/report.html')
```

No download is required. The example contains artificial EEG-like signals and known errors, as well as coordinate-based examples derived from public datasets. The synthetic report identifies five of six trials for review. One independently approved event adjustment is demonstrated; the recheck still shows an unresolved overlap between training and testing. This is intentional.

The [included HTML report](docs/example/report.html) can also be downloaded and opened locally in a browser without running Python. The [Tutorial notebook](notebooks/Tutorial.ipynb) walks through the example.

### Step 2 — Prepare your EEG and event files

Keep original files unchanged and work with copies. Use one continuous recording per audit (not a concatenation of different participants). Export the continuous signal and the already-extracted trials into NumPy arrays (`.npy`) using your existing EEG software or Python pipeline. The tool does not automatically convert every native EEG format.

| File | Required information |
|---|---|
| `signal.npy` | Continuous recording with shape `(channels, samples)` |
| `epochs.npy` | Independently exported trials with shape `(trials, channels, samples)` |
| `events.csv` | One row per exported trial with `id`, `epoch_index` and `expected_start` |
| `boundaries.csv` (optional) | Column `boundary_sample`: first sample after each recording break |

Use the same channel order, sampling rate, data type, units, reference and preprocessing for both arrays. If the stored trials were filtered, the continuous source must have the corresponding representation. Exact comparison cannot reliably locate material that has been transformed differently. Derive expected trial starts from event records independently of the stored windows whenever possible. Do not generate both sides from the same potentially wrong coordinate and treat agreement as independent validation.

For example, at a sampling rate of 500 Hz, an event table for three half-second windows could look like this. Trial T02 deliberately contains a disagreement between the declared sample and onset:

```csv
id,epoch_index,expected_start,expected_length,onset,split
T01,0,500,250,1.0,train
T02,1,1500,250,2.97,test
T03,2,1750,250,3.5,test
```

`epoch_index` is the zero-based position in `epochs.npy`; trial IDs must be unique. `expected_start` is the zero-based recording sample. `expected_length`, `onset` (in seconds) and `split` are optional. The optional onset must represent the start of the audited window on the same recording time base, not an unadjusted cue time when the window begins later. Use the actual sampling rate and consistent timing conventions. All stop indices are exclusive.

Place the four files in a local folder such as `data/my_recording/`, which is excluded from Git by default.

### Step 3 — Run the audit

Use the report interface in the installed environment. Set `--fs` to the actual sampling rate (500 is an example). Omit `--boundaries` if no boundary file is available.

```powershell
$InputDir = '.\data\my_recording'
$Report = Join-Path 'outputs' ('my-audit-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $Python -m phono_review `
    --signal (Join-Path $InputDir 'signal.npy') `
    --epochs (Join-Path $InputDir 'epochs.npy') `
    --events (Join-Path $InputDir 'events.csv') `
    --boundaries (Join-Path $InputDir 'boundaries.csv') `
    --fs 500 --out $Report
Start-Process (Join-Path $Report 'report.html')
```

For a lightweight installation from Option B, activate its environment and replace `& $Python -m phono_review` with `phono-review`. Use a new output directory for each run. For a machine-readable audit without an HTML report, use `phono-verify audit` with the same file arguments (without reference or approval options).

### Step 4 — Understand the output

| Output file | What to use it for |
|---|---|
| `report.html` | Readable overview and trial-by-trial results, including recommended next checks |
| `review_queue.csv` | Prioritize unresolved or displaced trials, clock conflicts and training/test conflicts |
| `evidence.csv` | Inspect declared and observed sample positions, signed offsets, match status, relevant hashes and flags |
| `source_groups.csv` | Find groups of windows sharing samples; keep each verified group in the same model-validation fold |
| `summary.json` | Record counts, sampling rate and input file hashes for reproducibility |
| `proposed_corrections.csv` | Review independently corroborated event changes (only with reference evidence) |
| `corrected_events.csv`, `recheck/` | Review the separately saved event table and its repeated audit (only when an eligible correction is explicitly applied) |

Example interpretations:

| Observation | What it means | Recommended action |
|---|---|---|
| `agree` | The stored trial matches a unique segment at the declared position | Confirm the event timing against acquisition records; sample agreement alone does not establish physical onset |
| `shifted`, offset −15 samples at 500 Hz | The unique matching segment begins 30 ms earlier than declared | Check index conventions, clocks, recording breaks and independent event logs before adjusting any metadata |
| `ambiguous` or `unmatched` | No unique exact source can be established | Quarantine for review; check repeated content, units, filtering and channel order; do not guess a position |
| `boundary_crossing` | The requested window intersects a declared recording break | Inspect the break and re-extract or exclude the trial using verified timing |
| `split_conflict=True` | Windows assigned to different partitions share samples, directly or through linked windows | Rebuild the split using verified source groups and retrain the model |
| `conflict=True` | The time and sample fields disagree by more than half a sample | Inspect the sampling rate and independent synchronization evidence |

The signed offset is **observed minus expected start** in the generic tool. The MSEEG study reports the displacement needed to reconstruct the original window, using the opposite sign convention. A provisional source group is not proof of independence, and nearby non-overlapping windows may still be statistically dependent.

### Step 5 — Correct verified event metadata, then audit again

Only correct a coordinate after checking independent timing evidence, such as an acquisition log. Prepare a CSV containing `id`, `verified_start`, `source` and `approved`. The example below is illustrative: replace it with your own independently supported decision.

```csv
id,verified_start,source,approved
T02,1485,independent acquisition log,no
```

Save it as `data/my_recording/reviewed.csv`. First generate proposals without modifying event metadata:

```powershell
$Ref = Join-Path $InputDir 'reviewed.csv'
$Proposal = Join-Path 'outputs' ('proposal-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $Python -m phono_review --signal (Join-Path $InputDir 'signal.npy') `
    --epochs (Join-Path $InputDir 'epochs.npy') --events (Join-Path $InputDir 'events.csv') `
    --boundaries (Join-Path $InputDir 'boundaries.csv') --fs 500 `
    --reference $Ref --out $Proposal
```

Inspect `proposed_corrections.csv`. A proposal requires a unique shifted match at the independently verified position and agreement with any supplied onset. In the illustrative table, 2.97 seconds corresponds to sample 1485 at 500 Hz. The proposal can qualify only if the stored trial uniquely matches that position and the independent acquisition log corroborates it. Do not alter onset simply to force agreement. Once an actual eligible proposal has been reviewed, mark its `approved` field `yes` and run the command again with `--apply` and a new output path:

```powershell
$Approved = Join-Path 'outputs' ('approved-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $Python -m phono_review --signal (Join-Path $InputDir 'signal.npy') `
    --epochs (Join-Path $InputDir 'epochs.npy') --events (Join-Path $InputDir 'events.csv') `
    --boundaries (Join-Path $InputDir 'boundaries.csv') --fs 500 `
    --reference $Ref --apply --out $Approved
```

The software writes an eligible event-coordinate change to a separate file and audits it again under `recheck/`. It changes only `expected_start`; it does not modify the signal, change labels, reconstruct an incorrectly extracted trial or automatically repair training/test partitions. If the EEG window itself is wrong, re-extract it from an independently verified source in your own preprocessing pipeline. Resolve remaining conflicts, rebuild validation groups as needed, and rerun decoding without using test accuracy to choose timing corrections.

### Step 6 — Use the checks in an existing Python pipeline

The package also exposes a Python API. The following minimal example uses synthetic data and recovers a known shift:

```python
import numpy as np
from phono_verify import check_epoch, intervals

signal = np.random.default_rng(42).normal(size=(4, 2000))
epoch = signal[:, 735:935].copy()
result = check_epoch(signal, epoch, 750, expected_length=200)
print(result["status"], result["offset_samples"])  # shifted -15

windows = intervals({
    "start": [0, 120, 360],
    "stop": [200, 320, 480],
    "split": ["train", "test", "test"],
}, n_samples=2000)
print(windows[["source_group", "split_conflict"]])
```

The first two windows overlap and are assigned to the same source group; their different partitions are flagged. For multiple recordings, combine recording ID and group ID before building folds. With no EEG arrays, the `phono-verify intervals` and `phono-verify clocks` commands can inspect interval tables and event-coordinate disagreements alone. See the [complete tool guide](docs/tool.md) for schemas, command examples and collection recommendations.

## Repository structure

| Path | Contents |
|---|---|
| `phono_verify/`, `temporal_audit/` | Reusable source matching, clock and overlap checks, signal verification |
| `phono_review/` | Human-readable audit, correction proposals and rechecks |
| `phono/` | MSEEG reading, feature extraction, models and validation splits |
| `rq5/`, `rq5plus/`, `evaluation/` | External validation, decoding sensitivity, computational benchmarks and tutorials |
| `manuscript/` | Research manuscript, statistical summaries and figure generation |
| `annotations/` | Derived public MSEEG epoch-coordinate map |
| `notebooks/` | Four reproducible Jupyter notebooks |
| `results/` | Released estimates, predictions and verification manifests |
| `docs/` | Detailed methods, guides, figures and example report |
| `tests/`, `temporal_audit/tests/` | Software tests |
| `data/`, `data_external/`, `private/`, `outputs/`, `.venv312/` | Local recordings, caches, run products and environment; excluded from version control |

## Limitations, data and citation

PhonoEEG-Verify is a source-integrity and timing audit, not a general EEG quality score, artifact-removal package or speech decoder. It complements existing EEG software rather than replacing it. A valid exact match does not prove experimental labels, physiological onset, signal quality or absence of leakage from other sources. Errors shared by multiple timestamps can remain undetected. Independently corroborated event changes and clean data partitions are necessary for credible correction and evaluation. Published external technical tests include controlled perturbations and limited eligible decoding cohorts; they do not establish universal performance.

The study uses MSEEG (2024), *MSEEG: An EEG-based Dataset for Mandarin Imagined Speech BCI*, version 1, [DOI](https://doi.org/10.5281/zenodo.10797879), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The original data are available from their authors. The [other source terms and attribution requirements](docs/validation.md#sources-and-terms) also apply. The repository includes derived evidence rather than complete EEG recordings. Review the relevant source permissions before redistributing derived data or outputs.

The original software is available under the [MIT License](LICENSE). Use [CITATION.cff](CITATION.cff) for software citation metadata; cite the original datasets separately. The [manuscript](manuscript/article.md) is a research draft for author review, not a claim of peer-reviewed publication.

For further details: [reproduction guide](docs/reproduction.md), [tool guide](docs/tool.md), [external evaluation](docs/extension.md), [figure legends](docs/figures.md) and [release review](docs/release.md).
