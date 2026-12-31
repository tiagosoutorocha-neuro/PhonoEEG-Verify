# PhonoEEG-Verify

Trace exported EEG epochs to their source samples. Check event clocks and shared samples across training and test sets. Review ambiguous windows and create a separate event file when an independent log corroborates a timing correction.

[Manuscript](manuscript/article.md) · [Tool guide](docs/tool.md) · [Reproduction](docs/reproduction.md) · [External analyses](docs/extension.md) · [Release notes](CHANGELOG.md)

## Run a first audit

In Windows PowerShell, open the extracted repository root. Run the following commands in order with Python 3.12 installed. Setup creates a local environment, installs the study dependencies and checks the included results. No EEG download is needed.

~~~powershell
.\setup.ps1
$Python = (Resolve-Path '.\.venv312\Scripts\python.exe').Path
& $Python -m evaluation.examples outputs/examples
Start-Process '.\outputs\examples\synthetic\audit\report.html'
~~~

Use a fresh output directory for subsequent runs. The [example report](docs/example/report.html) also ships with the source. Open it locally in a browser. The original report identifies five rows for review in six synthetic epochs. A separately approved timing adjustment leaves a split conflict unresolved.

For the lightweight library alone, run **python -m pip install .** in a Python 3.11+ environment and use **phono-review --help**. The distribution adds a review command to the preserved 0.2.0 core. Full study scripts use the repository root and requirements-rq5.txt. Follow the [manual instructions](docs/reproduction.md) if PowerShell does not allow local scripts.

| Notebook | Purpose |
|---|---|
| [Tutorial](notebooks/Tutorial.ipynb) | Run a synthetic audit and three public coordinate examples |
| [MSEEG](notebooks/MSEEG.ipynb) | Inspect five research questions and the paired model analysis |
| [RQ5](notebooks/RQ5.ipynb) | Check external data, perturbations, exclusions and predictions |
| [Benchmark](notebooks/Benchmark.ipynb) | Inspect timing and memory, with an optional local rerun |

## What changed when the data changed?

![Summary of paired experiments](docs/figures/Fig13_synthesis.png)

The native MSEEG timing discrepancy affected 944 of 3,393 epochs. The paired estimate for reconstruction was imprecise. In a separate controlled experiment, copying roughly one in ten held-out trials into training increased apparent balanced accuracy by 4.61 percentage points in Kara One (six eligible participants) and 5.40 points in UGR-MINDVOICE (15 participants). We injected these copies. The [full table](results/final/exposure_summary.csv) reports actual counts, bootstrap intervals and protected scores.

## Study findings

PhonoEEG-Verify traces exported EEG epochs back to the continuous recordings and tests how the choice of time reference affects speech decoding. This repository covers the imagined-speech recordings in [MSEEG v1](https://doi.org/10.5281/zenodo.10797879).

Of 3,393 epochs, 944 started earlier than expected. Each discrepancy matched a concatenation boundary in the corresponding recording. Reconstructing the epochs changed mean balanced accuracy by +0.86 percentage points on 714 matched trials (95% CI −4.23 to +6.51). On 764 paired trials, B/F classification across held-out blocks and vowels reached 51.90% (95% CI 48.15–55.08%). The pilot informed the contrast and model choice.

RQ2.3 asks whether this conclusion depends on the representation or classifier. The [comparison of 22 configurations](docs/robustness.md) covers the same 764 epochs. The highest observed balanced accuracy was 54.40% (13–30 Hz covariance). Alpha + beta reached 54.08%, with similar recall for both consonants. All 21 paired intervals for a difference from the reference include zero. [RQ5](docs/validation.md) separates the technical audit from downstream effects. The core recovered 210/210 signed shifts in exact copies across 14 Kara One participants. The original six accounted for 90/90 shifts and the eight additional records for 120/120. Neither a correct coordinate nor a high recovery rate establishes physiological onset.

In the 3M-CPSEED ten-class analysis at 500 Hz (11 participants), using onset × rate instead of the literal sample index changed balanced accuracy from 9.77% to 9.75% (-0.02 percentage points, 95% interval -1.35 to +1.37) when both the session and positions were held out. The two prediction series differed on 1,583/1,767 test rows. Observed disagreement (89.59%) was close to the independence reference (89.28%).

[Use the tool on a new dataset](docs/tool.md) · [Full RQ5 notebook](notebooks/RQ5.ipynb) · [Extended results](results/rq5_extended/)

## Rebuild the study figures

Use Python 3.12. In Windows PowerShell, open the repository root. If the project already has a working `.venv312`, skip setup. For a new installation, run `.\setup.ps1` or follow the [manual setup](docs/reproduction.md).

```powershell
$Python = (Resolve-Path -LiteralPath '.\.venv312\Scripts\python.exe').Path
& $Python check_project.py
& $Python -m rq5plus check
& $Python -m manuscript.tables
& $Python -m manuscript.figures
```

The checks run locally. The last two commands write a CSV and ten figures to `outputs/manuscript/`. To inspect each research question in VS Code, open [MSEEG.ipynb](notebooks/MSEEG.ipynb), select the same interpreter and run the cells in order. The notebook uses the included tables. It neither downloads recordings nor refits models.

Run `python -m manuscript.supplement` for [Figure S1](docs/figures/FigS1_RQ5_intervals.pdf).

## Input files

The [consolidated RQ2.3 tables](results/rq23_final/) include all 22 configurations, including the nine additional models fitted locally on 2026-12-30. The manifest links both verified prediction archives; the original [13-configuration snapshot](results/rq23/) remains unchanged. Figure 7 and the notebook read the consolidated snapshot, so the same results appear without access to the recordings or local outputs.

The reference tables under `results/mseeg/` come from the completed continuous run and a second extraction of the same recordings. Their manifest records SHA-256 digests. The [twelve estimates](results/estimates.csv) use percentages for balanced accuracy and percentage points for contrasts.

A signal-level rerun requires access to the source recordings and the included MSEEG-derived epoch map in annotations/epochs.csv.gz. Historical pilot comparisons also require the local pilot archive. The [reproduction guide](docs/reproduction.md) describes the inputs and commands for each step.

| Path | Contents |
| --- | --- |
| `phono_verify/` | Reusable array and file interface, overlap groups and clock checks |
| `rq5plus/` | External records, paired software checks and decoding sensitivity |
| `rq5/` | Original benchmark and source readers |
| `phono/` | MSEEG reader, pairing rules, model fitting, validation splits and simulation |
| `temporal_audit/` | Sample matching, boundary checks and MSEEG re-extraction |
| `manuscript/` | Snapshot builder, statistical summaries and figure code |
| `notebooks/` | Integrated study report and a separate RQ5 audit notebook |
| `results/` | Original estimates, RQ2.3 summaries and checksums |
| `docs/` | Methods, findings, vector figures and validation design |
| `tests/` and `temporal_audit/tests/` | Offline software tests |
| `data/`, `private/`, `reference/`, `outputs/` | Local inputs, archives and run products excluded from version control |

## Data and attribution

MSEEG (2024). *MSEEG: An EEG-based Dataset for Mandarin Imagined Speech BCI*, version 1. [Zenodo record](https://doi.org/10.5281/zenodo.10797879), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The tables and figures report a reanalysis of those data. The original recordings are distributed by the dataset authors. The MIT license applies to the original software. Dataset owners retain their respective terms. [External data sources and restrictions](docs/validation.md#sources-and-terms).

## Verification

Run **python check_project.py**, **python -m rq5plus check**, **python -m evaluation.verify** and **python -m evaluation.notebooks** from the root. The final command evaluates trusted project cells using IPython. No recordings, account tokens or third-party archives are required. Run **python -m evaluation.figures** to write the new figures under outputs/final. See [figure legends](docs/figures.md).

[Release review and data attribution](docs/release.md)
