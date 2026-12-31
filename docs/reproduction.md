# Reproducing the MSEEG analyses

## Working environment

Run PowerShell from the folder containing `run.py`. Reuse the existing 64-bit Python 3.12 environment. The manual setup for a new environment is below. Installation requires network access unless the wheels are already available.

```powershell
py -3.12 -m venv .venv312
if ($LASTEXITCODE -ne 0) { throw 'Python environment creation failed.' }
$Python = (Resolve-Path -LiteralPath '.\.venv312\Scripts\python.exe').Path
& $Python -m pip install -r requirements-rq5.txt .
if ($LASTEXITCODE -ne 0) { throw 'Installation failed.' }
& $Python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency conflict.' }
& $Python check_project.py
if ($LASTEXITCODE -ne 0) { throw 'Offline checks failed.' }
```

The checks use the study snapshot and artificial data. They cover the decoder, grouping, file readers, exact matches, ambiguous matches, displacements, discontinuities and independent re-extraction from a small synthetic SET/FDT pair. To review results offline, select this interpreter for the notebook and run all cells. The notebook writes previews and a table under `outputs/manuscript/`. To export the full PDF, SVG and 600 dpi PNG figures, use `python -m manuscript.figures` with the same interpreter.

## Local signal analysis

The archived analysis uses MSEEG version 1. The public record and checksums are listed in the [README](../README.md) and `phono/md5.txt`. The command `run.py inventory` checks existing inputs. Inspect the status of each expected file in `outputs/inventory.json` before fitting models.

| Command | Inputs and purpose |
| --- | --- |
| `run.py test` | Run the original nine pipeline tests. Use `check_project.py` to include the eleven audit tests, robustness and consolidation tests, and snapshot verification. |
| `run.py bench --max-workers 4` | Compare eligible worker counts on artificial data. |
| `run.py fetch --scope all` | Explicitly request the 24 source files for the imagined-speech analysis, including the ten SET/FDT pairs. Existing files are checked against the publisher's checksums. |
| `run.py focal --max-workers 4` | Compare predictions with the historical pilot archive. The recorded match count of 644 refers to predictions matching the prior computation. |
| `run.py epochs --max-workers 4` | Fit the historical concordant subset using the epoch map. |
| `run.py continuous --max-workers 4` | Reconstruct and fit data from available complete recordings. Check participant coverage in the resulting configuration. |
| `audit_temporal.py trace --results PATH` | Check the exported alignment tables of a completed continuous run. |
| `audit_temporal.py mseeg-raw --results PATH --workers 2` | Reread the corresponding SET/FDT signals and check the two candidate windows per epoch. |

Run each stage separately. Resolve a nonzero exit status before using its outputs. The benchmark limits numerical libraries to one thread per process. For the original workstation, start with a maximum of four workers and use two for independent signal verification. No GPU is required.

### Files needed for a fresh analysis

The release includes the MSEEG-derived map in annotations. The loader accepts `private/pilot/resultados/auditoria.csv` or `annotations/epochs.csv.gz`. The local pilot archive is also required for `pilot`, `offline` and `focal`. These historical inputs retain their original filenames and data fields so that archived scripts and checksums remain usable. In the map, `bloco` means block, `inicial` initial consonant, `tom` tone, `silaba` syllable and `desvio_amostras` displacement in samples. The public epoch map supports continuous reconstruction without the pilot archive. The public reporting workflow is independent of these private inputs.

The program records source digests, Python and dependency versions. Source edits can produce a new run identifier. Keep completed runs in their original folders. The study snapshot uses continuous run `0e52350bbf8d5025`. Earlier stages were `9c7ead80c4848f79` for the focal comparison and `4cd999344fa4d519` for the epoch analysis. Do not copy checkpoints between runs. Leave amplitude thresholds disabled until the physical units are documented.

### Rebuild the snapshot from existing outputs

Run this optional step only if you have the complete local continuous run and the corresponding independent audit table. Use a new destination each time. The table builder checks that all participant and epoch identifiers match, verifies the alignment and quality-control files against their checkpoints and checks the recorded hash-verification flags. Actual signal verification takes place in `mseeg-raw`.

```powershell
$Python = (Resolve-Path -LiteralPath '.\.venv312\Scripts\python.exe').Path
$Run = '.\outputs\continuous\0e52350bbf8d5025'
$Audit = '.\outputs\temporal_audit'
$Snapshot = Join-Path '.\outputs' ('snapshot-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $Python -m manuscript.snapshot --continuous $Run --audit $Audit --out $Snapshot
if ($LASTEXITCODE -ne 0) { throw 'Snapshot verification failed.' }
& $Python -m manuscript.tables --inputs $Snapshot --out (Join-Path $Snapshot 'estimates.csv')
if ($LASTEXITCODE -ne 0) { throw 'Estimate export failed.' }
& $Python -m manuscript.figures --inputs $Snapshot --out (Join-Path $Snapshot 'figures')
if ($LASTEXITCODE -ne 0) { throw 'Figure export failed.' }
```

The snapshot builder targets the documented cohort and checks the study-specific counts. A new cohort needs its own report. The supplied notebook reads the frozen inputs unless you change the `inputs` variable.

### Comparing an exported epoch with a continuous signal

`audit_temporal.py generic` accepts a continuous array shaped (channels, samples), an epoch array shaped (trials, channels, samples), and a CSV containing `id`, `epoch_index` and `expected_start`. Optional boundaries are provided in a CSV column named `boundary_sample`. All indices are zero-based and the stop index is excluded.

```powershell
& $Python audit_temporal.py generic --signal continuous.npy --epochs epochs.npy --events events.csv --boundaries boundaries.csv --out outputs\audit
```

The arrays must share the same channel order, data type, reference, scale, sampling rate and preprocessing. The general matching routine reports observed minus expected start. A unique earlier match therefore has a negative offset. The MSEEG study reports the displacement needed to reconstruct the epoch, with the opposite sign. An ambiguous match, a boundary crossing or a missing match requires review. Exact equality cannot validate physical stimulus onset.

## RQ2.3. Reuse predictions or fit additional models

The notebook checks the frozen 22-configuration summary in `results/rq23_final`. The original 13-configuration summary and 12 main estimates remain fixed. Run the commands below individually in the repository root.

**Verify the included data.** No recordings are required.

```powershell
$Python = (Resolve-Path -LiteralPath '.\.venv312\Scripts\python.exe').Path
& $Python -m manuscript.consolidated
```

**Recompute from archived test predictions.** This optional step requires the original continuous run with ten complete participant folders. Point `--run` to its location if it has moved. The new summary is written outside the frozen tables.

```powershell
$Run = '.\outputs\continuous\0e52350bbf8d5025'
$Dest = Join-Path '.\outputs' ('archived-rq23-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $Python -m manuscript.robustness --run $Run --rebuild $Dest
if ($LASTEXITCODE -ne 0) { throw 'Archived prediction check failed.' }
```

**Repeat the completed refit if needed.** This separate experiment fits nine additional configurations and the reference. It needs the same continuous run and the original ten SET/FDT pairs in `data/`. No download occurs. Use up to four workers or pass `--workers 2` to limit resource use.

```powershell
& $Python -m manuscript.refit --workers 4
if ($LASTEXITCODE -ne 0) { throw 'Local RQ2.3 analysis incomplete.' }
```

Each run creates a timestamped folder under `outputs/rq23/`. The completed run used in this release is `20261230-192354-285304`. The notebook always uses the verified consolidated snapshot. Subsequent refits remain separate until explicitly reviewed. Leave incomplete runs separate.

**Rebuild the consolidated report from the original completed runs.** This verifies all local checksums, trial IDs, archived validation splits and the exact reference predictions and decision scores. The new summary is written to a separate directory. No raw EEG is needed.

```powershell
$Continuous = '.\outputs\continuous\0e52350bbf8d5025'
$Local = '.\outputs\rq23\20261230-192354-285304'
$Dest = Join-Path '.\outputs' ('rq23-final-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
& $Python -m manuscript.consolidated --continuous $Continuous --local $Local --rebuild $Dest
if ($LASTEXITCODE -ne 0) { throw 'Consolidation failed.' }
```

To regenerate the released figures, run `python -m manuscript.figures` with the project interpreter. Figure 7 now includes all 22 configurations, and Figure 6 summarizes the evidence. Run `python -m rq5plus check` to verify the extended RQ5 snapshot offline. For a replay from recordings see [RQ5](validation.md).

## Extended RQ5

The default checks need only requirements.txt. No model is refitted. Use the command below from the project root.

~~~powershell
$Python = (Resolve-Path '.\.venv312\Scripts\python.exe').Path
& $Python -m rq5plus check
if ($LASTEXITCODE -ne 0) { throw 'Extended audit check failed.' }
~~~

This checks the original snapshot, all stored predictions, native counts, matched training sets, study code hashes and the paired effect summaries. The notebooks run offline from the project root or notebooks folder. Select the Python interpreter in .venv312 and restart the kernel after updating. Run the cells in order. The software section reports the versions that produced the snapshot. The frozen benchmark uses Python 3.12, MNE 1.11.0 and Neo 0.14.6. The notebooks never download data.

### Optional full source replay

Read [source terms and analysis limits](validation.md) first. Kara One is for academic non-profit use. Only eligible users should confirm that condition. The source replay requests about 33 GB before network retries. Keep at least 35 GB free for cache, temporary members and output. The downloader checks archive length and range responses. Finished participants are resumed by manifest. Keep the cache in a separate, private directory. An interrupted participant may need to be downloaded again. No audio or video files are written. The driver uses at most two network requests per active Kara One reader and one numerical thread per fit. Two workers are the default, four are the local balanced ceiling. Use fewer on a shared laptop.

~~~powershell
& $Python -m pip install -r requirements-rq5.txt
if ($LASTEXITCODE -ne 0) { throw 'Optional dependencies failed.' }
& $Python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Dependency conflict.' }
& $Python -m rq5plus replay --academic-use --workers 4
if ($LASTEXITCODE -ne 0) { throw 'Source replay stopped. Inspect the failing file or table.' }
~~~

Replace replay by fetch to populate and verify the cache without fitting. The default cache is data_external/rq5_v2. A replay writes a separate timestamped folder under outputs/rq5_extended and compares it with the released tables. Source changes or numeric differences halt verification. Do not overwrite a reference with a failed replay. The original command python -m rq5 check still reports the original six Kara One participants by design.

Run `python -m manuscript.supplement` from the project root to rebuild Figure S1 in outputs/manuscript/figures.

## Project history and sharing


Keep private pilot files, participant recordings, editable working outputs, environments and backups out of commits. Check `git status --short` and `git ls-files` before sharing. Ignore rules do not remove previously tracked content. The supplied snapshot contains derived scores with public dataset subject codes. Review the sharing terms and attribution before publication.
