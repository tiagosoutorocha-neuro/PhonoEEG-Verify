# External phonological sensitivity and computing cost

This exploratory extension uses public recordings and matched perturbations. The [earlier technical evaluation](validation.md) and its checksums are preserved. Its 48 recording IDs describe the technical test cohort. Different inclusion rules apply to decoding.

## Which trials entered the analysis?

- **Kara One.** Inspect all 14 archives. Require identical prompt sequences in the available participant prompt files ending in _p.txt and labels.txt, with one entry per thinking interval. Use the existing SHA-256 selected 62-channel FDT with matching header. MM05, MM09, MM12, MM16, MM20 and P02 contribute 156 /piy/ or /tiy/ trials. The other eight have unresolved counts. The provider distinguishes intended prompts from actually presented prompts, some of which repeat. Agreement between two exports supports a working mapping, without independently confirming speech timing. Use 0.5–1.5 s after the start of each thinking interval and four stratified within-person folds. The audit found no within-list overlap in these thinking windows. The earlier MM20 duplicates belonged to a different list.
- **UGR-MINDVOICE.** Select session 1, run 1 for each of 15 IDs. Each contributes 20 silent experimental syllable trials, P or T followed by A, E, I, O or U. Use the first second from the released StartSpeech event, 64 EEG channels at 1,000 Hz, excluding EDF annotations. Each fold holds out all trials with one vowel. Sample-level shifts are applied to the 2 s source excerpt beginning 0.5 s before the marker. The [ledger](../results/final/ugr/ranges.csv) identifies the exact byte ranges of the EDF records and their SHA-256 hashes. These checks concern the requested bytes. The complete recordings were not downloaded for this experiment.
- **3M-CPSEED.** The [original paired test](validation.md) uses ten trial codes. This release recomputes per-participant macro precision, one-vs-rest specificity, balanced accuracy and MCC from the archived hard predictions. AUC requires continuous scores. The descriptor identifies ten stimuli and multiple phases. The available raw event definitions do not establish a verified /m/ versus /f/ code mapping plus a unique imagery trigger. A binary imagery result is therefore unavailable. Neither time representation was designated ground truth.

## Models and perturbations

Fit each classifier separately within participants. Keep test identities, targets, folds and training size fixed. Standardize features using training observations only. T is positive. The three configurations are log Hann periodogram power from 4–8, 8–13 and 13–30 Hz with balanced logistic regression, broadband 1–30 Hz OAS covariance with a balanced linear SVM, and concatenated alpha and beta OAS covariances with the same SVM. All use C = 1. Covariance features are upper triangles. A third-order Butterworth filter is applied forward and backward inside each individual window. These analyses use stored numeric scales. No physiologic amplitude threshold was applied.

The first panel of experiments uses 17 conditions per model. The reference and shifted windows use the same relative timing rule for training and test. Shifts are ±50, ±100, ±250 and ±500 samples at 1 kHz, plus deterministic uniform jitter from −250 to +250 samples. The exact source search must recover every planted start within its two-second excerpt. Training label flips have nominal rates of 5%, 10% or 20%. Copy conditions replace training trials with held-out examples of the same class. A combined condition adds jitter, 10% nominal copies and 10% nominal label flips. Decisions are scored against unmodified test targets. Flipped labels require independent labels for diagnosis.

The first copy experiment uses a minimum of one copy per class and rounds within training folds. This makes the nominal 5% and 10% conditions identical here. The nominal 20% setting exposes 96/156 test rows in Kara One and 300/300 in UGR-MINDVOICE. These extreme positive controls demonstrate contamination. They must never be cited as valid classification performance. The intervention ledger uses surrogate disjoint interval IDs corresponding to source windows and verifies that removing shared IDs and restoring the stored training roster yields an independent original split.

A **post hoc low-exposure analysis** addresses rounding and saturation. For each of ten seeds, rank all test identities in a dataset and expose the first rounded 5%, 10% or 20% to training. Replace equal numbers of same-class training rows in their corresponding fold. Use log power and logistic regression. Audit source IDs, purge conflicts, restore omitted rows from the original training roster, refit affected folds and compare with the original predictions. No label restoration is inferred from the EEG. The mean paired effect per participant is averaged across the ten seeds before participant resampling. Seeds do not add participants. This intervention assumes access to the uncontaminated training roster.

Report mean participant balanced accuracy, sensitivity, specificity, confusion counts, MCC, pooled out-of-fold decision-score AUC per person and changes in predictions. Scores across folds may differ in scale. The 95% percentile intervals use 10,000 participant resamples. With few participants, fixed folds and many comparisons these are descriptive intervals. No claim of significant phoneme decoding or causal effects in a prior publication follows. The source and code checks and all original signal files remain separate from the analysis outputs.

## Computational design

The small, medium and large workloads use 32/64/128 channels, 500/500/1,000 Hz, 1/10/30 min and 100/500/1,000 half-second epochs, respectively. Synthetic float32 arrays contain intact, three-sample shifted and single-value modified windows. The equality tier compares declared windows. The search tier also localizes the source. Each method must reproduce the expected decisions and exact offsets. PhonoEEG-Verify uses its extraction and first-channel search primitives. NumPy slicing, MNE RawArray.get_data and Neo AnalogSignal.time_slice use the same alternative endpoint screening and exhaustive candidate verification. MNE requires a double-precision representation in this workflow. The earlier correctness benchmark uses an Epochs-based MNE adapter and adds boundary and ambiguity tests.

Each method runs in a separate process, sequentially in seeded random order, with one warm-up and three measured repetitions per tier. Peak resident memory is sampled every 10 ms across both tiers including setup. The two rows for a configuration share one peak. Median times cover array operations excluding file reading, imports and setup. See load_s, setup_s and batch_seconds for ancillary timings. The total batch includes warm-ups and all repetitions. Timings do not include generation of a human-readable audit report. Only PhonoEEG-Verify varies the thread pool between one, two and four workers. Numerical libraries use one thread. Concurrent environment activity was possible, and worker scaling varies by workload. These are descriptive implementation costs on the recorded Linux runtime.

## Reproduce

Use Python 3.12 from the repository root. The default verification uses only the bundled results. Every fresh analysis below targets a new output directory. Install requirements-rq5.txt for MNE and Neo.

~~~powershell
python -m evaluation.verify
python -m evaluation.examples outputs/examples
python -m evaluation.figures
python -m evaluation.cost outputs/benchmark --quick
python -m evaluation.cost outputs/full-benchmark
~~~

The next commands require public data access. For Kara One, first follow the academic-use conditions and [cache instructions](reproduction.md). The UGR command downloads only the required event files, headers and EDF ranges. Check all 15 participant ledgers before fitting. No source archive belongs in Git.

~~~powershell
python -m evaluation.ugr data_external/ugr --workers 4
python -m evaluation.decoding ugr data_external/ugr outputs/ugr
python -m evaluation.intervention outputs/ugr
python -m evaluation.exposure ugr data_external/ugr outputs/ugr outputs/ugr
python -m evaluation.decoding kara data_external/rq5_v2/kara outputs/kara
python -m evaluation.intervention outputs/kara
python -m evaluation.exposure kara data_external/rq5_v2/kara outputs/kara outputs/kara
~~~

For each dataset compare the regenerated tables with results/final. The input ledger is in results/rq5/sources.json. The MSEEG map in annotations/epochs.csv.gz is a derived index of the public MSEEG release. Its column definitions and the optional historical pilot comparison appear in [reproduction.md](reproduction.md).
