# RQ5 | What can an external timing audit establish?

The core recovered 210/210 signed shifts in exact copies across 14 Kara One participants. The original six accounted for 90/90 shifts and the eight additional records for 120/120. Neither a correct coordinate nor a high recovery rate establishes physiological onset.

[Native records and controls](figures/Fig08_RQ5_validation.pdf) · [Matched software checks](figures/Fig09_RQ5_tools.pdf) · [Decoding sensitivity](figures/Fig10_RQ5_decoding.pdf) · [Notebook](../notebooks/RQ5.ipynb) · [Audit tables](../results/rq5_extended/) · [Local design](rq5_extension_protocol.md) · [Tool guide](tool.md)

## 1. Findings in the original files

### 3M-CPSEED · Mandarin

We read all 80 raw EDF headers, JSON sidecars and event tables in version 2.0.0. Of 4,000 event rows, 3,000 have a sample index inconsistent with onset multiplied by the EDF sampling frequency. All 60 recordings at 500 Hz are affected. For example, the first event in sub-01, session 1 has onset 5.051 seconds and sample 5,051. At 500 Hz this sample corresponds to 10.102 seconds. In the 20 recordings at 1,000 Hz, the JSON sidecar instead reports 500 Hz. In sub-18 session 3, 27 onsets exceed the 317-second recording. Across all recordings 601 sample indices fall outside the recording if interpreted literally on the EDF grid. These counts overlap.

The 80 paths reference 73 distinct EDF content identifiers in the release catalog. Seven additional paths share an identifier with an earlier path. The downloaded prefixes agree for the repeated pairs. The four event tables recur across participant IDs. These patterns call for review of the source event logs and session mapping. Do not infer a single correction, or independent trials, from file names alone.

As a diagnostic example we read the full sub-01 session 1 EDF and verified its release digest. We observed 49 transitions into digital Status value 3. None of the 50 TSV onsets fell within 100 ms of such a transition. This exploratory nearest-pulse comparison has no independent assignment of pulse meaning. It does not identify the correct onset.

### UGR-MINDVOICE · Spanish

We checked 198,136 event rows from 22 recordings across 15 participant IDs, including practice and word trials. All event coordinates agreed with the header grid within half a sample. All 8,400 non-practice syllable trials in 21 recordings had the ten expected ordered markers, with consistent speech mode, cue modality and token within each trial. One further run contributed only word data. We also compared the first experimental StartSpeech marker in each recording with the corresponding EDF+ annotation. All 22 agreed within 0.5 ms, with a maximum absolute difference of 0.490 ms. Both files may derive from the same event stream.

The separate metadata controls retained the original trial key. Each of the 8,400 trials contributed one intact request plus one substitution each for phase, label and cue, and one known training-set overlap. The rule identified all 33,600 constructed conflicts and accepted all 8,400 intact requests. This tests comparison with an available reference. It cannot detect a shared annotation mistake, infer what a participant imagined, or independently validate the onset of articulation.


### Kara One · English

We streamed 14 archives (24.82 GB), recorded SHA-256 digests and inspected 42 index lists. The [member ledger](../results/rq5_extended/kara_members.csv) distinguishes members by ordinal even if basenames recur. The [participant ledger](../results/rq5_extended/kara_subjects.csv) gives the selected recording, storage format, header support and duration. 13 records used FDT data and 1 used CNT. The six original excerpts retained their numerical representations. We used an FDT with compatible header for the others where available.

**Which signal was tested?** In 8 archives two FDT members with the same basename have different digests. The table identifies the selected member by its zero-based position among inventoried files and the first 16 hexadecimal characters of its SHA-256 digest. The ledger includes the full digest. We retained the first FDT in archive order, except for MM21 where the original benchmark used CNT. All comparisons refer to the selected member. They cannot rule out a closer match to a different version. In particular, the MM08 comparison below uses the file under set_files.

| ID | Selected member | Position | Distinct FDTs | Selected SHA-256 prefix |
| --- | --- | --- | --- | --- |
| MM05 | Acquisition 232 Data.fdt | 0 | 2 | ec7fc92c51eb2dcb |
| MM08 | Acquisition 261 Data.fdt | 5 | 2 | 9362d35a8e84aa29 |
| MM09 | Acquisition 263 Data.fdt | 3 | 2 | bfce161ade996478 |
| MM10 | Acquisition 284 Data.fdt | 7 | 2 | 89b1a0b02fda3afd |
| MM11 | Acquisition 283 Data.fdt | 0 | 2 | 93cafe26e89a212e |
| MM12 | Acquisition 283 Data.fdt | 0 | 2 | 3030485ec5b337ed |
| MM14 | Acquisition 283 Data.fdt | 9 | 2 | 04de1f3ef7a8ef26 |
| MM15 | Acquisition 283 Data.fdt | 0 | 1 | c9771d18ec2e2f9f |
| MM16 | Acquisition 283 Data.fdt | 13 | 1 | ed48b811f42acbd6 |
| MM18 | Acquisition 283 Data.fdt | 3 | 1 | 4d7e066d81bee2a7 |
| MM19 | Acquisition 283 Data.fdt | 5 | 1 | 86e350f1a77af047 |
| MM20 | Acquisition 283 Data.fdt | 12 | 1 | 55dfc49958ed6574 |
| MM21 | Acquisition 01 Data.cnt | 1 | 1 | 4a2b3556295963a8 |
| P02 | EEG_SPEECH_TEST_20140530.fdt | 6 | 2 | d736b35541561d3f |

Coordinates in epoch_inds.mat are one-based and inclusive. We converted [left, right] to [left−1, right) in Python. We inspected 7,652 intervals, of which 7,652 fit the selected recordings. Re-extraction and comparison of full multichannel values found 80 within-list repeats. Counts of reversals, repetitions and overlaps can refer to the same row. We found 175 rows intersecting another list. An overlap is a reason to inspect trial definitions. It does not automatically indicate an error.

| ID | Index list | Rows | In range | Reversals | Repeats | Overlap with earlier rows | Largest cross-list overlap (samples) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MM15 | clearing_inds | 132 | 132 | 0 | 0 | 0 | 5,000 |
| MM15 | speaking_inds | 264 | 264 | 1 | 0 | 1 | 5,000 |
| MM15 | thinking_inds | 132 | 132 | 0 | 0 | 0 | 5,000 |
| MM16 | clearing_inds | 132 | 132 | 0 | 0 | 0 | 4 |
| MM16 | speaking_inds | 264 | 264 | 1 | 0 | 1 | 4 |
| MM20 | speaking_inds | 264 | 264 | 1 | 80 | 80 | 0 |

Only lists with a flag appear above. The [complete list table](../results/rq5_extended/kara_lists.csv) and [row-level ledger](../results/rq5_extended/kara_indices.csv) contain all checks. Cross-list counts may include both members of a pair.

- **MM20.** Entries 163–242 in speaking_inds repeat entries 83–162. We compared all 80 pairs of coordinates and re-extracted arrays. Assign linked samples to a common fold before splitting.
- **MM15.** Entry 108 spans 766,646–823,199, or 56.554 s, and encloses eight prior entries. Inspect the acquisition timeline before modifying this row.
- **MM16.** Entry 28 starts 18 samples earlier than 27, contains the preceding interval and shares four samples with clearing interval 14. Inspect the two event sources together.

A post hoc [cross-list audit](../results/rq5_extended/kara_cross_pairs.csv) counts each intersecting pair once. There are 97 such pairs across all participants, of which 6 have identical coordinates. MM15 contributes 96 pairs, including six exact copies in clearing_inds and speaking_inds. We verified the complete multichannel digest of each pair. A row can intersect several others, so the count of pairs differs from the number of affected rows. Check phase definitions and group all shared source intervals before using these labels for evaluation.

| ID | First list | Row | Second list | Row | Identical samples |
| --- | --- | --- | --- | --- | --- |
| MM15 | clearing_inds | 55 | speaking_inds | 109 | 4,839 |
| MM15 | clearing_inds | 56 | speaking_inds | 111 | 4,839 |
| MM15 | clearing_inds | 60 | speaking_inds | 119 | 4,840 |
| MM15 | clearing_inds | 68 | speaking_inds | 135 | 4,839 |
| MM15 | clearing_inds | 70 | speaking_inds | 139 | 4,840 |
| MM15 | clearing_inds | 73 | speaking_inds | 145 | 4,840 |

The supplied phase names do not disambiguate alternating slots in speaking_inds for every recording. For MM08 we reopened epoch_data.mat and compared all 524 exports with the indexed FDT windows. All durations agreed. We then asked whether omitting or permuting channels alone could explain the layout difference. For each of the 62 source channels, we screened all 64 exported channels at the first sample and required equality at every sample for any candidate. No complete trace matched at these coordinates. This post hoc check excludes a simple channel selection in the stored representation. Filtering, scaling, reference changes or a different source could also change the values. See the [MM08 trace ledger](../results/rq5_extended/mm08_traces.csv). Index-based re-extraction is not an independent measurement of neural timing. No claim about leakage in a published analysis follows from these files alone.

## 2. Repeating the original technical test

The [original design](rq5_protocol.txt) predates scoring the first six Kara One excerpts. The [extension](rq5_extension_protocol.md) followed examination of those results and the MM15/MM20 cases. Neither design is a public preregistration. The eight additions extend coverage after prior inspection. The original six are counted once. The other two collections informed development.

| Kara One | IDs | Complete passes | Located | Shifts | False alarms | Intact | Abstentions | Ambiguous |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| repeat | 6 | 6 | 90 | 90 | 0 | 18 | 18 | 18 |
| extension | 8 | 8 | 120 | 120 | 0 | 24 | 24 | 24 |
| all | 14 | 14 | 210 | 210 | 0 | 42 | 42 | 42 |

One person counts as a pass only after all 30 decisions meet the protocol. Exact two-sided 95% intervals for this binary outcome are 54.1–100.0% for the original six, 63.1–100.0% for the additional eight and 76.8–100.0% for the combined 14. Repeated cases within a person are dependent. The interval does not cover selection bias or lab-to-lab variation.

For each eight-second excerpt the protocol tests 500 ms windows beginning at 1, 3 and 5 seconds. Each window yields an intact case, offsets of ±1 sample and ±100 ms, a 500 ms origin reset, a one-value change, a range violation, a declared break and a duplicate. Prediction rows precede joining the answer key. [Cases](../results/rq5_extended/key.csv) and [decisions](../results/rq5_extended/predictions.csv) preserve the original scoring convention.

## 3. Equivalent checks in other software

Each workflow uses the same arrays, requested starts, window lengths and declared breaks. The [benchmark](../rq5plus/bench.py) calls MNE-Python 1.11.0 Epochs with the final included sample at (length−1)/rate and Neo 0.14.6 AnalogSignal.time_slice with an exclusive stop. Numeric values retain their stored scale. Explicit wrappers check bounds and equality. MNE rejects annotated breaks. The Neo wrapper excludes the same breaks. The search condition adds one independently implemented scan to each library. The scan screens possible endpoints with the final channel and verifies all samples, stopping at two matches. The original core screens starts with the first channel.

| Workflow | Faults | Alerts | False alarms | Intact | Exact offsets | Correct abstentions |
| --- | --- | --- | --- | --- | --- | --- |
| MNE + equality | 1,152 | 1,152 | 0 | 144 | — | — |
| MNE + search | 1,152 | 1,152 | 0 | 144 | 720 | 144 |
| Neo + equality | 1,152 | 1,152 | 0 | 144 | — | — |
| Neo + search | 1,152 | 1,152 | 0 | 144 | 720 | 144 |
| PhonoEEG-Verify | 1,152 | 1,152 | 0 | 144 | 720 | 144 |

A dash denotes an output outside the binary equality task. The benchmark compares workflows on defined tasks. Neither toolkit is advertised here as a built-in source auditor. The comparison gives no basis for claiming superior detection accuracy. The reusable contribution is the traceable record, source grouping, validation checks and reporting in a common interface. No runtime superiority was tested.

## 4. Compound faults and limits

The stress suite uses 14 scenarios per anchor (42 per recording). Drift is rounded at 2,000 parts per million. Reset plus drift subtracts half a second. The piecewise jump changes sign after the first anchor. In the remaining shifted cases we perturb the start by seven samples and then change content, impose a break, add another source or move the reference too. Changes include sample loss or repetition, reversed channel order, gain, average reference, a two-tap filter and one nonfinite value. We also tested a valid prefix shortened by one sample.

The core signaled 1,584/1,584 determinate discrepancies. Only 432/1,872 planted changes in start yielded the true signed shift across all mechanisms. A changed signal can alert without providing a usable origin. Identical copies require abstention. The shortened prefix and shared clock shift produced 0/288 alerts. An independent expected length catches the former. The latter requires independent timing evidence. These cases have designed frequencies. The ratio does not estimate sensitivity to naturally occurring errors.

## 5. Paired external decoding

### 3M-CPSEED

The [order audit](../results/rq5_extended/cp_order.csv) found a single sequence of 50 trial codes across all 80 raw event tables. Seven shared EDF identities led us to remove both paths of every pair. Of the remaining 66 files, two participants had just one session and could not support a session holdout. We used 64 sessions from 16 IDs for model evaluation. These exclusions differ from the one-excerpt selection in the controlled benchmark.

We kept the intersection of complete one-second windows at both coordinates. The 500 Hz paired analysis retained 1,767/2,200 rows across 11 people. Onset times were multiplied by the EDF sampling rate and rounded to the nearest integer with ties to even. The alternate route took sample literally. We used stored digital values, excluded Status, ECG, EOG and EMG, computed Hann periodograms and summed power over [4,8), [8,13) and [13,30) Hz. Log band power in each EEG channel entered training-only standardization and fixed, class-balanced logistic regression (C = 1). There was no tuning.

Each held-out session was scored within the same participant. In the stricter analysis, the ten consecutive ordinal positions covering each test row were excluded in every training session. Both clocks used the same train/test rows. An order-only lookup learned from the training sessions predicted the correct code for 1,753/1,753 test rows with a known position. It abstained on 14 rows. Position was never an EEG feature. Class order is a possible cue, not proof of its use by the EEG model.

| Hz | Held out | IDs | Rows | Onset BA (%) | Sample BA (%) | Difference (pp) | Lower | Upper | Changed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 500 | session | 11 | 1,767 | 9.34 | 8.74 | 0.60 | -1.22 | 2.68 | 1,561 |
| 500 | session_position | 11 | 1,767 | 9.75 | 9.77 | -0.02 | -1.35 | 1.37 | 1,583 |
| 1,000 | session | 5 | 973 | 10.67 | 10.67 | 0 | 0 | 0 | 0 |
| 1,000 | session_position | 5 | 973 | 12.12 | 12.12 | 0 | 0 | 0 | 0 |

Using onset × rate instead of the literal sample index changed balanced accuracy from 9.77% to 9.75% (-0.02 percentage points, 95% interval -1.35 to +1.37) when both the session and positions were held out. The two prediction series differed on 1,583/1,767 test rows. Observed disagreement (89.59%) was close to the independence reference (89.28%). We estimated class recall averaged across the ten classes within a person, then averaged people equally. Intervals use 10,000 bootstrap draws of participants. The descriptive independence reference is post hoc. It multiplies each pair of class prediction frequencies within a participant and session and sums the products. The resulting mean chance-adjusted agreement was -0.0039 (-0.0165 to 0.0096). The 973 paired test rows at 1,000 Hz yielded 0 changed predictions, as expected for matching coordinates. The target is a trial code. No independent clock or verified imagery onset was available.

### Kara One

We used the first 500 ms of each valid speaking_inds row for a structural test of odd versus even slot position. Both slots of a nominal pair were assigned together to a shuffled five-fold split (seed 6387). We removed all training windows that shared any test sample. For the exposed condition we instead removed equal numbers of non-overlapping windows from each class. Training counts and test rows therefore match. The [fold ledger](../results/rq5_extended/probe_splits.csv) permits direct inspection. Label alignment to the actual utterance was not assumed.

| ID | Model | Tested | Exposed test rows | Exposed BA (%) | Purged BA (%) | Exposed minus purged (pp) |
| --- | --- | --- | --- | --- | --- | --- |
| MM20 | 1-NN | 264 | 128 | 73.11 | 54.55 | 18.56 |
| MM20 | Logistic | 264 | 128 | 57.95 | 48.11 | 9.85 |

With 1-NN, balanced accuracy changed from 73.11% with exposure to 54.55% after purging. With logistic regression, balanced accuracy changed from 57.95% with exposure to 48.11% after purging. This is a descriptive leakage diagnostic in MM20. The first and second slots cannot be interpreted as two phonemes. The result is conditional on the split and the selected features. Repeated coordinates alone cannot establish the performance of any published decoder.


### Post hoc checks in MM20

In the first split, 1-NN predicted all 128 test slots with copies in training correctly. After purging, it predicted 73 of the same 128 correctly. On the other 136 test rows, its performance was close to chance under both conditions. The split ledger identifies exposure before purging. Both analyses use the same held-out rows. Changing the training set can also change predictions on unexposed trials.

| Model | Shared source before purge | Rows | Correct before | Correct after | BA before (%) | BA after (%) |
| --- | --- | --- | --- | --- | --- | --- |
| 1-NN | No | 136 | 65 | 71 | 47.79 | 52.21 |
| 1-NN | Yes | 128 | 128 | 73 | 100 | 57.03 |
| Logistic | No | 136 | 79 | 72 | 58.09 | 52.94 |
| Logistic | Yes | 128 | 74 | 55 | 57.81 | 42.97 |

We repeated the matched evaluation over 50 five-fold divisions including the original one, using consecutive split seeds 6387–6436. The negative control matched training class counts again in each fold, with independent removal seeds. These are alternative assignments of one recording. They do not contribute independent participants or a population confidence interval.

| Model | Splits | Median difference (pp) | Minimum | Maximum | Higher when exposed |
| --- | --- | --- | --- | --- | --- |
| 1-NN | 50 | 22.35 | 15.15 | 27.65 | 50 |
| Logistic | 50 | 6.82 | 1.89 | 12.88 | 50 |

The 132 entries in MM20_p.txt give an additional diagnostic. If the rows are matched by ordinal position, the prompt strings differ in 40 of 40 paired positions (42–81 versus 82–121) even though the corresponding speaking_inds windows repeat. This check is conditional on the row mapping. It does not identify the correct prompt or justify automatic relabeling. Inspect the original presentation and trigger logs before using these intervals in a speech classifier.

### Post hoc checks of interval order

The [gap ledger](../results/rq5_extended/kara_gaps.csv) asks whether each speaking_inds interval fits an expected gap. We used the order suggested by MM08 as a working hypothesis. The first interval should lie between the end of clearing and the start of thinking. The second should lie between the end of thinking and the next clearing. For each bounded gap we counted every interval contained in it, then checked the interval assigned by row order. The last second slot lacks an upper bound. The duration screen includes that final slot. The 10 s threshold is a descriptive flag chosen after inspection. A pause can extend a window.

| ID | Bounded gaps | Assigned row outside | Empty | Multiple | Unique but different row | Over 10 s | Longest (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MM05 | 329 | 0 | 0 | 0 | 0 | 1 | 17.50 |
| MM08 | 261 | 0 | 0 | 0 | 0 | 0 | 8.01 |
| MM09 | 263 | 0 | 0 | 0 | 0 | 0 | 8.29 |
| MM10 | 263 | 0 | 0 | 0 | 0 | 1 | 10.97 |
| MM11 | 263 | 0 | 0 | 0 | 0 | 0 | 9.81 |
| MM12 | 263 | 0 | 0 | 0 | 0 | 1 | 11.85 |
| MM14 | 263 | 0 | 0 | 0 | 0 | 0 | 9.87 |
| MM15 | 263 | 85 | 85 | 0 | 0 | 1 | 56.55 |
| MM16 | 263 | 236 | 0 | 0 | 236 | 0 | 4.70 |
| MM18 | 263 | 0 | 0 | 0 | 0 | 0 | 9.36 |
| MM19 | 263 | 0 | 0 | 0 | 0 | 0 | 8.60 |
| MM20 | 263 | 80 | 80 | 80 | 0 | 0 | 8.66 |
| MM21 | 263 | 0 | 0 | 0 | 0 | 1 | 12.98 |
| P02 | 329 | 0 | 0 | 0 | 0 | 5 | 159.53 |

- **MM16.** Gaps 1–27 fit the corresponding rows. Each of gaps 28–263 contains exactly one candidate, always one row later. We compared ordinal parity with the position within the gap sequence. A logistic model trained on the 26 common slots of trials 1–13 predicted the same 234 rows from trials 15–131 once. We excluded the reversal trial and the last trial. The two scoring rules invert all 234 test labels. With predictions fixed, balanced accuracy changes from 44.87% to 55.13% by arithmetic alone. This cannot identify the correct rule or demonstrate better decoding.
- **MM20.** Gaps 83–162 each contain two entries, and 163–242 contain none. This follows directly from the reused coordinates under the assumed order. The files do not establish what should replace them.
- **P02.** The second interval of pair 121 lasts 159.531 s. Consult acquisition and pause logs before selecting analysis windows.

[Figure S1](figures/FigS1_RQ5_intervals.pdf) illustrates these records. All file coordinates remain unchanged.

## 6. Reproduction and limits

See [the reproduction guide](reproduction.md) for offline checks and full source replay. Software versions are recorded in [software.json](../results/rq5_extended/software.json). The original results remain under results/rq5. The extended benchmark replaces the first six-person total in the current report. Never add the cohorts from both snapshots.

## Sources and terms

- [3M-CPSEED, OpenNeuro ds006465 v2.0.0](https://openneuro.org/datasets/ds006465/versions/2.0.0) · [Data descriptor](https://doi.org/10.1038/s41597-025-06346-1) · [Release metadata](https://github.com/OpenNeuroDatasets/ds006465/tree/2.0.0).
- [UGR-MINDVOICE, OSF 6sh5d](https://osf.io/6sh5d/) · [Data descriptor](https://doi.org/10.1016/j.csl.2026.101964). The input ledger pins the sampled bytes and records provider EDF identifiers.
- [Kara One, University of Toronto](https://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html). Use is restricted to academic non-profit purposes. Cite Shunan Zhao and Frank Rudzicz (2015), *Classifying phonological categories in imagined and articulated speech*, ICASSP. The package contains no recordings, audio, video or raw archives.

Review dataset terms before reuse or redistribution. Derived tables include public recording codes. The original data remain with the providers.

- [MNE Epochs](https://mne.tools/1.11/generated/mne.Epochs.html) and [Neo AnalogSignal](https://neo.readthedocs.io/en/0.14.6/api_reference.html). Extraction is provided by these libraries. The equality and provenance wrappers are part of this repository.

## Subsequent validation

The [phonological and computational extension](extension.md) reports independent binary contrasts, controlled changes to test exposure and execution costs. [Results](../results/final/exposure_summary.csv) distinguish injected copies from the native interval audit described above.
