# PhonoEEG-Verify links EEG epoch provenance to the robustness of imagined speech decoding

Research manuscript for author review

## Abstract

Reported EEG decoding results depend on which time samples enter an epoch and whether test samples recur in training. We developed PhonoEEG-Verify to trace the source of exported epochs, check event coordinates and identify shared intervals across dataset partitions. We applied it to Mandarin imagined speech and evaluated technical behavior on three additional datasets. In MSEEG, 944 of 3,393 epochs started earlier than the event-based reconstruction. Their offsets matched preceding concatenation boundaries. Reconstruction changed balanced accuracy by 0.86 percentage points on 714 matched trials (95% participant bootstrap interval −4.23 to 6.51). Across novel blocks and vowels, B/F balanced accuracy was 51.90% on 764 trials (48.15–55.08%). In controlled external experiments, placing copies of approximately 10% of held-out observations in training inflated apparent balanced accuracy by 4.61 points in Kara One and 5.40 points in UGR-MINDVOICE. Restoring the original training rosters recovered the reference predictions. Performance effects depended on the mechanism. Source verification, external timing evidence and independent evaluation answer separate questions.

## Introduction

A classifier can exploit experimental structure unrelated to the intended speech contrast. Work on EEG block designs has shown how temporal dependencies can support classification [1]. Segment-level leakage can also change reported model performance [2]. Both risks matter when multiple representations of a recording circulate with event tables, segmented matrices and preprocessing scripts.

EEG-BIDS standardizes how datasets describe events and acquisition metadata [3]. MNE-Python and Neo provide general-purpose representations of continuous and segmented data [4,5]. A complementary task is to establish which samples an exported matrix actually contains, how alternative timing conventions affect predictions, and whether source samples span training and test partitions. An apparently plausible event coordinate can refer to the wrong segment after concatenation. Conversely, a precisely matched epoch may share the same erroneous clock as its source.

We studied five questions. How often did exported MSEEG epochs disagree with recording coordinates? Did B/F discrimination transfer across blocks and vowel contexts? What information did experimental metadata and task phase contribute? Did transfer extend to unseen tones? Finally, how well did the audit and its interpretation transfer to other public speech datasets? We separated native discrepancies from controlled perturbations throughout.

## Methods

### Source audit

We analyzed the imagined-speech component of MSEEG v1 [6]. We used ten continuous SET/FDT pairs and 3,393 exported matrices of 62 channels and 1,100 samples at 500 Hz. The original and reconstructed candidate starts were the linked original event latency and the current event latency, respectively, each minus 100 samples in the project coordinate convention. We compared the exported values with candidate windows and examined discontinuity offsets. A separate reader checked both sets of window digests. Full-source searches for 35 selected sentinel epochs provided a further check.

The software uses zero-based, half-open intervals. It checks candidate shape, recording bounds, declared breaks and compatible numerical representations. It screens a single channel for candidate origins, then compares all channels and samples. Search stops at a second exact match because uniqueness has already failed. A sweep through sorted intervals identifies connected components of shared samples. When origin is unresolved, the reported group is provisional. A file-level clock check flags discrepancies greater than half a sample. The signed offset in the generic API is observed minus requested start. For the MSEEG reconstruction we report reconstructed minus exported start.

The optional review command reconciles an event coordinate only when an external timing record agrees with the uniquely located window, any available onset also agrees, and a reviewer explicitly approves the change. It preserves inputs, writes a derivative and repeats the checks. The reviewer must establish that the corroborating source is independent.

### Decoding and inference

A pilot informed our B/F contrast and reference pipeline. We retained complete pairs within participant, recording block, vowel and tone. The reference used 32 channels, a one-second window starting 100 ms after the imagery marker, 1–30 Hz filtering, shrinkage covariance and linear support vector classification. Training excluded the test block and, where specified, the test vowel or tone. Fitted transforms used training observations only. We examined 22 configurations on the same reconstructed sample [see model specifications](../docs/robustness.md). A separate comparison excluded cross-trial window overlap and retained 714 matched observations under both timing conventions. Phase analyses included listening, preparation, imagery and pre-cue windows.

We calculated mean class recall within each participant and averaged participants equally. We report paired percentage-point changes and participant bootstrap intervals. The reference consonant test used 256 conditional item-pair permutations. All model comparisons and subsequent external perturbations were exploratory. Intervals are unadjusted for multiplicity. We did not use performance to resolve uncertain timestamps.

### External evaluations

We inspected 3M-CPSEED, Kara One and UGR-MINDVOICE [7–9]. In the controlled technical benchmark, each of 48 recording IDs contributed three anchors. Each anchor generated an intact request, eight determinate faults and an ambiguous duplicate. MNE and Neo workflows included explicit equality and search wrappers. We also introduced drift, resets, discontinuities, changed representations and shared clock errors. The [technical supplement](../docs/validation.md) documents source selection, chronology, individual checks and limitations.

For 3M-CPSEED, we used two interpretations of the released event coordinates. We compared ten-class trial-code predictions on common windows, holding out a session and the ten-position ordinal group containing the test trial. The analysis was stratified by EDF frequency. The trial-code order was shared across files. We could not independently assign an imagery onset and a phonological label to each code.

We used the first two seconds of Kara One thinking intervals to define a one-second analysis window starting 500 ms after interval onset. Among 14 records, six satisfied the prompt-count and agreement rule, yielding 156 /piy/ and /tiy/ trials. We used four stratified folds per person. In UGR-MINDVOICE, 15 participants contributed 300 silent P/T trials from the first session. The one-second window began at the released speech marker. We held out one vowel at a time. We compared log-power logistic regression, broadband covariance SVM and alpha/beta covariance SVM. The splits are within-person and answer different generalization questions.

After the initial training-based contamination grid produced identical low-dose settings through rounding and saturated one high-dose condition, we added a test-based experiment. We sampled approximately 5%, 10% and 20% of test identities in each dataset across ten seeded assignments. We replaced same-class training rows with held-out copies, preserving training size and class counts. We then removed conflicts identified by source interval grouping, restored missing training rows from the original roster and refitted affected folds. We averaged repeated log-power estimates per person before 10,000 paired participant bootstrap draws. The [analysis supplement](../docs/extension.md) specifies all perturbations, denominators, software operations and timing procedures.

## Results

### Epoch provenance and phonological transfer

Five MSEEG records contained all 944 discrepancies (27.82%). Within each affected recording, every offset equaled the integer part of the preceding concatenation boundary. The offsets ranged from 604,800 to 1,992,850 samples. These observations support a segment-relative coordinate explanation. They cannot identify the exact historical processing step. Reconstruction changed mean balanced accuracy by +0.86 points (−4.23 to +6.51).

The reference model reached 49.21% under held-out blocks and 51.90% with both block and vowel held out (48.15–55.08%, conditional p = 0.203). The highest observed estimate among 22 configurations was 54.40% for beta covariance. Its paired difference from the reference was +2.49 points (−2.17 to +6.62). All 21 intervals for model differences from the reference included zero.

Adding EEG to metadata changed accuracy by +3.47 points (−1.65 to +8.25). Listening exceeded pre-cue performance by 9.40 points (3.61 to 15.72) with causal filtering. The difference was sensitive to filtering. Listening-to-imagery transfer reached 50.47%. Holding out both block and tone yielded 48.18%, and holding out block, tone and vowel yielded 52.11%. The [full table](../results/estimates.csv) reports the corresponding intervals.

### External evidence and interventions

The basic benchmark identified 1,152 of 1,152 determinate faults, located 720 of 720 simple shifts, produced no alerts on 144 intact controls and abstained on 144 ambiguous copies. The search-enhanced MNE and Neo implementations matched these outcomes. In the stress suite only 432 of 1,872 planted changes of origin yielded the exact signed offset across mechanisms. Shared clock shifts could remain invisible.

In 3M-CPSEED at 500 Hz, balanced accuracy changed from 9.77% to 9.75% across the two clocks under the stricter split, a difference of −0.02 points (−1.35 to +1.37). Predictions differed on 1,583 of 1,767 rows. At 1,000 Hz the two coordinates produced identical predictions on 973 rows. The native repeated intervals in Kara One MM20 occurred in the speaking list. We found no basis for attributing those repeats to the selected thinking windows.

![Test exposure experiment](../docs/figures/Fig14_exposure.png)

**Figure 1.** Apparent gain from copying held-out observations into training. Error bars show participant bootstrap intervals. These manipulations were performed by the authors of this reanalysis.

| Test exposure target | Kara One change in pp (95% interval) | UGR-MINDVOICE change in pp (95% interval) |
|---|---:|---:|
| 5% | +2.21 (0.64 to 4.13) | +2.87 (1.83 to 3.87) |
| 10% | +4.61 (2.24 to 7.01) | +5.40 (3.77 to 7.13) |
| 20% | +8.44 (5.92 to 10.76) | +10.47 (8.00 to 13.13) |

At the 10% target, 16/156 and 30/300 test identities were exposed, respectively. Reference accuracies of 52.08% and 46.00% rose to 56.69% and 51.40%. After roster restoration all predictions agreed with the reference. The initial extreme control exposed all 300 Spanish test rows and yielded 100% apparent log-power accuracy. This illustrates the failure of that split. Variable shifts changed log-power balanced accuracy by −5.56 points in Kara One and −1.00 point in UGR-MINDVOICE. Effects varied with representation and shift direction.

### Computational cost

All 108 timed measurements satisfied the expected decisions across two array tasks and three synthetic workloads. For 1,000 half-second epochs from 30 minutes of 128-channel data at 1 kHz, median single-worker search times were 1.02 s for the PhonoEEG-Verify primitives, 2.44 s for NumPy with an alternate search, 6.82 s for MNE with search and 5.59 s for Neo with search. The respective sampled process peaks were 1,250, 1,252, 3,057 and 1,260 MiB. Direct NumPy was slightly faster on the smallest search workload. Additional workers did not improve median search time on this host. These timings concern the measured wrappers, data types and runtime. File-level reporting and data acquisition were outside the search timer.

## Discussion

The principal distinction is between recovering a signal segment and interpreting its time origin. A repeatable discrepancy can be large in samples yet have an uncertain average effect on weakly discriminative signals. Aggregate performance may also conceal changes to individual predictions. Conversely, even modest exposure of held-out examples can produce a measurable apparent gain. Reporting counts of affected windows, signed offsets, prediction disagreement and source-independent evaluation together makes these outcomes easier to distinguish.

The contribution of the software is an inspectable link between source evidence, split membership, uncertainty and reviewed interventions. The equivalent search implementations matched its basic detection performance. Exact search requires a common signal representation. Filtering, re-referencing and missing samples can prevent localization. A common error shared by both timing sources requires an independent reference. Direct interval overlap checks also cannot exclude dependencies from filtering, temporal autocorrelation or task order.

The modest participant counts, exploratory selection of the B/F contrast, multiple unadjusted comparisons, exclusion of eight English recordings and limited Spanish session coverage constrain inference. The controlled copies represent a known mechanism. They do not establish contamination in any previously published model. Restoration required a trusted training roster. New studies should retain raw event logs, unmodified epoch identifiers and complete fold assignments.

## Availability and declarations

The repository includes the source code, derived results, input ledgers, offline examples and notebooks. Raw EEG remains with the data providers. This secondary analysis used existing public data and synthetic controls. Institutional requirements, authorship, funding, competing interests and the final archived software identifier require author confirmation before submission.

## References

1. [The Perils and Pitfalls of Block Design for EEG Classification Experiments](https://pubmed.ncbi.nlm.nih.gov/33211652/).
2. [Data leakage in deep learning studies of translational EEG](https://pubmed.ncbi.nlm.nih.gov/38765672/).
3. [EEG-BIDS, an extension to the brain imaging data structure for electroencephalography](https://doi.org/10.1038/s41597-019-0104-8).
4. [MEG and EEG data analysis with MNE-Python](https://doi.org/10.3389/fnins.2013.00267).
5. [Neo, an object model for handling electrophysiology data in multiple formats](https://pubmed.ncbi.nlm.nih.gov/24600386/).
6. [MSEEG, an EEG-based dataset for Mandarin imagined speech BCI, v1](https://doi.org/10.5281/zenodo.10797879).
7. [3M-CPSEED, an EEG-based dataset for Chinese Pinyin production in overt, mouthed, and imagined speech](https://doi.org/10.1038/s41597-025-06346-1). [OpenNeuro release](https://openneuro.org/datasets/ds006465/versions/2.0.0).
8. Zhao S, Rudzicz F. Classifying phonological categories in imagined and articulated speech. ICASSP, 2015. [Kara One](https://www.cs.toronto.edu/~complingweb/data/karaOne/karaOne.html).
9. [UGR-MINDVOICE, a multimodal EEG-audio dataset for overt and covert Iberian Spanish speech production](https://doi.org/10.1016/j.csl.2026.101964). [Data](https://osf.io/6sh5d/).
