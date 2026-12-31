# Temporal alignment and consonant decoding in MSEEG

The study asks whether the distributed imagined-speech epochs correspond to the event coordinates in the continuous EEG, and whether reconstruction changes the evidence for B/F discrimination across contexts.

## RQ1. How many epochs were displaced?

We compared timestamps in the current EEGLAB event table with the linked original event table. For this export, the original zero-based start was `urevent.latency - 100`. Reconstruction used `event.latency - 100`. Both windows contained 1,100 samples at 500 Hz. The offset below is the reconstructed start minus the exported start.

| Participant | Exported | Shifted | Offset in samples | Offset in minutes |
| --- | ---: | ---: | ---: | ---: |
| S4 | 301 | 175 | 1,197,900 | 39.93 |
| S5 | 293 | 210 | 883,500 | 29.45 |
| S9 | 349 | 139 | 1,992,850 | 66.43 |
| S10 | 350 | 280 | 604,800 | 20.16 |
| S11 | 350 | 140 | 1,817,000 | 60.57 |

S1, S2, S3, S7 and S8 had no displaced epochs. Across all ten participants, 2,449 epochs agreed and 944 differed (27.82%). Every difference equaled the integer part of the preceding concatenation boundary. These findings are consistent with using segment-local coordinates after concatenation.

A separate implementation reread all ten SET/FDT pairs and checked 3,393 original and 3,393 reconstructed content hashes. A full-record search for 35 selected epochs confirmed 22 aligned and 13 shifted matches. Both implementations used the same recordings. The exact historical extraction script remains uncertain. The published example extracts 1,000 samples, whereas the distributed matrices contain 1,100. The audit establishes where the samples came from. It cannot establish the physical onset of a stimulus or the subjective onset of imagined speech.

**Effect of reconstruction.** We excluded overlapping windows across trial identifiers and retained complete pairs. On the resulting 714 common epochs, mean balanced accuracy changed by +0.86 percentage points (95% CI −4.23 to +6.51). The random versus held-out block contrast was +0.60 points (−1.87 to +3.05). Replacing one matched training pair with a pair from the test block changed accuracy by −0.74 points (−2.90 to +0.99).

## RQ2. Does B/F classification generalize across contexts?

RQ2.1 holds out a recording block. RQ2.2 also holds out the target vowel. RQ2.3 asks whether the conclusion under the second condition depends on model choice.

The B/F contrast crossed two vowels, A and U. Of 775 candidates, 764 belonged to complete pairs within participant, block, vowel and tone. Reconstruction recovered 212 of those 764. The classifier used 32 channels, a one-second window beginning 100 ms after the imagery marker, a 1–30 Hz filter, OAS covariance and a linear support vector machine. Fitted transforms used training observations only.

Mean balanced accuracy was 49.21% in held-out blocks and 51.90% with both a held-out block and vowel (95% CI 48.15–55.08%, conditional item-pair permutation p = 0.203125 across 256 configurations). With equal training size and common targets, the seen-minus-unseen vowel contrast was −4.04 points (−10.40 to +1.86). Neither contrast establishes equivalence. The pilot informed the model and phonological contrast. The analysis is exploratory.

### RQ2.3. How sensitive is the estimate to the representation and classifier?

The consolidated analysis includes 22 fixed configurations on the same 764 reconstructed epochs. It combines 13 archived configurations with nine additional models fitted on the continuous recordings. The rerun reproduced all 764 reference predictions and their decision scores exactly. The reference contributes one row per participant.

The highest mean BA was 54.40% with 13–30 Hz covariance and a linear SVM. Its paired difference from the broadband reference was +2.49 points (95% CI −2.17 to +6.62). F recall reached 60.02% and B recall reached 48.77%. Alpha + beta reached 54.08% BA, with 54.03% F recall and 54.13% B recall; the paired change was +2.18 points (−0.65 to +4.97), with improvement in seven of ten participants. Its difference from alpha alone was +0.06 points (−4.38 to +4.68). The log-Euclidean MDM achieved the highest mean AUC (0.567), with BA of 51.55%.

Adding signed imaginary coherency to regional power changed BA by −0.42 points (−2.77 to +2.37). The experiment does not establish the value of other connectivity measures, window lengths or region choices. All 21 unadjusted intervals for paired differences in BA from the reference included zero. The comparison is exploratory and does not establish superiority or equivalence. See [RQ2.3 methods](robustness.md) and [all 22 configurations](../results/rq23_final/summary.csv).

## RQ3. Could metadata or trial timing account for the results?

Adding EEG to metadata changed accuracy by +3.47 points (−1.65 to +8.25). With causal filtering and a held-out block, listening exceeded the pre-cue window by +9.40 points (+3.61 to +15.72). This secondary comparison was sensitive to filtering. Training on listening and testing on imagery with a new vowel and block yielded 50.47% (47.25–54.35%).

## RQ4. Does transfer extend to new tones?

Mean accuracy reached 48.18% with a held-out block and tone and 52.11% with a held-out block, vowel and tone. The contrast for the additional tone restriction was −0.69 points (−2.96 to +1.84). Evidence for generalization across these contexts remains inconclusive.

## RQ5. Can the audit identify timing errors in independent speech recordings?

The core recovered 210/210 signed shifts in exact copies across 14 Kara One participants. The original six accounted for 90/90 shifts and the eight additional records for 120/120. Neither a correct coordinate nor a high recovery rate establishes physiological onset.

In the 3M-CPSEED ten-class analysis at 500 Hz (11 participants), using onset × rate instead of the literal sample index changed balanced accuracy from 9.77% to 9.75% (-0.02 percentage points, 95% interval -1.35 to +1.37) when both the session and positions were held out. The two prediction series differed on 1,583/1,767 test rows. Observed disagreement (89.59%) was close to the independence reference (89.28%).

With 1-NN, balanced accuracy changed from 73.11% with exposure to 54.55% after purging. With logistic regression, balanced accuracy changed from 57.95% with exposure to 48.11% after purging. The MM20 task concerned paired interval positions. [External results and limitations](validation.md).

## Interpretation

The sample-coordinate discrepancy is systematic. Reconstruction and model choice did not produce a reliably greater estimate of consonant decoding in the respective matched comparisons. The reference remains unchanged for the other research questions. MSEEG intervals use a participant bootstrap with ten participants. RQ5 uses exact binomial intervals for technical passes and participant resampling for clock differences. Resampling trials as independent participants would overstate precision. The analysis did not establish physical amplitude units, so absolute microvolt thresholds were left disabled. The results concern the imagined-speech export in version 1. The other speech conditions remain unaudited here.

[Full estimates](../results/estimates.csv) · [Participant counts](../results/mseeg/audit_subjects.csv) · [Matched comparison](../results/mseeg/matched_correction.csv) · [EEGLAB event conventions](https://eeglab.org/tutorials/ConceptsGuide/Data_Structures.html)

## External sensitivity extension

At a target of 10% of test rows copied into training, apparent log-power balanced accuracy increased by 4.61 points in Kara One and 5.40 points in UGR-MINDVOICE. The [extension](extension.md) documents the controlled mechanism and recovery assumptions. The [manuscript](../manuscript/article.md) integrates the five research questions.
