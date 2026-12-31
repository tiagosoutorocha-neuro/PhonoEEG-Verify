# RQ2.3. Does B/F transfer depend on the model?

The reference uses broadband OAS covariance with a linear SVM. We kept the reference fixed after the pilot. RQ2.3 measures how much the RQ2.2 estimate changes when a feature set or classifier changes. This comparison was added after the original analysis.

## Reference comparison and completed refit

We used the reconstructed V1 test predictions from run `0e52350bbf8d5025`. Each model saw the same 764 test epochs across ten participants. The 382 B/F pairs match participant, block, vowel and tone. Each participant contributes one estimate per method. Training excludes both the test block and the test vowel for that participant. This design evaluates transfer within a participant.

The analysis includes ten combinations of two representations (OAS covariance or Welch spectral power) with five classifiers (linear SVM, RBF SVM, logistic regression, shrinkage LDA and random forest). Three additional linear SVMs use covariance filtered at 4–8, 8–13 or 13–30 Hz. All configurations use the original one-second window. We examined individual bands because the multiband analysis uses those same components. Other historical window and montage variants are outside this comparison.

Nine more configurations were fitted on the reconstructed EEG in run `20261230-192354-285304`, yielding 22 unique configurations. The consolidation removes the repeated reference from that run, matches all trial identities and labels to the archived data, and verifies exact agreement of its 764 reference labels and decision scores. The original 13-configuration table remains intact.

The rebuild checks archived participant checkpoints, alignment hashes, trial identities, block and vowel exclusions and class labels, and checks the completed local run manifest and participant tables. It recomputes all metrics from the predictions and reconciles 130 archived participant-level BA estimates with the original table. The [consolidated manifest](../results/rq23_final/manifest.json) identifies the verified run files. The consolidated [participant table](../results/rq23_final/by_subject.csv) contains 220 rows, with 16,808 predictions underlying the summary across repeated evaluations of the same 764 epochs. See [summary](../results/rq23_final/summary.csv) and [selected paired contrasts](../results/rq23_final/contrasts.csv).

## Metrics

- F is positive. Sensitivity is correct F predictions divided by all F trials. Specificity is correct B predictions divided by all B trials. Average each rate equally over vowels within participant. BA is the mean of those two rates.
- ROC AUC compares scores within each held-out block and vowel. Give ties half credit. Weight blocks by their trial counts within a vowel, then average vowels equally. Scores from different classifiers are never ranked together.
- MCC uses each participant's pooled confusion counts. Assign zero when the predictions are constant. The pooled counts can imply slightly different recalls from the vowel-weighted rates.
- Average participants equally. For each model subtract the reference BA within each participant before averaging. Intervals are the 2.5th and 97.5th percentiles of 20,000 participant resamples with seed 31031. All intervals are unadjusted. The CSV stores fractions for BA, recalls and differences. Multiply by 100 for percentages and percentage points.

## Results and interpretation

The reference BA was 51.90%. Alpha (8–13 Hz) reached 54.02% and beta (13–30 Hz) reached 54.40%. Their paired differences were +2.12 and +2.49 percentage points, respectively. Alpha + beta reached 54.08%; its paired difference from the reference was +2.18 points (95% CI −0.65 to +4.97). Seven participants improved and three worsened. Recall was similar for both consonants (54.03% for F and 54.13% for B). The difference from alpha alone was +0.06 points (−4.38 to +4.68). The log-Euclidean MDM achieved the highest AUC (0.567), with BA of 51.55%.

Adding signed imaginary coherency to regional power changed BA by −0.42 points (−2.77 to +2.37). This finding applies to the chosen short-window representation. It cannot exclude useful contributions from other connectivity measures or designs.

All 21 intervals for a paired BA difference from the reference included zero. An interval for a single method relative to chance answers a different question from a paired comparison with the reference. The selected contrasts are descriptive extensions of the same exploratory analysis. No multiplicity adjustment was applied, and no additional independent participants were evaluated. Selecting the highest observed mean would require a separate evaluation on unseen data.

## Nine additional configurations (completed)

The [refit command](reproduction.md) verifies the 62-channel, 1,100-sample reconstructed epochs against the original hashes. It reruns the reference and checks its predicted labels against the archive before accepting participant results. All additional configurations use the same 32-channel input, epoch window, pairs and exclusions. There is no tuning on test data.

1. Four linear SVMs concatenate training-referenced covariance coordinates for theta and alpha, theta and beta, alpha and beta, or all three bands.
2. Filter-bank CSP uses the two extreme filters at each end of the generalized eigenspectrum per band, fitted on training data. Log relative variances enter shrinkage LDA.
3. A log-Euclidean minimum-distance classifier compares the broadband log covariance with each training class mean in log space.
4. Three logistic regressions use regional log power, signed imaginary coherency, or both. We average three sensors for each of eight bilateral frontal, frontocentral, central and temporal groups. Each one-second epoch uses three DPSS tapers (time-bandwidth product 2), with frequency bins 8–12 and 13–30 Hz. The 28 unique edges per band use a fixed region order. These short-window estimates are exploratory sensor features. Their reliability and anatomical interpretation remain untested.

Scaling, covariance references and spatial filters that depend on multiple trials are fitted on training data only. The original refit results remain in a separate local folder. The reporting snapshot uses their verified derived metrics. No additional model replaces the reference in the other research questions.
