# Figure legends

[Figure 1. Study design](figures/Fig01_study_design.pdf)
The temporal audit covers all 3,393 exported imagined-speech epochs. Of the 775 B/F candidates, 764 form complete pairs for analysis across blocks and vowels. The separate correction analysis compares 714 common epochs. OAS denotes oracle approximating shrinkage. RQ5 evaluates the audit on external recordings.

[Figure 2. Epoch alignment and validation strategy](figures/Fig02_RQ1_temporal_integrity.pdf)
A shows the numbers of aligned and displaced epochs per participant. B shows the displacement after concatenation in minutes. C gives matched changes in balanced accuracy under different reconstruction or splitting strategies. Zero represents no change.

[Figure 3. Generalization across consonant contexts](figures/Fig03_RQ2_consonant_generalization.pdf)
The two columns correspond to RQ2.1 and RQ2.2. A compares five classifiers with covariance and spectral features. The outline marks the exploratory model chosen after the pilot. B shows the ten participant estimates and their mean. C compares familiar and unfamiliar vowels with the same test items and training volume.

[Figure 4. Trial phase and metadata controls](figures/Fig04_RQ3_experimental_confounds.pdf)
A compares EEG and metadata predictors. B and C use 400 ms windows across trial phases, with causal filtering or no additional filter. D tests transfer from listening to imagery across disjoint blocks. The source recordings had already undergone preprocessing.

[Figure 5. Generalization across tones and vowels](figures/Fig05_RQ4_tonal_generalization.pdf)
A identifies which contexts were withheld in each regime. B reports balanced accuracy across common test items. C shows how estimates changed as constraints were added. A wide interval around zero leaves the degree of transfer uncertain.

[Figure 6. Study synthesis](figures/Fig06_results_synthesis.pdf)
A shows each participant’s change in accuracy on 714 matched epochs. B places five selected estimates on a percentage-point scale. Blue points show the reference accuracy minus chance for RQ2.2 and RQ4; teal points show paired changes for RQ1, RQ2.3 (alpha + beta minus the broadband reference), and RQ3 (EEG added to metadata). The rows represent distinct estimands. C summarizes the temporal discrepancies, highest observed BA and the 21 exploratory intervals that include zero.

[Figure 7. Model dependence under a new block and vowel](figures/Fig07_RQ2_3_robustness.pdf)
All 22 unique configurations are grouped by representation. A reports BA for the same 764 test epochs per configuration. B shows within-participant differences from the fixed reference. C shows F recall (sensitivity, blue circles) and B recall (specificity, orange squares). D shows ROC AUC and MCC. Gray shading identifies the reference; green shading identifies alpha, beta and alpha + beta. Intervals in A and B are exploratory and unadjusted. C and D show participant means; their intervals are in the consolidated CSV. All 21 paired BA intervals include zero.

[Figure 8. External audit](figures/Fig08_RQ5_validation.pdf)
A gives native file observations, with different units for each collection. B summarizes 30 checks per signal excerpt. C compares range, count and value-only checks with the complete audit. Value-only equality omits the explicit boundary check used in Figure 9. The exact interval refers to participants passing all 30 checks.

[Figure 9. Equivalent checks and combined errors](figures/Fig09_RQ5_tools.pdf)
A compares equality and source search on the same arrays. Both libraries use explicit wrappers. The two search conditions use the same added source search. Dashes indicate endpoints the procedure does not return. B separates detecting content changes from recovering a displacement. A shorter prefix has no start shift.

[Figure 10. Native clocks and source overlap](figures/Fig10_RQ5_decoding.pdf)
A gives participant-level ten-class balanced accuracy at 500 Hz with both session and positions held out. B shows paired mean changes for two splits, with 95% participant-bootstrap intervals. C shows binary slot classification for MM20 with and without shared samples in training. The latter is a within-person diagnostic only. The three panels do not share an accuracy scale.

BA denotes balanced accuracy. Differences are in percentage points. The figures report observed file properties and controlled tests, without assigning physiological onset from these checks.

[Figure S1. Interval structure and split sensitivity](figures/FigS1_RQ5_intervals.pdf)
A and B compare row-based assignment with the gap order suggested by MM08. C shows the duration of each second slot in P02. Orange points exceed the exploratory 10 s screen. D reports 50 alternative splits of MM20 and their medians. Each point is a split of the same recording. See [the full definitions and gap counts](validation.md).

[Figure 11. Perturbations in binary decoding](figures/Fig11_controlled_effects.pdf)

Differences from each model's own reference condition. Error bars show unadjusted 95% participant bootstrap intervals. Heavy copying exposes 96/156 English and 300/300 Spanish test trials. The combined condition uses jitter, nominal 10% training copies and 10% nominal label flips.

[Figure 12. Computational cost](figures/Fig12_computational_cost.pdf)

Single-worker search time and process peak memory for matched operations. Each configuration has three measurements following warm-up. RSS includes setup and both tasks. See [workloads](extension.md).

[Figure 13. Study synthesis](figures/Fig13_synthesis.pdf)

The first two contrasts compare existing time references. The other two summarize controlled exposure of approximately 10% of test observations to the training set, using log-power logistic regression. The tasks have different targets. No pooled effect was estimated.

[Figure 14. Test exposure](figures/Fig14_exposure.pdf)

Each condition uses ten selections of test identities, averaged within participant before bootstrapping. Lines connect observed targets. The [exposure table](../results/final/exposure_summary.csv) gives actual trial counts.
