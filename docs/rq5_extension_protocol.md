# RQ5 extension | Local analysis plan

Written after the first six Kara One tests and the MM15/MM20 follow-up, before scoring the expanded benchmark or fitting the external models. This is a dated workflow record, not a public preregistration. The extension is exploratory. Keep the first snapshot unchanged.

## Scope and selection

Read all 14 official Kara One archives, retaining member hashes and source provenance. Use the same stored representation for the original six people, selected by archive order. Prefer the first FDT with a compatible SET for new participants, otherwise verified CNT. Inspect all available epoch index lists for bounds, repeated coordinates, overlap and reversals. Re-extract all valid intervals, compare hashes within list and distinguish timestamps from independent physiological measurements. Check overlaps across lists separately. Preserve original one-based, inclusive indices for reporting. No automatic edits. Only MM08 has the earlier independent exported length check. Do not infer exact label alignment from row numbers.

Repeat the unchanged 30 controlled cases per recording from rq5_protocol.txt. Use one participant as one unit. Report the six repeat checks and the eight added participants separately. The eight are an extension after prior inspection, not a new blind validation set.

## Equal checks

Compare the same declared start, length, boundaries, reference and candidate. Use MNE-Python Epochs and Neo AnalogSignal.time_slice for re-extraction, then an identical explicit equality check. Add declared-boundary handling in each wrapper. Compare a second tier with the same independent all-channel source search added to both libraries. Neither Python library claims a built-in provenance detector. Give no penalty for missing outputs outside each task. Report alerts, intact false alarms, signed localization and abstention separately. No runtime ranking.

## Stress tests

Per participant and anchor, test cumulative rounding drift, drift with reset, hidden jump, shift with sample loss, local repetition, shift with changed channel order, gain, re-reference, filtering and missing values, shift with a declared boundary, shift with a second source, plus a valid shorter prefix and a shared wrong origin. The last two test non-identifiability without an independent length or time reference. Separate detecting a difference from naming its cause or recovering its displacement. Keep each constructed source offset in the scoring key, including for transformed epochs. Report the count of unrecoverable offsets.

## Downstream impact

3M-CPSEED version 2.0.0. Exclude all paths with nonunique EDF identity before fitting. Retain IDs with at least two distinct eligible sessions. Compare literal event samples and round-to-nearest onset seconds multiplied by EDF rate, on the intersection of valid one-second windows beginning at each coordinate. No inferred ground-truth onset. Target the ten trial_type codes. Within participant hold out one whole session at a time and exclude the same ordinal positions from training in a second, stricter analysis because label order recurs. For that control hold out a session and a contiguous block of ten positions, removing this ordinal block in every training session. Require all ten classes in training. Pool test predictions per participant, restrict the comparison to common predictions and count missing classes. Use training-only standardization and fixed class-balanced logistic regression (C=1) on log band powers (4–8, 8–13, 13–30 Hz, excluding upper edge) from non-Status EEG channels. No tuning. Include a matched trial-position lookup as a diagnostic on held-out sessions. Report participant mean balanced accuracy, paired change in percentage points (onset minus sample), predicted class disagreement and a percentile interval from 10,000 participant resamples. Report 500 Hz and identical-clock 1000 Hz separately. These are tests of sensitivity to file conventions, not estimates of phonetic imagery performance.

Kara One. For any repeated speaking indices compare classification of odd/even interval slots in a pair under a split permitting duplicates and a split purged of overlapping source intervals. This is a structural leakage probe, not a phoneme task. Use first 500 ms, matched held-out folds and class counts, 1-nearest-neighbor and linear logistic regression. Report descriptive changes only for exposed participants. No claim about what a published pipeline did.
