# Use PhonoEEG-Verify on another recording

The core question is whether a stored epoch can be located uniquely in a continuous array in the same representation. The tool accepts arrays from any EEG task. The optional clock check compares event fields. Neither check establishes a participant's intent or actual speech onset.

## Start with a copy

Use one recording per call. Do not concatenate participants. Keep the continuous acquisition and an independently exported set of epochs. Keep acquisition and presentation logs separate. The audit writes to a new directory and does not edit inputs.

| Input | Schema |
|---|---|
| signal.npy | numeric array, channels × samples |
| epochs.npy | numeric array, trials × channels × samples |
| events.csv | unique id, epoch_index starting at 0, expected_start in samples |
| optional events fields | onset in seconds, expected_length in samples, split (train/test or fold name) |
| boundaries.csv | optional boundary_sample, the first sample after each break |

Use the same channel order, numeric dtype, units, reference and filtering. If the candidate is filtered, use the corresponding filtered continuous record. Load only arrays from a trusted source. Object arrays are rejected. The first sample is 0 and stops are exclusive. For a one-based inclusive MATLAB pair [a,b] use start=a−1, stop=b. Give a sampling rate with onset. Derive expected_start independently of the exported epoch whenever possible.

From a project checkout with dependencies installed, use the module directly. An optional wheel installs the same public API elsewhere.

~~~powershell
$Python = (Resolve-Path '.\.venv312\Scripts\python.exe').Path
& $Python -m phono_verify audit --signal signal.npy --epochs epochs.npy --events events.csv --boundaries boundaries.csv --fs 1000 --out audit-001
& $Python -m phono_verify intervals windows.csv --samples 1000000 --out overlaps.csv
& $Python -m phono_verify clocks clock.csv --fs 1000 --samples 1000000 --out timing.csv
~~~

The last two commands also work without EEG. Supply start and stop columns for intervals, optionally split. Supply onset in seconds and sample as integers for clocks. A conflict exceeds half a sample. The sweep groups windows sharing at least one sample, including linked chains. Keep each group in a single fold. Adjacent windows without shared samples are distinct. Filtering can still create dependencies across nearby windows. Use an appropriate separation margin when designing folds.

## Example without data downloads

~~~python
import numpy as np
from phono_verify import check_epoch, intervals
x = np.random.default_rng(42).normal(size=(4, 2000))
result = check_epoch(x, x[:, 735:935].copy(), 750, expected_length=200)
assert result["offset_samples"] == -15
flags = intervals({"start": [0, 120, 360], "stop": [200, 320, 480],
                   "split": ["train", "test", "test"]}, n_samples=2000)
assert flags.split_conflict.tolist() == [True, True, False]
~~~

An offset of −15 samples means that the unique matching window started 15 samples earlier than the declared event. Confirm the timing against independent logs before replacing an epoch. A repeated region requires abstention. A failed match could reflect a transform, changed content or unavailable source. Check evidence.csv for the proposed next inspection and summary.json for source digests. Split findings that rely on provisional origins require review.

## Collection planning

For each trial record a unique ID, intended phoneme, randomized position, block, presentation time, sample trigger and any device resets. Preserve untouched timestamps, monitor dropped events and save one hardware synchronization channel where possible. The tool can audit the resulting files. It cannot infer missing hardware timing. For an existing protocol compare block and pre-cue controls and inspect whether repeated regions or clock conflicts are concentrated in particular blocks before fitting a decoder.

## Review and reconcile events

Run the self-contained example from the project root. Open the HTML file under outputs/examples/synthetic/audit and compare it with the recheck directory.

~~~powershell
python -m evaluation.examples outputs/examples
~~~

For your own data, use the same signal, epochs, events, boundaries, fs and out arguments as the audit command, replacing phono_verify audit with phono_review. Each run needs a new output directory.

~~~powershell
python -m phono_review --signal signal.npy --epochs epochs.npy --events events.csv --fs 500 --boundaries boundaries.csv --out outputs/review
python -m phono_review --signal signal.npy --epochs epochs.npy --events events.csv --fs 500 --boundaries boundaries.csv --reference reviewed.csv --out outputs/proposal
python -m phono_review --signal signal.npy --epochs epochs.npy --events events.csv --fs 500 --boundaries boundaries.csv --reference reviewed.csv --apply --out outputs/approved
~~~

The report is self-contained HTML. The review queue shows unresolved, displaced, clock-conflicting and split-conflicting windows. Source groups apply within a single recording. Combine recording ID with group ID before using multiple recordings. Groups with provisional origins do not establish independence. Review raw metadata in a text editor or import identifiers explicitly as text.

The optional reviewed.csv contains id, verified_start, source and approved. Supply integer sample indices and a nonempty source description for each decision. Use yes or no for approval. Obtain timing evidence independently and confirm units, sample rate and index base. The software cannot authenticate an external log. The following row applies only to the synthetic demonstration.

~~~csv
id,verified_start,source,approved
T02,300,synthetic acquisition log,yes
~~~

A proposal requires a unique shifted match at the independently supplied coordinate and agreement with any supplied onset. Approval and the apply flag write a new corrected_events.csv and repeat the audit. Only expected_start is updated. Other event fields are retained. The software does not rewrite samples, regenerate a different epoch, infer labels, or automatically resolve split conflicts. Use separately verified triggers to re-extract windows when the original epoch itself is wrong. Always inspect recheck/report.html. The synthetic example deliberately retains two conflicting split rows after its one timing correction.
