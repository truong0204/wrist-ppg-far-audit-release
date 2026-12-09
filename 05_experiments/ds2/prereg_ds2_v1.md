# H32 · Replication on a second dataset (Multi-site PPG): analysis plan

Version 1, 9 December 2026. **Frozen** by the commit tagged `prereg-ds2-v1`. Nothing in this plan has been computed on the 17 held-out
participants of the second dataset; their files have never been opened (§1, `05_experiments/ds2/READ_LOG.md`).

## 1. State of knowledge (read first)

- **WildPPG is known.** Every result of stage 1 (prereg v2.2; one confirmatory run, see Incident I1 in
  `05_experiments/DEVIATIONS.md`) and of stage 2 (`prereg_stage2_v1.md`; streams E2 INT8 and E3) on the 13 held-out
  WildPPG participants is known to the author. H-K was rejected in all three WildPPG streams (E2 float, E2 INT8, E3).
  The decision to replicate on a second dataset was taken after these results were known.
- **The second dataset.** Multi-site PPG (Shao et al., arXiv:2605.17859v2), Hugging Face `snowballlab/Multisite-PPG`,
  revision `126068a2b550a935d3503d15169f79c3dd02c368`, CC BY-NC 4.0. Watch device only. Documentation:
  `05_experiments/ds2/DATASET_NOTES.md`.
- **Split.** The string format `Multisite-PPG_<ID>` was committed before any digest was computed; the three IDs with
  the smallest SHA256 are the development participants, **P2, P12, P16**; the other **17 are held out**
  (`dev_split.json`).
- **What has been read of the held-out participants:** the Hugging Face file listing (names and sizes) and the ID
  strings. Their 34 watch files (raw and windowed) were downloaded with mode 000 and never opened; completeness was
  checked by size only (`READ_LOG.md`, `lock_state.json`). Two locks: `05_experiments/ds2/guard.py`
  (`DS2_HELDOUT_OPEN = False`) and the file modes, with 75 tests including child processes that do not import the
  guard (`05_experiments/ds2/test_ds2_lock.py`).
- **Development results seen before freezing** are declared in §11.

## 2. Data preparation (fixed)

`05_experiments/ds2/PREP_DECISIONS.md` (D1–D6 and Amendments A1–A4) is part of this plan: accelerometer divided by
9.80665 (D1); monotonic time (D2, A1); segments split at intervals > 15 ms, ≥ 8 s, resampled per segment, windows
inside segments, concatenated into wear time (D3); injected events on wear time (A3); HMM restarted at each segment
(D4); reference label by nearest `t0_ms` within 0.5 s (D5); green PPG (D6). Implementation:
`05_experiments/ds2/prep.py`, `inject_wear.py`.

**Differences from WildPPG**

| Aspect | WildPPG (stages 1–2) | Multi-site PPG (this plan) |
|---|---|---|
| Wrist sensor | WildPPG wrist unit, green PPG | MAX30101 green PPG, LIS2DW12 accelerometer |
| Accelerometer unit | g | m/s² (inferred, not documented), converted to g (D1) |
| Sampling | one continuous recording per person | 100 Hz with Bluetooth losses and late packets (D2, D3) |
| Wear | one day, one route with a ~3,000 m altitude change, ~13.5 h | 2–6 days, self-chosen urban routines, devices removed at night; 6–54 h per person |
| Time axis of the analysis | recording time | concatenated wear time (D3); calendar time and day index descriptive |
| Reference label | 8-s windows on a 2-s grid, 0 = removed | 8-s windows with a 1-s stride, rejected windows absent (D5) |
| Altitude | barometric | none |
| Participants | 16 (13 held out) | 20 (17 held out); 19 female, 1 male |
| Motion-state occupancy, development (rest / light / vigorous) | 0.24–0.36 / 0.39–0.52 / 0.22–0.25 | 0.46–0.55 / 0.27–0.40 / 0.14–0.26 |

Fixed sentence on the last row: "The motion-state thresholds (0.02 and 0.10 g) were not re-examined on this sensor;
differences in state occupancy between the datasets cannot be separated into differences of sensor and differences of
daily activity."

## 3. Streams and hypotheses

| Stream | Definition | Gate (monitored) |
|---|---|---|
| E2 | the stage-1 E2 float, seeds 0–4 (`fcn_all_seed<k>.pt`), unchanged | E2's θ |
| E3 | the stage-2 E3 (`05_experiments/stage2/e3.py`), λ = 0.5, β = 1 | θ3 = 0.01801 |
| REF | HR = the reference label (D5), no HMM | label present |

For **each stream separately**, the stage-1 sequence and decision rules are applied unchanged (prereg v2.2
§4.1–§4.3), with the stage-1 code used by import (`h32.confirm`):
1. **H-K** (X2, person-cluster bootstrap); Y2 as in stage 1;
2. **H-K1**, only if H-K is rejected (fixed sequence);
3. **p_order** (time-order control). The dAlt regression is **dropped** (no altitude) and is not replaced by any
   other variable;
4. **H-R** (t test against 6/7 per monitored hour), with **R vs R-thin** as description.

Unchanged and not settable here: blocks (L = 300), debounce, refractory, motion states (edges 0.02, 0.10 g), rules
K, K m=1, R, R-thin, R-sel, ACI with r, n′, w; X1, X2, Y2, H-K1, p_order with their draws and seeds; the injected
events and the masking simulation (on wear time, A3).

**Seeds.** E2 as in stage 1. E3 and REF are deterministic; their clean stream is the same under every seed key, and
only the injection schedules tied to the seed key differ (as for E3 in stage 2).

**No power analysis.** None of the tests has a power analysis; with 17 persons and the number of evaluable cells
reported, a test that does not reject is not evidence for the hypothesis it tests.

**No pooling across datasets.** No statistic combines WildPPG and Multi-site PPG: no pooled test, no meta-analysis,
no ratio between the datasets. The two datasets are shown side by side in one table (§7), each with its own branches.
No multiplicity correction.

**Known limit.** At lag-1 dependence of block scores like that of WildPPG (pooled lag-1 autocorrelation about 0.20
in all three WildPPG streams), the simulated size of X2 is about 0.10, not 0.05 (prereg v2.2 §4.1b).

**Last confirmatory analysis.** This replication is the last confirmatory analysis of this study. No further dataset, estimator or stream is added after its results are known; any later analysis is reported as exploratory.

**Multi-day wear.** The block clock counts monitored windows in wear time, so the calibration blocks of a state fall
on the first day(s) and its test blocks on later days (on development: K calibration on day 0 or days 0–1, tests on
days 0–4). The number of K test blocks and the fraction exceeding their threshold are reported by day index for each
stream, as description, without a test; this does not replace the dAlt analysis of WildPPG.

**Role of REF, written in advance.** REF uses the ECG-derived label as heart rate, so it carries no estimation error.
- If REF's H-K is rejected, the fixed sentence states that the rejection on this dataset cannot be attributed to
  estimation error alone.
- If REF's H-K is not rejected while E2's or E3's is rejected, the fixed sentence states that the rejection on this
  dataset is tied to the estimated heart rate and says nothing about the true heart rate.
- No causal statement is made in either direction. REF is monitored only where the ECG passed the dataset's checks,
  so its monitored set differs from E2's and E3's (§6).

## 4. Missing data, evaluable cells, integrity

- Rules of prereg v2.2 §4.0 (rev 8) unchanged: a person is excluded from a test only if they have no test block of
  that rule in all five seed keys. **No exclusion by hours:** a short recording enters only through the definition of
  an evaluable cell (at least one test block of K in at least one seed key, `n_cells` of `h32.confirm.h_k`).
- **Fewer than 20 evaluable cells** for K in a stream: that stream is reported as description only, without a test
  (sentence in §5); in §5a it counts as "not tested".
- **Integrity at opening:** before any analysis, the SHA256 of each of the 34 held-out files is compared with the
  Hugging Face LFS value of the revision. A file that does not match is downloaded again once; if it still does not
  match, that person is excluded from every analysis and the exclusion is reported.
- An unreadable file: retried once, then the person is excluded (stage-1 rule).
- **Backward time steps (A1):** for each held-out person, the number of backward steps, the samples discarded by D2
  and the number of steps not of the late-packet form are reported.

## 5. Fixed conclusion sentences

`<S>` is "the estimator E2", "the non-learned estimator E3" or "the reference heart rate (REF)". `{n}` is the number
of persons in the test and `{n_c}` the number of evaluable cells. `{a}` is the pooled lag-1 autocorrelation of block scores of the stream (raw, `H_R.acf`); the sentence on the size of X2 follows every "H-K rejected" sentence, in every stream, in the body. Every sentence is followed by the scope sentence L2:

> All participants of this dataset were women except one, wore the devices for 2–6 days during self-chosen daytime
> routines in an urban setting, and removed them at night; the result may not carry over to other populations or
> wear patterns.

The words "holds", "held", "kept", "confirms", "replicates" and "generalises" are not used in any sentence of a
"not rejected" branch.

| Table | Branch | Sentence |
|---|---|---|
| H-K | rejected | On the second dataset, with <S>: {X̄} of {n_c} (person, state) cells of the {n} held-out persons exceeded 2 false alarms per monitored hour (seed average), more than the {E0} expected if the per-cell tolerance guarantee were true (person-cluster bootstrap lower bound > 0). The per-cell guarantee was violated on this dataset. At a lag-1 dependence of block scores like that seen on WildPPG (about 0.20), the simulated size of this test is about 0.10, not 0.05; the pooled lag-1 autocorrelation of block scores on this dataset was {a}. |
| H-K | not rejected; Y2 rejected | On the second dataset, with <S>: {X̄} of {n_c} evaluable cells of {n} persons exceeded 2 false alarms per monitored hour against {E0} expected (bootstrap lower bound ≤ 0), but the mean rate, {m} per monitored hour, exceeded its expectation of 0.857 under A(0) (Y2 quantile {q} > 0). The per-cell excess was not detected; the test has no power analysis, so this is not evidence that the per-cell guarantee is true. The mean rate was above its expectation. |
| H-K | not rejected; Y2 not rejected | On the second dataset, with <S>: {X̄} of {n_c} evaluable cells of {n} persons exceeded 2 false alarms per monitored hour, against {E0} expected (bootstrap lower bound ≤ 0); mean rate {m} per monitored hour (Y2 quantile {q} ≤ 0). No violation was detected; the test has no power analysis, so this is not evidence that the per-cell guarantee is true. |
| H-K1 | rejected | With <S>, the excess remains when lag-1 dependence is allowed. |
| H-K1 | not rejected | With <S>, the excess under K was not distinguishable from what short-range dependence between neighbouring blocks would give (n = {n}; no power analysis). |
| H-K1 | not tested | With <S>, H-K1 was not tested (fixed sequence); its statistic is description only (sum d = {s}). |
| H-K1 | not computable | With <S>, H-K1 could not be computed: no person had a test block of K with m = 1. |
| p_order | p < 0.05 | With <S>, block scores are not exchangeable in time order (serial dependence and/or drift over wear time); no variable was tested as its source on this dataset. |
| p_order | p ≥ 0.05 | With <S>, a dependence of the violation on the time order of the blocks was not detected (n = {n}; no power analysis). |
| p_order | not applied | (no sentence; H-K not rejected) |
| H-R | not rejected | With <S>, the long-run false-alarm rate under rolling calibration was not shown to exceed its expectation bound of 0.857/h (mean of persons {m}, 90 % CI {lo}–{hi}, n = {n} persons; no power analysis); this is not evidence that the bound is met. |
| H-R | rejected | With <S>, the long-run rate under rolling calibration exceeded its expectation bound: the 7 blocks of a window were not exchangeable. This does not by itself indicate drift; stationary short-range dependence between neighbouring blocks is enough to raise the exceedance probability above 1/7. |
| H-R | not computable | With <S>, the H-R test could not be computed: fewer than 2 persons had test blocks of R (n = {n}). |
| R vs R-thin | CI contains 0 | With <S>, the paired comparison does not separate short-range dependence from non-stationarity. |
| R vs R-thin | R − R-thin < 0 | With <S>, on the same test blocks the spread window gave at least as many false alarms, as an upward change over wear time would predict and short-range dependence alone would not. |
| R vs R-thin | R − R-thin > 0 | With <S>, on the same test blocks the spread window gave fewer false alarms, as short-range dependence would predict. |
| R vs R-thin | not computable | With <S>, the paired comparison could not be computed. |
| REF | H-K rejected | (added after REF's H-K sentence) This rejection cannot be attributed to estimation error alone. |
| REF | H-K not rejected while E2 or E3 is rejected | (added after REF's H-K sentence) On this dataset the rejection with <E2 and/or E3> is tied to the estimated heart rate and says nothing about the true heart rate. |
| any | < 20 evaluable cells | With <S>, only {n_c} (person, state) cells could be evaluated, fewer than the 20 required by this plan; its results are reported as description, without a test. |

### 5a. The single abstract sentence for this dataset, by the H-K branches of the three streams

The WildPPG result is the rejection of H-K with E2 (stage 1). The abstract says **"was also observed"** only when E2's
H-K is rejected on this dataset, and **must say "was not observed"** when E2's H-K is not rejected. If E2 is
description only (< 20 cells), the abstract says "could not be tested on the second dataset" and gives the row of the
other two streams in the body only. Exactly one sentence per row; no choice is left after the numbers are known.
`{n}` in the abstract sentence is the number of persons in E2's H-K test; if any person was excluded (§4), the body
states the number and the reason.

**Mandatory H-K1 clause (rows with E2 = rej).** In the four rows where E2's H-K is rejected, the abstract sentence is
followed by exactly one of these, by the branch of E2's H-K1, and the clause may not be left out:
- E2's H-K1 "not rejected": " With the learned estimator, the excess was not distinguishable from short-range dependence between neighbouring blocks."
- E2's H-K1 "not computable": " With the learned estimator, the test that allows for short-range dependence could not be computed."
- E2's H-K1 "rejected": nothing is added.

| E2 | E3 | REF | Abstract sentence for the second dataset |
|---|---|---|---|
| rej | rej | rej | "On a second dataset (Multi-site PPG, {n} held-out participants, daily urban wear), the violation of the per-wearer guarantee seen on WildPPG was also observed, with both estimators and with the ECG-derived heart rate." |
| rej | rej | not | "On a second dataset (…), the violation seen on WildPPG was also observed with both estimators, but not with the ECG-derived heart rate." |
| rej | not | rej | "On a second dataset (…), the violation seen on WildPPG was also observed with the learned estimator and with the ECG-derived heart rate, but not with the non-learned estimator." |
| rej | not | not | "On a second dataset (…), the violation seen on WildPPG was also observed with the learned estimator only." |
| not | rej | rej | "On a second dataset (…), the violation seen on WildPPG was not observed with the learned estimator; it was observed with the non-learned estimator and with the ECG-derived heart rate." |
| not | rej | not | "On a second dataset (…), the violation seen on WildPPG was not observed with the learned estimator or with the ECG-derived heart rate; it was observed with the non-learned estimator." |
| not | not | rej | "On a second dataset (…), the violation seen on WildPPG was not observed with either estimator; it was observed with the ECG-derived heart rate." |
| not | not | not | "On a second dataset (…), the violation seen on WildPPG was not observed, with either estimator or with the ECG-derived heart rate; the tests have no power analysis." |

In the body, each row is followed by the REF sentences of §5 and by the per-stream sentences. In every row: the paper
states that this replication was planned and run after the WildPPG results were known; the WildPPG conclusions stay
as they are; no row allows a statement that the guarantee is true, a causal statement (including about altitude or
about the estimator), a clinical claim, or an energy, power or battery claim. A stream that is description only is
written "—" in place of rej/not and the row with that stream read as "not" is used, with the words "could not be
tested with <S>" in place of "was not observed with <S>".

## 6. Pre-specified secondary analysis (description only): common windows

K and R are run again for E2 and E3 **only on the windows that REF also monitors** (a window counts as monitored for
E2 or E3 only if it is monitored by that stream and has a reference label), so that the three streams are compared on
the same windows. Reason: the set of windows monitored by REF differs from those of E2 and E3; on the development
participants the common part was 52–93 % of a stream's monitored windows or of REF's, depending on person and stream,
and the difference did not lean towards one motion state in a fixed direction. A comparison of the three streams is
therefore clean only on the common windows. Reported: cells above r, X̄, E0 and the H-K branch of each stream on common
windows, as description without a test.

## 7. Reporting

- **Side-by-side table:** WildPPG (stage 1 E2; stage 2 E2 INT8 and E3) next to Multi-site PPG (E2, E3, REF): branch of
  every table, X̄ / E0, rates per rule, H-R, and the lag-1 and lag-2 autocorrelation of block scores (pooled and per
  person, as `H_R.acf`); no column combines the two datasets.
- **Q-MAE (in the body, description only):** MAE of the HR track against the label (D5), per person and as the mean
  over persons, (a) all labelled windows and (b) labelled windows monitored by the stream; E2 averaged over seeds.
  Fixed sentence: "E2 was not trained on this dataset; on the three development participants its mean absolute error
  was 13.7–24.9 bpm." No test and no claim follows from Q-MAE.
- Sensitivity (+20/+30/+40), masking and contamination as in stage 1, on wear time (A3); the fractions of injected
  events that cross a segment end and that contain at least one unmonitored window are reported next to them.
- Description by day index (§3) and backward steps (§4).

## 8. Run plan

- **One command, once:** `make ds2`, which runs `05_experiments/ds2/run_ds2.py` on the 17
  held-out participants: SHA256 check (§4) → `prep.py` → E2 (seeds 0–4), E3, REF: clean, injected (+20/+30/+40, on
  wear time) and contamination streams → `h32.confirm` H-K, H-K1, p_order, H-R, FAR, sensitivity, masking, ACI
  bound, contamination, coverage (no covariates) → common-window analysis (§6) → Q-MAE → by-day description →
  backward-step report → an export file. `run_ds2.py` is written from `run_dev.py` and `run_dev_inject.py`, which were
  run on the development participants, and is committed before freezing; its development path reproduces their results.
  It refuses to start unless the plan's SHA256 equals that of the file in the tag, the lock was opened by a separate
  commit, and the SHA256 check of the 34 files has been performed (§4, §12).
- **A run that stops before completion** (technical failure): one technical rerun with the same code and data,
  completed arrays reused, cause logged (stage-1 rule). If it stops again, the replication is reported as "not
  completed" with its cause; any further attempt is a reported deviation with its own label. Results are not looked
  at before a run completes; no parameter is changed between attempts.
- Estimated time: on the development participants (46 h of wear), the clean run took 4 min and the injected run
  14 min (21:16–21:30); for about 250 h of held-out wear, about 1–3 h of CPU.

## 9. Timestamps and opening (order of evidence)

1. The author approves this plan.
2. A commit freezes this file; annotated tag `prereg-ds2-v1`.
3. OpenTimestamps on its SHA256; **the Bitcoin attestation is awaited**.
4. This file, `PREP_DECISIONS.md`, the `.ots` file and `DEVIATIONS.md` are pushed to the public repository.
5. **Only after both 3 and 4**, a separate commit sets `DS2_HELDOUT_OPEN = True` and restores the file modes. A table
   of three times (attestation, public commit, unlock commit) is reported; the unlock is later than the other two.
6. The single run (§8).

## 10. Public repository and licence

The data are CC BY-NC 4.0. The public repository contains **no raw data and no per-window arrays derived from
Multi-site PPG**; only code, this plan, the preparation decisions, and results aggregated per person and per cell.
Files proposed for the public repository (to be approved by the author before any push):
- at freezing: `05_experiments/ds2/prereg_ds2_v1.md`, its `.ots`, `05_experiments/ds2/PREP_DECISIONS.md`,
  `05_experiments/DEVIATIONS.md`;
- with the results: `05_experiments/ds2/{guard.py, prep.py, inject_wear.py, run_ds2.py, run_dev.py,
  run_dev_inject.py, test_ds2_lock.py, test_inject_wear.py, dev_split.json, DATASET_NOTES.md, READ_LOG.md}`, and
  `runs/<label>/{results.json, conclusions*.md, run.log, meta.json}` (per-person and per-cell aggregates);
- never: `02_data/` (raw files, caches, per-window arrays) or any file holding per-window values.

The dataset authors' code (GPL-3.0) was read only to take the 15-ms gap rule and the definition of `t0_ms`
(`PREP_DECISIONS.md` D3, D5); no line of it is copied into this repository.

## 11. Development results seen before freezing (P2, P12, P16; n = 3; not used to conclude)

Code `2230881` (clean) and `676d230` (injected). Results `runs/dev/dev_results.json`, `runs/dev_inject/`.

| | E2 | E3 | REF |
|---|---|---|---|
| evaluable K cells (of 9) | 8 | 7 | 8 |
| X̄ / E0 | 1.80 / 1.01 | 1.00 / 0.75 | 1.00 / 0.89 |
| X2 5 % quantile (reject) | 0.10 (yes) | −0.76 (no) | −0.85 (no) |
| H-K1 Σd / quantile | −11.0 / −15.9 (n 2) | 1.86 / −4.86 (n 2) | 2.71 / −0.43 (n 3) |
| p_order | 0.111 | 0.496 | 0.596 |
| H-R: R mean, t p | 0.956, 0.318 | 0.599, 0.748 | 0.885, 0.452 |
| MAE all / monitored (bpm), P2 · P12 · P16 | 13.8/13.7 · 13.7/12.4 · 24.9/24.4 | 16.2/16.8 · 18.6/16.8 · 31.8/33.4 | – |

Injected events on development (`runs/dev_inject/dev_inject_results.json`): 13.5 % of events cross a segment end; events with at least one unmonitored window: E2 91.5 %, E3 94.0 %, REF 92.5 % (WildPPG development: E2 93.6 %, E3 97.7 %). Sensitivity of K, all states, +20 / +30 / +40 bpm: E2 0.179 / 0.322 / 0.443; E3 0.235 / 0.374 / 0.428; REF 0.176 / 0.346 / 0.461. K test blocks exceeding their threshold by day index are in the same file, per person; they vary between days in both directions.

**Gate G-DS2 (amended before any run, `PREP_DECISIONS.md`; defects of its estimator in A2).** Binding (b):
estimated evaluable cells on the 17 held-out participants ≥ 20 for E2 and E3: E2 43.5, E3 38.1 → met (per-person
estimate 45.3 and 39.7). (a), reported only: P2 and P12 have 3 K-testable states in all three streams; P16 has
2 (E2), 1 (E3), 2 (REF).

## 12. Safeguards against running on held-out data by accident

- `test_ds2_lock.py` reads the first byte of each held-out file in child processes when the lock is closed (expecting
  PermissionError); once `DS2_HELDOUT_OPEN = True` the whole module is **skipped** (`pytest.skip` at module level), so
  running it after opening reads nothing.
- `test_inject_wear.py` uses synthetic data only.
- `run_dev.py` and `run_dev_inject.py` iterate over `guard.DEV` only; `run_ds2.py` is the only script that iterates over
  `guard.HELDOUT`, and it refuses to start unless the SHA256 check and a frozen-plan check pass.
- `pytest 04_code/tests` is never run directly; the Makefile deselects the two stage-1 tests that run the confirmatory
  runner (Incident I1).
