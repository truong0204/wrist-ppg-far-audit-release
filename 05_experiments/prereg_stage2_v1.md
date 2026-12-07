# H32 · Stage 2 analysis plan

Version 1, 8 December 2026. **Frozen** by the commit tagged `prereg-stage2-v1`. Nothing in this plan had been
computed on the 13 held-out participants when it was frozen.

## 1. State of knowledge (read first)

- **Stage 1 is known.** Every result of stage 1 is known to the author:
  - `05_experiments/confirm/runs/confirmatory/results.json` (SHA256 2460…cffb2) and `conclusions.md`;
  - the paper.

  Stage 1 was run once under prereg v2.2 (tag `prereg-v2.2`, freeze commit `2decaae`), at commit `d402033`; its
  results are recorded in commit `c0bde9c`. All stage-1 results are those of that single run; see Incident I1 below.
- **The held-out data are not new to the author.** The wrist PPG and accelerometer of the 13 held-out participants
  were opened for stage 1 by commit `d402033` and read by the stage-1 confirmatory run. Their stage-1 E2 outputs,
  rates, cells and covariates are known.
- **What this plan fixes.** It fixes the code and the analysis before the **new** streams (E3, E2 INT8) are computed
  on the held-out participants.
  - The word "blinded" is not used for stage 2.
  - Stage 2 is a robustness replication made after stage 1 was known, and the paper says so.
- **Why stage 2 was run.** The decision to run stage 2 was taken after stage 1 was known and after a first submission
  of the paper had been declined. The author's earlier rule, that no new numbers are computed from the 13 held-out
  participants, is lifted for stage 2 only, on the conditions of this plan.
- **Software lock during preparation.** While the plan was prepared, the stage-2 code was locked against the
  held-out data:
  - `05_experiments/stage2/guard.py`, `STAGE2_HELDOUT_OPEN = False`;
  - test output in `05_experiments/stage2/results/test_lock.out`.

  E3 and the INT8 pipeline were built and checked on PPG-DaLiA and on the three WildPPG development participants
  (e61, u7y, ngh) only. The reference HR labels of the held-out participants were not read by stage-2 code: the dev
  labels came from the stage-1 dev cache.
- **Incident I1 (7 December 2026).** During the preparation of stage 2, before the stage-2 plan was frozen, a stage-1 unit test that expects the confirmatory runner to refuse executed it instead, because the stage-1 lock had been open since commit d402033. The stage-1 float pipeline was thereby rerun for one held-out participant (an0): that participant's wrist PPG and accelerometer, the reference heart-rate array of all 16 participants, and the altitude and wrist-temperature arrays of all 16 participants were read. The output files were not opened, except that the first lines of the run log, which contain window counts and the names of the analysis steps but no results, were displayed once. The files are kept unreadable and their SHA256 values are recorded. No stage-2 stream (E3 or INT8) was computed on any held-out participant. All stage-1 results reported are those of the single confirmatory run made at commit d402033 (results recorded in commit c0bde9c).

  Since then:
  - every pytest call in the `Makefile` deselects the two stage-1 tests that assume a closed lock (`NOLOCKTESTS`);
  - `04_code/tests` is unchanged;
  - the same text is in `05_experiments/DEVIATIONS.md`.
- **Operating-system lock.** In addition to `guard.py`, `05_experiments/stage2/lock_os.py lock` sets mode 000 on:
  - the 13 held-out raw files;
  - the WildPPG file holding the reference HR labels, altitude and temperature of all 16 participants;
  - the stage-1 confirmatory cache (`02_data/derived/confirm_cache/confirmatory`).

  The previous modes are in `05_experiments/stage2/lock_state.json`. A child process that does not import `guard.py`
  is refused (`05_experiments/stage2/tests/test_os_lock.py`, 18 passed), including the exact command of Incident I1.
  The stage-1 attribution step reads the dev altitude and temperature from that locked file. Therefore **the full
  pipeline was not rerun on development data after the operating-system lock was set**: the development results of
  §10 were computed before it.
- **Development results seen before freezing.** On the 3 development participants (9 cells, description only; §10):
  - under E3, the branches of H-K, H-K1 and H-R were "rejected";
  - under E2 float and E2 INT8 they were "not rejected" (H-K1 not tested).

  The expectation for the held-out run was therefore formed after these results were known.
- **E1.** The repository holds an earlier non-learned estimator, E1 (`04_code/h32/e1.py`, prereg v1). E1 has never
  been run on WildPPG:
  - its only callers are `05_experiments/pilot/run_pilot.py` (PPG-DaLiA S10–S12),
    `05_experiments/s1b/C_dev.py` (PPG-DaLiA S10–S12), and a unit test on synthetic data;
  - no cache or result of E1 on any WildPPG participant exists.

  E3 was chosen instead of E1 during the preparation of stage 2, before any held-out result of either existed.
  E3 uses E2's spectra and the stage-1 HMM, so that only the estimation mechanism changes. **E1 is not run on the
  held-out participants in stage 2.**

## 2. Questions, streams and hypotheses

| Question | Stream (input to the unchanged stage-1 analysis) | Type |
|---|---|---|
| Q-E3 | E3: non-learned spectral estimator with ACC-based motion removal (§2a) and its own gate θ3 | confirmatory replication |
| Q-INT8 | E2 seeds 0–4 in INT8, PC build of the microcontroller pipeline (§2b) with E2's gate θ | confirmatory replication |
| Q-MAE | E2 float, E2 INT8, E3 | description only |

For each stream separately, the stage-1 sequence and decision rules are applied unchanged (prereg v2.2 §4.1–§4.3):
H-K (X2), then H-K1 only if H-K is rejected, then the attribution controls (p_order, dAlt), then H-R, with R vs
R-thin as description. The analysis code is `h32.confirm.analyse`, used by import. The following are unchanged and
cannot be set from stage 2:
- blocks, debounce, refractory and motion states;
- rules K, K m=1, R, R-thin, R-sel and ACI, with L, r, n′, w;
- the statistics X1, X2, Y2, H-K1, p_order and the dAlt regression, with their bootstrap draws and random seeds;
- the injected events and the masking simulation.

The stage-2 code replaces only the per-window estimator that `h32.confirm.infer` calls. Running it with the stage-1
E2 float stream on the development participants reproduces the stage-1 development dry run
(`confirm/runs/dryrun_dev_r8_1/results.json`) exactly; the SHA256 values are equal
(`05_experiments/stage2/tests/test_regression_e2float.py`).

**Not a new test.** Stage 2 is a replication for robustness. Its tests are not combined with stage 1 into a new test,
and no correction for multiple comparisons is applied. Every branch of every stream is reported, whatever it is.

**Known limit carried over from stage 1.** At the lag-1 dependence of block scores observed in stage 1, the
simulated size of X2 is about 0.10, not 0.05 (prereg v2.2 §4.1b). This applies to every stream of stage 2.

**What a seed means.**
- E2 INT8: seed k is the INT8 model of E2 seed k. "Seed average" means the same as in stage 1.
- E3 is deterministic. Its clean stream is identical under every seed key k = 0–4, so every quantity of the clean
  stream (rates, cells above r, X1 per seed, d_i, p_order, H-R) is the value of that one stream.
- Stage 1 ties the injection schedules (rng seed 1000 k + Δ + 7) and the calibration-contamination events to the
  seed key. For E3, the "seed average" of sensitivity, delay and masking is therefore an average over five injection
  schedules.
- The person-cluster bootstraps keep their stage-1 seeds.

### 2a. E3 (`05_experiments/stage2/e3.py`)

E3 uses the same 8-s windows with a 2-s stride and the same spectra as E2 (`h32.features.spectra`: the PPG spectrum
normalised by its own maximum, ACC x/y/z normalised jointly, 256 bins on 0.5–4 Hz). No parameter is fitted by
gradient optimisation.

| Step | Definition |
|---|---|
| Motion spectrum | M(f) = maximum over the three ACC axes of the normalised ACC spectrum |
| Motion removal | P′(f) = max(P(f) − λ·M(f), 0) in windows of motion state light or vigorous (stage-1 state rule); P′ = P at rest, where the jointly normalised ACC spectrum is noise scaled to 1 |
| Emission | q(f) = P′(f)^β / Σ P′^β on E2's HR grid (40–200 bpm); uniform if P′ = 0 on the whole grid |
| Tracking | the stage-1 causal HMM forward filter, reused by import with the same σ = 3 bpm |
| Quality | SQI3 = max_f q(f); a window is monitored iff SQI3 ≥ θ3 |

| Constant | Value | How it was chosen |
|---|---|---|
| λ | 0.5 | grid λ ∈ {0, 0.5, 1, 2} × β ∈ {1, 2, 4} on PPG-DaLiA, all 15 subjects. The criterion, fixed before running: MAE of the HMM track over all windows, mean of subjects. 12 trials, all reported in `05_experiments/stage2/results/e3_dalia_grid.json` |
| β | 1 | the same grid |
| θ3 | 0.01801 | the rule used for E2's θ: the smallest quantile q ∈ {0.10, …, 0.50} of the dev SQI3 that passes the gated injection test (median recovered ≥ Δ/2 for Δ = 20, 30, 40). Chosen q = 0.15 (`results/e3_theta3.json`) |

Statements about E3 that need a source:
- [citation needed: motion-artefact removal with accelerometer spectra in wrist-PPG heart-rate estimation];
- [citation needed: spectral-peak prominence as a signal-quality index].

E3 is described in its own terms and is not presented as an implementation of any published method.

### 2b. E2 INT8 (`05_experiments/stage2/streams.py`, `e2int8`; `05_experiments/stage2/int8/`)

**Models.** Seeds 1–4 were quantised to full INT8 with the script and settings used for seed 0
(`05_experiments/t6_mcu/quantize.py`):
- the same 500 PPG-DaLiA calibration windows;
- TensorFlow 2.21.0;
- the seed-0 model is unchanged.

**Pipeline.** The firmware C core (`06_firmware/h32_e2/main/h32_core.c`, unchanged) is compiled for the PC, once per
seed. Only the four INT8 quantisation constants of the model differ between the builds. Per window:
1. C spectra;
2. C input quantisation;
3. the INT8 network with the TFLite reference kernels;
4. C dequantisation, softmax, SQI and HMM.

Motion states come from the stage-1 state rule. With seed 0 on the development participants, this pipeline equals
the earlier PC emulation of the microcontroller window by window (`results/int8_seed0_vs_t6.json`).

## 3. Q-INT8: outcomes besides the tests

Computed by `05_experiments/stage2/compare_int8.py` (description only):
1. **Block decisions of K and of R that differ** between E2 float (the stage-1 confirmatory arrays) and E2 INT8,
   matched by (person, state, block index j). Two numbers, per seed and as the mean over seeds, each with the number
   of blocks compared:
   - (a) on every matched test block;
   - (b) only on matched test blocks made of the same set of windows in both streams.

   **These block-level numbers are description.** The main Q-INT8 results are at cell and test level: cells above r
   (item 3) and the H-K branch of the INT8 stream. On the development participants, a few different monitored flags
   shift the block clock, so almost no matched block keeps its window set: (b) had 1.8 blocks per seed on average,
   against 147.2 for (a) (`results/dev_q_int8.json`).
2. **Cells in which K's threshold differs** between float and INT8, per seed.
3. **Cells above r** under float and under INT8 (X per seed and seed average), next to E0.
4. **Board measurement** (secondary, §8): ESP32-S3, seed 0, the clean stream of the 13 held-out participants.
   - It counts the test blocks of K and of R whose board decision differs from the PC emulation.
   - On the development participants, the board's INT8 input differed from the PC build by one quantisation step in
     16.1 % of windows.
   - If the board measurement does not complete (lost connection, replay error), it is rerun once as a technical
     rerun; if it still does not complete, it is reported as "not completed". This does not affect Q-INT8.
   - **The Q-INT8 results are those of the PC emulation; the board enters only through this measurement.** No current,
     energy or battery quantity is measured or claimed.

## 4. Fixed conclusion sentences (every branch, every stream)

The branch of each table is decided by the stage-1 code (`h32.confirm.conclusions`), unchanged. The stage-2 runner
writes the stage-1 sentences (`conclusions.md`) and, next to them, the sentences below (`conclusions_stage2.md`,
`05_experiments/stage2/conclusions_s2.py`), keyed by (table, branch). Every sentence is followed by the stage-1 scope
sentence L1:

> All participants of this dataset followed the same one-day route with an altitude change of about 3,000 m, so the
> persons are not independent in the direction of any change over the day, and the result may not carry over to
> free-living wear without such a change.

`<S>` is "the non-learned estimator E3" for Q-E3, and "the INT8 version of E2 (PC emulation of the microcontroller
pipeline)" for Q-INT8. Numbers in braces are filled by code.

| Table | Branch | Sentence |
|---|---|---|
| H-K | rejected | Stage 2, with <S> in place of the float E2: {X̄} of {n_c} (person, state) cells of the {n} held-out persons exceeded 2 false alarms per monitored hour (seed average), more than the {E0} expected if the per-cell tolerance guarantee held (person-cluster bootstrap lower bound > 0). The failure of the guarantee seen in stage 1 was reproduced with this estimator. |
| H-K | not rejected; Y2 rejected | Stage 2, with <S> in place of the float E2: {X̄} of {n_c} cells exceeded 2 false alarms per monitored hour against {E0} expected (bootstrap lower bound ≤ 0), but the mean rate, {m} per monitored hour, exceeded its expectation of 0.857 under A(0) (Y2: bootstrap 5 % quantile {q} > 0). The failure of the tolerance statement seen in stage 1 was not reproduced with this estimator; the mean rate was above its expectation. |
| H-K | not rejected; Y2 not rejected | Stage 2, with <S> in place of the float E2: {X̄} of {n_c} cells exceeded 2 false alarms per monitored hour, consistent with the {E0} expected (bootstrap lower bound ≤ 0); mean rate {m} per monitored hour (Y2 quantile {q} ≤ 0). The failure of the guarantee seen in stage 1 was not reproduced with this estimator. This does not show that the guarantee holds. |
| H-K1 | rejected | With <S>, the excess remains when lag-1 dependence is allowed. |
| H-K1 | not rejected | With <S>, the excess under K is compatible with short-range dependence between neighbouring blocks; with thinned calibration the expectation level was not refuted at n = {n}. |
| H-K1 | not tested (fixed sequence) | With <S>, H-K1 was not tested (fixed sequence); its statistic is description only (sum d = {s}). |
| H-K1 | not computable (n = 0) | With <S>, H-K1 could not be computed: no person had a test block of K with m = 1. |
| attribution | row 1 | With <S>, the data do not show that the time order of the blocks is the source of the violation. |
| attribution | row 2 | With <S>, block scores are not exchangeable in time order (serial dependence and/or drift); exceedances were not associated with altitude change. |
| attribution | row 3 | With <S>, block scores are not exchangeable in time order, and exceedances were associated with altitude change since calibration (non-stationarity over the day); physiological and behavioural components were not separated. [If the dAlt CI with dTime contains 0, add:] Altitude change and time elapsed since calibration could not be separated. |
| attribution | not applied | (no sentence; H-K not rejected) |
| H-R | not rejected | With <S>, rolling calibration kept the long-run rate consistent with its expectation bound of 0.857/h (mean of persons {m}, 90 % CI {lo}–{hi}): not refuted at n = {n}, which is not the same as "the bound holds". Rolling calibration gives only an expectation bound, not the per-cell tolerance guarantee. |
| H-R | rejected | With <S>, rolling calibration did not keep its expectation bound: the 7 blocks of a window were not exchangeable. This does not by itself indicate drift; stationary short-range dependence between neighbouring blocks is enough to raise the exceedance probability above 1/7. |
| H-R | not computable | With <S>, the H-R test could not be computed: fewer than 2 persons had test blocks of R (n = {n}). |
| R vs R-thin | CI contains 0 / R − R-thin > 0 / R − R-thin < 0 / not computable | The stage-1 sentence of the branch, preceded by "With <S>, ". |
| any | fewer than 20 evaluable cells (§6) | With <S>, only {n_c} (person, state) cells could be evaluated, fewer than the 20 required by the stage-2 plan; the results of this stream are reported as description, without a test. |

The H-K1 sentence under "rejected" adds no claim beyond its stage-1 meaning. Every sentence is reported with its
branch and reason, as in stage 1.

## 5. Title and Significance sentence of the paper, by outcome (2 × 2)

| | INT8: H-K rejected | INT8: H-K not rejected |
|---|---|---|
| **E3: H-K rejected** | Title keeps "did not hold". Significance: the failure of the per-wearer guarantee was reproduced with a non-learned estimator and with the INT8 pipeline of the microcontroller, so it is not specific to the float learned estimator. | Title keeps "did not hold". Significance: the failure was reproduced with a non-learned estimator; with the INT8 pipeline the tolerance statement was not refuted, so quantisation changed the outcome of the test, and a deployed INT8 version needs its own audit. |
| **E3: H-K not rejected** | Title keeps "did not hold" for the float estimator, and the abstract states that the failure was not reproduced with a non-learned estimator. Significance: the failure seen in stage 1 was not reproduced with a non-learned estimator; it was reproduced with the INT8 pipeline. No stronger interpretation (not "the failure is caused by the learned estimator"). | Title keeps "did not hold" for the float estimator, and the abstract states that the failure was reproduced with neither the non-learned estimator nor the INT8 pipeline. Significance: the stage-1 failure was not reproduced with a non-learned estimator or with the INT8 pipeline; the stage-1 result is specific to the float estimator in this dataset, and no stronger interpretation is made. |

In all four cells:
- the paper states that stage 2 was planned and run after stage 1 was known;
- the stage-1 conclusions and their sentences stay as they are;
- no cell allows "the guarantee holds", a causal statement about altitude, a clinical claim, or an energy, power or
  battery claim.

## 6. Missing data and cells

The rules of prereg v2.2 §4.0 (rev 8) apply unchanged, as implemented in `h32.confirm`:
- sum-type and rate-type quantities are handled as in stage 1;
- a person is excluded from a test only if they have no test block of that rule in all five seed keys;
- an unreadable raw file is retried once, then the person is excluded.

New rule for stage 2: if a stream has **fewer than 20 evaluable (person, state) cells for K**, that stream is reported
as description only, without a test. Its sentence is the last row of §4. Evaluable cells are those with at least one
test block of K in at least one seed key; this is `n_cells` of `h32.confirm.h_k`, as in stage 1, where it was 39.

## 7. Q-MAE (description only)

- **Reference:** the authors' cleaned HR of WildPPG (`data_bpm_values`, one value per 8-s window, 0 = removed and
  treated as missing). It is expanded to the 2-s grid exactly as in stage 1 (`np.repeat(hr_ref, 4)`).
- **Windows:**
  - (a) all windows with a valid reference;
  - (b) monitored windows of the stream with a valid reference (E2 and E2 INT8: SQI ≥ θ; E3: SQI3 ≥ θ3).
- **Statistic:** mean absolute error of the HR track (after the HMM) per person, then the mean over the 13 persons.
  For E2 float and E2 INT8 the person value is first averaged over seeds 0–4. The range over persons is reported too.
- No test and no claim follows from Q-MAE.
- E3 on PPG-DaLiA: MAE 12.65 bpm, mean of 15 subjects (largest 33.79). E3's constants λ and β were chosen on these
  same 15 subjects, so this is not an out-of-sample figure.
- The reference labels of the held-out participants are read for this only after the plan is frozen and the lock is
  opened (§9).

## 8. Run plan

- **Main run.** One command, `make stage2`, run once after the lock is opened:
  - `run_stage2.py --stream e3 --ids <13> --label stage2_e3`;
  - `run_stage2.py --stream e2int8 --ids <13> --label stage2_e2int8`;
  - `compare_int8.py` (§3, items 1–3);
  - `mae.py` (§7);
  - `make_export.py`, which formats every number listed in this plan into one file.
- **Outputs.** `05_experiments/stage2/runs/stage2_<stream>/` holds `results.json`, `conclusions.md`,
  `conclusions_stage2.md`, `run.log` and `meta.json`. Also `runs/q_int8.json` and `runs/q_mae.json`. Stream arrays go to
  `02_data/derived/stage2_cache/` (not version-controlled).
- **Technical reruns** follow the stage-1 rule: same hashes, completed arrays reused, cause logged.
- **Board measurement** (§3, item 4), a separate command, `make stage2_board`:
  - it needs the ESP32-S3 on USB and replays the clean stream of the 13 persons, seed 0, at 25.4 windows/s (as
    measured on development data);
  - the 13 recordings hold about 317,700 windows of 2 s, estimated from the label lengths recorded in stage 1
    (79,423 eight-second labels × 4), so the replay takes **about 3.5 h**;
  - a replay that does not complete is rerun once (technical rerun); if it still fails, the measurement is reported
    as "not completed" and Q-INT8 is unaffected;
  - only decisions are compared; no current is measured.
- **Development data after the lock.** The full pipeline was not rerun on development data after the operating-system
  lock was set (§1). `compare_int8.py`, `mae.py`, `make_export.py` and `board_compare.py` were tested on the existing
  development run folders, which do not need the locked file.

## 9. Timestamps and opening

1. The author approves this plan. Gate G-E3 is fixed with thresholds (a) and (b) of §10 and was met at round 0.
2. A commit freezes this file. Annotated tag `prereg-stage2-v1`.
3. OpenTimestamps on the SHA256 of this file (`05_experiments/timestamps/`). **The Bitcoin attestation is awaited**
   (`ots upgrade` gives a block) before opening.
4. This file, its `.ots` file and `05_experiments/DEVIATIONS.md` are pushed to the public repository
   `truong0204/wrist-ppg-far-audit-release` before opening, so that a third party records their existence.
5. A separate commit sets `STAGE2_HELDOUT_OPEN = True`, and `05_experiments/stage2/lock_os.py unlock` restores the file
   modes recorded in `lock_state.json`. The time of that commit is later than both the attestation and the public
   commit. Then `make stage2`, once.

## 10. Development results and gate G-E3

Development participants e61, u7y, ngh; exploratory; computed before the operating-system lock
(`05_experiments/stage2/results/dev_summary.json`; runs in `05_experiments/stage2/runs/dev_*`). The MAE here uses
the definition of §7, so it differs slightly from earlier development MAE, which used the 8-s label grid.

| Quantity (dev: e61, u7y, ngh) | E2 float | E2 INT8 | E3 |
|---|---|---|---|
| Monitored fraction, e61 | 0.950 | 0.950 | 0.935 |
| Monitored fraction, u7y | 0.747 | 0.748 | 0.735 |
| Monitored fraction, ngh | 0.859 | 0.860 | 0.882 |
| Complete blocks rest / light / vigorous, e61 (seed mean) | 26.0 / 27.0 / 16.0 | 26.0 / 27.0 / 16.0 | 24.0 / 28.0 / 16.0 |
| Complete blocks rest / light / vigorous, u7y (seed mean) | 17.0 / 31.4 / 9.8 | 17.0 / 31.2 / 9.8 | 11.0 / 34.0 / 12.0 |
| Complete blocks rest / light / vigorous, ngh (seed mean) | 20.0 / 38.4 / 15.8 | 20.0 / 38.4 / 16.0 | 18.0 / 41.0 / 17.0 |
| Cells with K testable (≥ 7 blocks), of 9 (seed mean) | 9.0 | 9.0 | 9.0 |
| Cells with K m=1 testable (≥ 14 blocks), of 9 (seed mean) | 8.0 | 8.0 | 7.0 |
| K test blocks, all cells (seed mean) | 147.4 | 147.4 | 147.0 |
| States with K testable per person, min over seeds (e61 / u7y / ngh) | 3 / 3 / 3 | 3 / 3 / 3 | 3 / 3 / 3 |
| MAE all windows / monitored, e61 (bpm) | 5.42 / 4.90 | 5.42 / 4.91 | 7.70 / 7.23 |
| MAE all windows / monitored, u7y (bpm) | 11.17 / 10.14 | 11.19 / 10.16 | 14.54 / 13.42 |
| MAE all windows / monitored, ngh (bpm) | 9.57 / 8.79 | 9.57 / 8.80 | 12.21 / 11.46 |
| Sensitivity +20 bpm: K / R / B0 (n events) | 0.401 / 0.295 / 0.100 (431) | 0.388 / 0.286 / 0.098 (430) | 0.460 / 0.322 / 0.085 (426) |
| Sensitivity +30 bpm: K / R / B0 (n events) | 0.547 / 0.446 / 0.224 (428) | 0.543 / 0.436 / 0.224 (429) | 0.596 / 0.461 / 0.197 (421) |
| Sensitivity +40 bpm: K / R / B0 (n events) | 0.554 / 0.499 / 0.308 (439) | 0.573 / 0.509 / 0.307 (440) | 0.574 / 0.491 / 0.285 (432) |
| Branch H-K (description only) | not rejected; Y2 not rejected | not rejected; Y2 not rejected | rejected |
| Branch H-K1 (description only) | not tested (fixed sequence) | not tested (fixed sequence) | rejected |
| Branch attribution (description only) | not applied | not applied | row 1 |
| Branch H-R (description only) | not rejected | not rejected | rejected |
| Branch R vs R-thin (description only) | CI contains 0 | CI contains 0 | CI contains 0 |

Q-INT8 on the development participants, block decisions that differ between float and INT8 (all matched blocks; seed
0, 1, 2, 3, 4):
- K: 7/149, 3/147, 4/144, 2/149, 9/147;
- R: 8/140, 6/138, 7/135, 1/140, 4/138.

**Gate G-E3 (fixed).** E3 enters stage 2 only if, on the development participants:
- (a) the number of K test blocks under E3 is ≥ 50 % of that under E2 float (seed mean); and
- (b) every development participant has at least 2 states with enough blocks for K (≥ 7 complete blocks).

E3 could be adjusted at most twice if the gate was not met; each round would be recorded here.

| Round | Change to E3 | Gate (a) | Gate (b) |
|---|---|---|---|
| 0 | E3 as specified in §2a (λ = 0.5, β = 1, θ3 = 0.01801) | 147.0 / 147.4 = 1.00 ≥ 0.50: met | every development participant: 3 states testable in every seed key: met |

The gate was met at round 0, and E3 was not adjusted.
