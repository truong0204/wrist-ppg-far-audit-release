# Data preparation decisions for the second dataset (Multi-site PPG), fixed before the first development run

Dataset: `snowballlab/Multisite-PPG`, Hugging Face revision `126068a2b550a935d3503d15169f79c3dd02c368`; device: Watch.
Development participants: P2, P12, P16 (`dev_split.json`). Every constant of the stage-1 method and of stage 2 is
used unchanged (L = 300, r = 2 per monitored hour, n′, w, motion-state edges 0.02 and 0.10 g, debounce, E2's θ and
five seeds, E3's λ = 0.5, β = 1, θ3 = 0.01801, HMM σ = 3, every statistic and number of draws). The decisions below
concern only how this dataset is turned into the input that the stage-1 code expects. They are implemented in
`05_experiments/ds2/prep.py`; the stage-1 package (`04_code/h32`) is imported, not modified.

The checks quoted below were made on the development participants only, before this file was committed.

## D1 · Accelerometer unit

The three accelerometer axes are divided by 9.80665 (standard gravity) before the stage-1 motion-state rule
(`h32.method.states`); its edges 0.02 and 0.10 (g) are unchanged. No per-person normalisation (for example by the
median norm) is applied. The unit is **not stated** in the paper, the dataset card or the authors' code; it is
inferred from the development data, where the median norm of (x, y, z) is 9.62 (P2), 9.85 (P12) and 10.03 (P16),
consistent with m/s².

## D2 · Monotonic time

Before segmentation, a sample is kept only if its timestamp is larger than every timestamp kept before it; the other
samples are discarded. Reason: if a backward step only ended a segment, the next segment could overlap the previous
one in time and the same interval would be counted twice.

Check on the development participants (before applying D2):
- backward steps: 23 (P2), 47 (P12), 6 (P16); samples discarded by D2: 368 (0.003 %), 784 (0.018 %), 96 (0.005 %);
- none of the discarded samples has the timestamp of an earlier sample, and none repeats the values of an earlier run
  of samples: they are **not re-sent duplicates**;
- each backward step is followed by a block of 16 samples at 10-ms spacing that falls into a hole of the earlier
  stream (median hole 170 ms, i.e. 16 samples plus one interval), after which the stream continues 10 ms after the
  last sample before the step: the blocks are **late-arriving packets**; the clock of the stream is not shifted.
- In the authors' code, the CSV readers sort samples by timestamp (`src/prepare_windowed_dataset/reader.py`, lines
  23 and 74, `order = np.argsort(ppg_t_ms)`), but the windowing script reads the raw npz through `load_merged_npz`
  (`run_windowing_aligned.py`, line 117), which does not sort, and its continuity check flags only intervals larger
  than 15 ms (`windowing.py`, lines 113–114), so a backward step does not end one of their windows. Whether their
  released windows contain such samples was not checked. Under D2 the late samples are discarded and the hole they
  would fill ends a segment (D3).

## D3 · Segments, concatenation and wear time (option a)

After D2:
1. The stream is cut wherever the interval between consecutive PPG samples exceeds 15 ms, the authors' rule
   (`src/prepare_windowed_dataset/config.py`, line 71: `PPG_WINDOW_GAP_THRESHOLD_MS = 15.0`; applied in
   `windowing.py`, lines 110–118, "no gap > gap_threshold_ms within window").
2. Segments shorter than 8 s (fewer than 800 samples) are dropped.
3. Each segment is resampled on its own, PPG green to 64 Hz and acceleration (after D1) to 32 Hz, with the stage-1
   function `h32.features.to_dalia_rates`.
4. Windows of 8 s with a 2-s step are formed inside each segment only (window i of a segment covers
   [2i, 2i + 8) s of that segment; number of windows as in `h32.features.spectra`); no window spans two segments.
5. The windows of all segments are concatenated in time order into one window index. Window index time
   (2 s per window) is the **wear time**: the block clock, the injection schedule of the sensitivity analysis, the
   detection of events and p_order are computed on it, as on the window index of a WildPPG recording.
6. Kept for each window, for description only: calendar time (the timestamp of its first sample), day index (rank of
   the calendar date of its first sample, from `datetime_str`, among the person's dates) and segment index.
- Injected events of the sensitivity and contamination analyses are placed on wear time; an event that crosses the
  end of a segment continues at the start of the next segment's signal (the time warp is applied per segment, so no
  signal is interpolated across a gap). This is implemented as a ds2 wrapper of the stage-1 injection formula.

## D4 · The HMM restarts at every segment

The HMM of E2 and of E3 (`h32.e2cnn.hmm_track_grid`, σ = 3) is run separately on each segment, starting from the same
initial belief as at the start of a stage-1 recording (uniform over the grid); no constant is added. Reason:
concatenating two segments separated by a night and running the HMM through would assume a continuous heart rate
where no data exist. The stage-1 code allows this without modification: the tracker is a function of one probability
array, so it is called once per segment and the outputs are concatenated. The window quality statistic (E2: maximum
class probability; E3: SQI3) does not depend on the HMM.

## D5 · Reference label of a window

The label of a window starting at calendar time t is the `hr_gt` row whose `t0_ms` is closest to t with
|t0_ms − t| ≤ 0.5 s; if two rows are equally close, the earlier one; if none, the label is missing.
- `t0_ms` is the start of the 8-s window: `windowing.py`, line 121, `t0 = float(ppg_t_ms[start])`, the timestamp of
  the first PPG sample of the window (`t1` is that of the last sample, line 122).
- `t0_ms` is on the same time axis as the raw `timestamp`: on the development participants every `t0_ms` equals a raw
  timestamp exactly (100 % of 66,640, 37,493 and 18,520 rows). The alignment of the watch clock with the Polar strap is
  the dataset authors' (paper § 3.4, phone-clock mapping); it is taken as given and is a limitation.
- **REF stream:** HR = this label, without HMM; a window is monitored when it has a label. Its motion state is that of
  the window (D1).

## D6 · PPG channel

Green. The only reason given: stage 1 used the wrist green channel of WildPPG (`h32.io_wildppg.load_wrist`,
`wrist.ppg_g`).

## Gate amendment (G-DS2)

Condition (a) of the feasibility gate ("each development participant has at least 2 K-testable states in all three
streams") was written before the recording lengths were known; P16 has 5.5 h of usable wear. Amended before any run,
on recording length alone:
- **Binding:** (b) the estimated number of evaluable (person, state) cells on the 17 held-out participants is **≥ 20
  for both E2 and E3**.
- (a) is computed and reported per participant but does not decide.
- **Estimator of (b), fixed:** cells per usable wear hour, pooled over the three development participants
  (Σ evaluable K cells / Σ usable wear hours after D3; evaluable = `n_cells` of `h32.confirm.h_k`: at least one test
  block of K in at least one seed key), multiplied by the held-out hours taken from the paper: the windowed watch
  total of the 20 participants (290.23 h, p. 5) minus the share of the three development participants, computed with
  the paper's own window count: 290.23 h × (1 − W_dev / 904,541), where W_dev is the number of rows of the three
  development windowed files (66,640 + 37,493 + 18,520 = 122,653). The estimate without P2 is reported as a
  sensitivity check. Held-out file sizes are not used.

## Amendments

Added on 9 December 2026, after the development run (`runs/dev/`, code `2230881`) and before the plan is frozen. The
text above, committed in `cdeb64a`, is unchanged.

### A1 · D2: the rule is kept, its reason is corrected

- The reason given in D2 ("the next segment could overlap the previous one in time") does not describe the
  development data. All 76 backward steps of P2, P12 and P16 have one form: a block of 16 samples at 10-ms spacing that
  arrives late and falls into a hole of the earlier stream, overlapping no earlier sample.
- The rule is kept because it is safe whatever causes a backward step, including causes that may occur in the 17
  held-out participants, whose data have not been read (for example a clock adjustment, where sorting by timestamp would
  interleave two different streams).
- Cost on the development participants: 368, 784 and 96 samples discarded (0.003–0.018 %), and 76 additional segment
  cuts at most (each late block leaves its hole unfilled).
- **Late-packet form, fixed now.** A backward step at sample s (timestamp of s + 1 smaller than that of s) has the
  late-packet form if, with B the maximal run of samples after s whose timestamps are not larger than the largest
  timestamp before s + 1: (i) every interval between consecutive samples of B is larger than 0 and at most 15 ms; and
  (ii) no sample before s + 1 has a timestamp in [first(B), last(B)].
- **Reported for each held-out participant:** number of backward steps, number of samples discarded by D2, and number
  of backward steps **not** of the late-packet form.

### A2 · The estimator of gate condition (b) has two defects

- It is not bounded by 3 cells per person (the three motion states): the estimate without P2 (E2 73.0, E3 58.4)
  exceeds the maximum possible 51 (17 × 3).
- It mixes two definitions of hours: the rate is per usable wear hour (all watch wear after D3), the held-out hours
  are the paper's windowed hours (only where the chest strap overlapped and the ECG passed its checks; P2: 29.0 h of
  wear, 18.5 h of windowed rows). The estimate is therefore conservative.
- A per-person estimate (development cells per person × 17) gives E2 45.3 and E3 39.7. The gate verdict (met) is
  unchanged; the gate is not recomputed in any other way.

### A3 · Injected events on wear time (D3), as implemented (`inject_wear.py`)

- The stage-1 schedules are drawn on the concatenated window index (wear time), unchanged (`h32.inject.schedule`,
  3 events per hour, ≥ 600 s apart, 240 s, start 120 s, rng seed 1000 k + Δ + 7), and so are the contamination events.
- Each segment overlapped by an event is changed with the stage-1 formula (`h32.inject.inject`, unmodified, its body
  reused) at the local onset (onset − 2 i0 of the segment): the rate offset D(t) is evaluated at the window's true
  position in the event, also when the event crosses a segment end; the time warp starts at the later of the event onset
  and the segment start; the 2-s cross-fade is applied only where the event ends inside the segment; NaN labels are
  replaced by the median of the person's labels (the stage-1 rule). Events are applied one after another with the
  reference updated, as in stage 1. The HMM still restarts at every segment (D4).
- Tests on synthetic data (`test_inject_wear.py`): for a single segment the result equals `h32.inject.inject` bit for
  bit; number of events, length and amplitude follow the schedule; an event crossing a segment end changes both
  segments according to position.

### A4 · Description by day index

For each stream, the number of K test blocks and the fraction that exceed their threshold are reported by day index
(the day of a block is the calendar date of its first window). This is description only, without a test, and does
not replace the dAlt analysis of WildPPG.
