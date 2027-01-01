# Live heart rate from the webcam

Shows your face, the predicted pulse wave and the heart rate (HR) in bpm. It uses the same preprocessing, the same five trained TS-CAN folds and the same post-processing as `scripts/predict_video.py`.

**Research software, not a medical device. How accurate it is live is not yet known.** No picture or video is ever saved.

## Install

In the VS Code terminal, inside `rppg_tscan`:

```
.venv\Scripts\python.exe -m pip uninstall -y opencv-python opencv-python-headless
.venv\Scripts\python.exe -m pip install --ignore-installed --no-deps opencv-python==4.10.0.84
.venv\Scripts\python.exe -c "import cv2; print(cv2.__version__, cv2.__file__)"
```

The last line must print `4.10.0` and a path inside `.venv`. This `.venv` can also see the Python packages installed for the whole computer. Without `--ignore-installed`, pip may find OpenCV there and install nothing in `.venv`.

Two OpenCV versions do not work: `opencv-python-headless` cannot open a window, and OpenCV 5 has no face detector. If an error message from `preprocess.py` tells you to install the headless version, use the commands above instead.

## Run

```
.venv\Scripts\python.exe scripts\live_webcam.py --measure 60
```

Close it with Q, Esc or the window's X.

| Option | What it does |
| --- | --- |
| (none) | rolling live HR from the built-in camera |
| `--measure 60` | one continuous 60-second capture and one final HR result |
| `--camera 1` | uses another camera |
| `--detector-mode OFF` | always uses the original face detector |
| `--detector-mode ON` | always applies Gamma + CLAHE to a temporary detector image |
| `--detector-mode AUTO` | uses original-face brightness and hysteresis (default for webcam) |
| `--gamma 0.8` | applies the configured gamma in normal mode; default is `0.8` |
| `--low-light-enter 65 --low-light-exit 75` | configures automatic detector-only low-light switching thresholds (original face-ROI RGB mean) |
| `--low-light-gamma 0.8` | gamma used only on the temporary low-light detector image |
| `--low-light-clahe-clip 2 --low-light-clahe-tiles 8 8` | CLAHE parameters for the temporary detector image |
| `--measure 60 --compare-gamma` | compares gamma 1.0 and 0.8 using one continuous 60-second capture |
| `--log` | saves HR, quality, fold and capture diagnostics in `results/live/*.csv` (no images or video) |
| `--replay VIDEO` | sends a recorded video through the same live code, at normal speed |
| `--no-window` | with `--replay`: prints the readings and stops at the end |

`--measure` accepts durations from 30 to 300 seconds in 30-second multiples. Each command makes one
continuous measurement of the requested duration. For a single 60-second measurement, use `--measure 60`.
Gamma values below 1 brighten the face pixels supplied to TS-CAN; use `--gamma 1.0` to disable the
correction and retain the original pixel values. Other useful experimental values are `0.9`, `0.7`, and
`0.6`. The correction is applied after face cropping and frame-rate matching, before RGB differencing and
normalization. The preview and low-light warning remain based on the original camera image/crops. Gamma
below 1 can also amplify sensor noise and small dark-pixel fluctuations, so a brighter ROI alone is not
evidence of a better pulse or HR result. `--compare-gamma` is fixed to gamma 1.0 versus 0.8 and uses the
same face crop list for both runs; `--gamma` continues to control normal mode and does not change those
two comparison settings.

By default, automatic low-light enhancement is used for webcam capture; `--replay` defaults to OFF. It measures the
mean RGB value of the original 36x36 face ROI and averages five valid face samples before switching:
the default enters enhancement at or below 65 and exits at or above 75 (0-255). These are configurable
starting values, not calibrated camera-independent cutoffs. If no face ROI is available, the mode is held
at its last state (NORMAL LIGHT before the first face). Enhancement applies gamma 0.8 and CLAHE
(clipLimit 2.0, tileGridSize 8x8) to a separate grayscale image used only by the face detector. The
original RGB frame remains the source for tracking, cropping, and existing TS-CAN preprocessing; this
feature does not apply automatic gamma or CLAHE to model input. The existing `--gamma` model-input option
continues to work as before and is independent of this mode. The preview and brightness diagnostics use
original pixels. The preview displays the mode and current valid original face-ROI mean; readings and CSV
logs also record whether enhancement was applied and its parameters when active.

Select the webcam detector mode with `--detector-mode OFF`, `ON`, or `AUTO`. AUTO is the camera default.
For backward compatibility, replay remains unenhanced by default; pass a mode explicitly to override it.
The existing `--gamma` controls model-input gamma separately and is not changed by detector mode.

### Compare detector enhancement on a recorded video

Run both detector modes on exactly the same decoded frames and timestamps, using independent face trackers:

```
.venv\Scripts\python.exe scripts\compare_detector.py --recording input_videos\subject1\vid.avi
```

The default output directory is `results\detector_comparison\` and contains `comparison.json` and
`comparison.csv`. Change the directory with `--out-dir`; configure detector Gamma/CLAHE with `--gamma`,
`--clahe-clip`, and `--clahe-tiles WIDTH HEIGHT`. The command requires all five trained checkpoints.
It reports each mode’s own usable-frame result and a second paired result restricted to timestamps usable
by both trackers. The shared-timestamp result is the fair HR comparison when face tracking differs.

Both results use the same predictor, model weights, frame-rate handling, TS-CAN preprocessing and existing
fold/quality validation. The comparison fixes model-input gamma at 1.0, so no Gamma or CLAHE is applied to
model pixels. Predicted and validated HR are separate fields; validated-HR difference is omitted unless
both modes pass the existing validation.

## What to expect

With `--measure 60`, the program captures one continuous 60-second face recording. During capture it
shows the elapsed time, remaining time, progress bar, camera FPS, face box, and current status. After
capture, normal mode sends the complete recording to the existing predictor once, using all five TS-CAN folds;
`--compare-gamma` sends the same raw crops through that predictor once for each gamma setting.
The existing preprocessing, temporal segmentation, 10-frame temporal groups, 180-frame model chunks,
overlapping 12-second signal-analysis windows, post-processing, and quality checks are unchanged.
Internal signal-analysis windows are not separate measurement results.

For each fold, the predictor retains its individual HR and the per-fold median used by its existing fold-
agreement diagnostic. A fold is included only if that diagnostic median is within the existing ±6 BPM
agreement tolerance of the shared agreement center. This is an agreement-based criterion, not an
individual-fold signal-quality score; the existing overall signal-quality checks are applied separately.
The **Predicted HR** and fold mean, median and standard deviation use only included folds. The existing
overall post-processing requires a strict majority to agree, so fixed mode requires at least 3 of 5 reliable
folds before reporting a final HR. The panel and CSV retain all five fold HRs and show which were included
or excluded and why.

**Validated HR** is shown only when those unchanged signal-quality and recording-condition checks pass;
otherwise it is marked not validated and the reason remains visible. Quality is reported separately as
**Reliable** or **Low Confidence / Not Validated**. If a fold is missing or returns a non-finite or
non-positive value, the five-fold output is marked incomplete and no final HR is produced.
The program does not average separate 20- or 30-second HR predictions.

### Live gamma A/B comparison

Run `.venv\Scripts\python.exe scripts\live_webcam.py --measure 60 --compare-gamma` to capture once and
then run the same five-fold predictor twice on the same unmodified raw face crops and original timestamps:
gamma OFF (1.0), followed by gamma ON (0.8). Both runs use the existing preprocessing, fold aggregation,
signal-quality checks, and validation logic. The UI and terminal show predicted HR separately from
validated HR, signal quality, clear windows, reliable folds, fold agreement, mean raw ROI brightness,
each fold's INCLUDED/EXCLUDED status, and Gamma ON minus Gamma OFF differences.
With `--log`, the two numeric result rows are labeled `Gamma OFF (1.0)` and `Gamma ON (0.8)`.

An unvalidated prediction remains visible as **LOW CONFIDENCE / NOT VALIDATED**. If neither run passes
validation, the comparison is explicitly **INCONCLUSIVE**. Gamma 0.8 is not considered better merely
because its ROI is brighter. This mode requires exactly `--measure 60`; it does not alter normal rolling
mode or the existing `--gamma` option.

The live default gamma is `0.8`. Gamma is applied uniformly to all RGB channels with a cached OpenCV
lookup table; face detection, ROI coordinates, timestamps, model dimensions, five-fold inference, and
quality checks are unchanged. The offline `HeartRatePredictor.predict()` path continues to use the
original gamma-1.0 preprocessing unless a comparison explicitly transforms its face crops.

## Compare gamma settings

Compare gamma 1.0 (original) with gamma 0.8 on one recording. Face detection and ROI extraction run once;
both experiments reuse the same raw crops and timestamps, the same five folds, and the live measurement's
existing validation logic. The command writes a terminal report plus JSON and CSV details:

```
.venv\Scripts\python.exe scripts\compare_gamma.py --recording input_videos\subject1\vid.avi --ground-truth input_videos\subject1\ground_truth.txt
```

`--ground-truth` is optional and expects synchronized UBFC `ground_truth.txt`. Without it, HR accuracy
cannot be established. With it, MAE, RMSE, bias, within-5-BPM rate, and validated-measurement coverage are
reported separately for each setting. Predicted HR and `Validated HR` are distinct; error metrics use
validated HR, and missing validated results count against coverage. The JSON default is
`results\gamma_comparison.json`; CSV is written alongside it, or set `--csv-out` to choose another path.
The internal-window denominator is taken from the existing post-processing output, not forced to 24.
Brightness and temporal RGB variation are descriptive only; the latter cannot isolate sensor noise from
pulse or movement. The conclusion uses reference error when available, otherwise validation and signal
quality, and never treats a brighter ROI alone as better performance.

A face loss long enough to reset tracking restarts the entire 60-second capture; data from before and
after an interruption is never silently joined into one measurement. A timestamp gap or incomplete
capture is rejected rather than used as a complete measurement.
Short face-detection misses continue to use the existing face-tracking interpolation and warnings.
Processing runs on the HR worker while camera capture and display continue. It never saves webcam images
or video.

For a completed fixed measurement, the console and optional CSV log include one final result, each fold
HR, its inclusion status and exclusion reason, the reliable-fold count, predicted and (when validated)
validated HR, reliable-fold mean, median and standard deviation, the existing fold-agreement center,
signal quality, and any rejection reason. Capture diagnostics include camera FPS, detector success on tested
frames, detector coverage, mean crop luminance and its frame-to-frame variation, crop-edge percentage,
maximum tracked-face movement, and the number of valid internal signal segments. These values help
investigate signal quality; they do not alter model inputs, quality thresholds, or predictor aggregation.

## Compare window durations

This is a separate offline evaluation utility; it does not split or change the live `--measure` capture.
With videos and synchronized UBFC-style `ground_truth.txt` pulse/timestamp files, compare 20-, 30-, and
60-second intervals from the same 60 seconds of each recording:

```
.venv\Scripts\python.exe scripts\compare_window_durations.py --recording input_videos\subject1\vid.avi input_videos\subject1\ground_truth.txt
```

Repeat `--recording VIDEO GROUND_TRUTH` for additional recordings. The script requires all five trained
folds and writes `results\window_duration_comparison.json`. It reports MAE, RMSE, Pearson correlation
(when enough non-constant pairs exist), percentage within 5 BPM, coverage, accepted-only metrics,
within-window prediction variability, and inference time. The three durations share the same synchronized
60-second capture and existing preprocessing, models, and post-processing. Missing estimates count as
misses for the overall within-5 percentage. A single 60-second segment cannot produce a meaningful Pearson
correlation; use multiple recordings. No empirical comparison is claimed until synchronized recordings are
provided.

Without `--measure`, the original rolling live mode remains available: it uses the last 30 seconds and
attempts updates every 2–4 seconds, skipping a new calculation while one is still running.

## What the window tells you

| On the screen | Meaning |
| --- | --- |
| Fixed measurement: `Predicted HR` | median of the reliable fold predictions; shown even when overall quality checks fail |
| Fixed measurement: `Reliable folds: 3/5` | only folds within the existing ±6 BPM agreement tolerance are included |
| Fixed measurement: `Validated HR` | median of the reliable fold predictions, shown only when the existing quality checks pass |
| `Reliable` | existing signal and recording-condition checks passed |
| `Low Confidence / Not Validated` | one or more existing quality checks failed; the predicted value is not validated |
| Amber HR, `LOW CONFIDENCE` | in rolling mode, the pulse is weak, or the HR is below 50 and may be breathing. Do not rely on it |
| Amber HR, `MOVEMENT, NOT RELIABLE` | you moved too much, now or in the seconds the HR was made from. Edge, light and fps warnings look the same |
| `--` and `Can't measure` | no usable pulse, incomplete fold output, or fewer than 3 reliable folds. The reason is shown. This is a correct result, not a fault |
| `Capturing continuous 60-second measurement` | collecting the one fixed measurement; the progress bar shows elapsed time |
| `Processing TS-CAN models` | capture is complete; the five folds are processing the full recording |
| `The last reading is too old` | no new HR within 20 seconds. Wait for the next one, and close other programs |
| `No face: look at the camera` | after 1 second without a face, the current data is cleared and measuring restarts; fixed mode starts a new full capture |
| `Incomplete fold predictions` | a fold is missing or returned an invalid HR; no final HR is reported |
| `Face too near the edge` | move to the middle or further back |
| `Too dark` / `Too bright` | change the light on your face |
| `Below 22 fps: add more light` | webcams slow down in dim light. High heart rates suffer most |
| `Camera 0 did not open` | close Teams, Zoom or the Camera app, then start again |
| `STOPPED` | an error. The HR is removed. Close the window and start again |

In rolling mode a warning changes the colour. In fixed mode warnings also remain part of the existing
validation checks. The final fixed-measurement output distinguishes the five-fold **Predicted HR** from
**Validated HR**. The CSV records `predicted_hr_bpm`, `validated_hr_bpm`,
`quality_status`, `prediction_status`, reliable-fold count, included-fold names and excluded-fold reasons,
with all fold values, confidence, quality metrics and rejection reasons.

## Recording tips

- Bright, even light from the front. No window behind you.
- Face in the middle, with space on all sides. Laptop on a table, not on your lap.
- Sit still and do not talk, for at least 60 seconds.
- Plug the laptop in, close other programs, and make sure it does not go to sleep.
- Write down an oximeter value during the measurement, so you can compare.

## Known limits

- **Live accuracy is not known.** It needs many comparisons with an oximeter, also at high HR.
- **Rhythmic head movement can give a wrong HR**, even in green. Nodding or rocking at 80 per minute can look like 80 bpm. The movement warning only sees large movements.
- The limits for the movement, edge and light warnings come from an older script. They have not been checked against real mistakes.
- If the computer is too slow, face detection is skipped on some frames and the face box is filled in between. Every frame is still used.
- In rolling mode, a reading describes the last 30 seconds, not this moment.

## Test

```
.venv\Scripts\python.exe tests\test_live.py
```

No camera is needed. Tests that require `input_videos/Sarthak_normal.mp4` are skipped if that recording is absent. These quick ones need no video:

```
.venv\Scripts\python.exe tests\test_live.py --only losing failing threads_stop warning movement measure
```
