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

This records 60 seconds without a pause, then calculates one final HR. To use the shift 5 method, or both methods on the same recording:

```
.venv\Scripts\python.exe scripts\live_webcam_shift5.py --measure 60
.venv\Scripts\python.exe scripts\live_webcam.py --measure 60 --compare
```

Without `--measure` the HR is live. Then press W to show or hide the pulse wave of every fold. Close with Q, Esc or the window's X.

| Option | What it does |
| --- | --- |
| (none) | live HR from the built-in camera |
| `--measure 60` | one continuous 60-second recording, then one final HR. No HR while recording. Needs all five checkpoints |
| `--compare` | with `--measure 60`: calculates the same recording normally and with shift 5, and shows both |
| `--seconds 20` | live HR only: uses the last 20 to 30 seconds. Less is faster but less certain. Not allowed with `--measure` |
| `--camera 1` | uses another camera |
| `--log` | saves time, HR, confidence, quality, fps and the values of every fold in `results/live/*.csv` (numbers only) |
| `--replay VIDEO` | sends a recorded video through the same live code, at normal speed |
| `--no-window` | with `--replay`: prints the readings and stops at the end |

## One 60-second measurement

1. **Look at the camera.** The 60 seconds start when your face is found.
2. **Recording.** You see your picture, the seconds left, a progress bar and the camera speed. No model runs. If your face is missing for a while, the clock keeps running and those seconds are lost.
3. **Processing.** The camera is switched off and `Processing TS-CAN models` appears. You can move.
4. **Result.** One final HR, or `Can't measure` with the reason. It stays until you close the window.

NORMAL and SHIFT 5 differ only in how the frames go into the five models. Shift 5 looks at them twice, the second time with its groups of 10 frames moved by 5, and takes about twice as long. It is not known whether that makes the HR more accurate. `--compare` does not choose a winner.

**Usable seconds** are the unbroken parts of at least 12 seconds with a visible face. Frames from before and after a gap are never joined. With less than 30 usable seconds the final HR is always amber with `LOW CONFIDENCE`. That also applies to every `--measure` shorter than 30.

### Which folds count

Each of the five folds gives one HR. The final HR is the median of the **largest group of folds that agree**: their HRs all lie within 6 bpm of each other. The group needs at least 3 folds. A fold is not left out for having few clear windows. If two groups have the same size, the one with the smaller spread is used, then the one with the higher average quality.

The screen shows, for example, `4 of 5 folds agree` and lists every fold as USED or NOT USED. Mean, median and standard deviation are those of the used folds.

There is no final HR (`Can't measure`) if:

- the largest group has only 1 or 2 folds: `the folds do not agree`, or
- the middle quality of the averaged wave of all five folds is below -3 dB: `no clear pulse`, even if the folds agree.

The final HR is amber with `LOW CONFIDENCE`, and the reason is shown, if fewer than half of the averaged wave's 12 s windows are clear, if there was a movement, edge, light or fps warning, if it is below 50 bpm, if less than 30 s was usable, or if it differs by more than 6 bpm from the HR of the averaged wave.

**Agreement alone does not prove a pulse.** All five models look at the same video, so they can agree on noise or on a head movement. In a simulation with only random noise, 3 of 5 folds agreed in 31 to 79% of recordings, mostly near 82 to 84 bpm. With the -3 dB check, 4 to 9% still gave an HR. **Check every amber result with an oximeter.**

The old HR (from the averaged wave) and its agreement are shown in small text, only for comparison.

If the camera stops or you close the window before the end, there is no final HR and the program says why.

## What to expect in live mode

1. The first 20 seconds only collect data. Then the first calculation starts.
2. Every reading uses the last 30 seconds. The program tries to update every 4 seconds and skips updates while a calculation is still running.
3. "Newest data in this reading" is the age of the newest picture used, so it includes the calculation time. At 20 seconds the HR is removed.
4. `live_webcam_shift5.py` without `--measure` shows the same live HR. After 60 unbroken seconds, "Calculating final result" appears, and then a final shift 5 result that stays until you close the window.

On the laptop this was made on (i7-1185G7, no graphics card), one calculation took 5 to 10 seconds with a webcam-sized video, so a new HR came about every 12 seconds. After a 60-second recording, the normal calculation took 11 seconds and shift 5 took 21 seconds. On battery with 19% left they took 40 and 81 seconds, so plug the laptop in. Other programs working in the background make this slower, and the HR can then disappear for a few seconds between readings.

## What the window tells you

| On the screen | Meaning |
| --- | --- |
| Green HR | at least half of the 12 s windows have a clear pulse, and there is no warning |
| Amber HR, `LOW CONFIDENCE` | the pulse is weak, or the HR is below 50 and may be breathing. Do not rely on it |
| Amber HR, `MOVEMENT, NOT RELIABLE` | you moved too much, now or in the seconds the HR was made from. Edge, light and fps warnings look the same |
| `--` and `Can't measure` | no usable pulse. The reason is shown. This is a correct result, not a fault |
| `Measuring, sit still` | collecting the first 20 seconds, or starting again after the face was lost or the camera paused |
| `The last reading is too old` | no new HR within 20 seconds. Wait for the next one, and close other programs |
| `No face: look at the camera` | after 1 second without a face, all data is cleared and measuring starts again |
| `Face too near the edge` | move to the middle or further back |
| `Too dark` / `Too bright` | change the light on your face |
| `Below 22 fps: add more light` | webcams slow down in dim light. High heart rates suffer most |
| `Camera 0 did not open` | close Teams, Zoom or the Camera app, then start again |
| `4 of 5 folds agree` | after a measurement: the final HR is the median of these folds. This alone does not prove a pulse |
| `the folds do not agree` | fewer than 3 folds give nearly the same HR. Measure again |
| `no clear pulse` | the averaged wave is too weak, even if the folds agree. More light, sit still, measure again |
| `differs from the combined-wave HR` | the folds that agree and the averaged wave give different HRs. Do not rely on it, check with an oximeter |
| `only 22 of 60 s were usable` | your face was missing or the camera paused during a measurement. Measure again |
| `STOPPED` or `NO FINAL HR` | an error, or a recording that ended too early. Close the window and start again |

A warning only changes the colour. The log always contains the model's own HR and confidence, with the warnings in a separate column.

## Each fold alone, in live mode

The panel at the bottom right has one row for each of the five models: Fold 1 to Fold 5 are rounds 0 to 4. A row shows that fold's own HR, its middle quality in dB (0 or more is clear) and its clear windows, for example `6/10`.

- **The large HR is still the result.** It comes from the average of the five pulse waves, not from the average of these five numbers, and the panel does not change it.
- Grey and `weak`: fewer than half of that fold's windows are clear.
- All grey with `for checking only`: the main result is "Can't measure", so do not use these numbers as a heart rate.
- `--`: there is no current reading. The rows appear and disappear together with the main HR.
- A fold's HR is the middle value of its clear windows, or of all its windows if it is weak. `predict_video.py` always uses all windows for "Each fold alone", so its numbers can differ a little.
- All five folds agreeing does not prove that the HR is right. They can all follow the same head movement.

W makes the camera picture smaller and shows the five waves below the combined one. Each wave is scaled to its own largest value, so you can compare their rhythm but not their strength. Time 0 is the newest moment in the reading.

With `--measure 60`, the folds are listed beside the final result and in the terminal. There the folds that agree make the final HR, see "Which folds count".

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
- A reading describes the last 30 seconds, not this moment.

## Test

```
.venv\Scripts\python.exe tests\test_live.py
```

It must end with `56/56 passed`. If `input_videos/Sarthak_normal.mp4` is missing, seven tests are skipped and it ends with `49/56 passed, 7 skipped`. No camera is needed. The tests for the crops, the simulated pulses, the still pictures and opening a replay use `input_videos/Sarthak_normal.mp4`. These quick ones need no video:

```
.venv\Scripts\python.exe tests\test_live.py --only folds losing failing threads_stop warning movement measure
```
