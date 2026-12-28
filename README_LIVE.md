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
| (none) | live HR from the built-in camera |
| `--measure 60` | also gives one final result from 60 seconds of unbroken face data, then stops updating the HR |
| `--camera 1` | uses another camera |
| `--log` | saves time, HR, confidence, quality and fps in `results/live/*.csv` (numbers only) |
| `--replay VIDEO` | sends a recorded video through the same live code, at normal speed |
| `--no-window` | with `--replay`: prints the readings and stops at the end |

## What to expect

1. The first 20 seconds only collect data. Then the first calculation starts.
2. Every reading uses the last 30 seconds. The program tries to update every 4 seconds and skips updates while a calculation is still running.
3. "Newest data in this reading" is the age of the newest picture used, so it includes the calculation time. At 20 seconds the HR is removed.
4. With `--measure 60`, "Calculating final result" appears after 60 seconds. The final result stays until you close the window.

On the laptop this was made on (i7-1185G7, no graphics card), one calculation took 5 to 10 seconds with a webcam-sized video, so a new HR came about every 12 seconds. The final result took 12 seconds. Other programs working in the background make this slower, and the HR can then disappear for a few seconds between readings.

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
| `STOPPED` | an error. The HR is removed. Close the window and start again |

A warning only changes the colour. The log always contains the model's own HR and confidence, with the warnings in a separate column.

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

It must end with `25/25 passed`. No camera is needed. The tests for the crops, the simulated pulses, the still pictures and opening a replay use `input_videos/Sarthak_normal.mp4`. These quick ones need no video:

```
.venv\Scripts\python.exe tests\test_live.py --only losing failing threads_stop warning movement measure
```
