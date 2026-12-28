# Recorded face video to heart rate

This adds the step after training: a video goes in, a heart rate (HR) in BPM comes out. It uses your trained TS-CAN folds. All files are new. Nothing in your folder is replaced, and the model, weights, training and evaluation code are not changed.

## Install

1. Extract this ZIP **inside** `rppg_tscan`, so that `scripts/predict_video.py` sits next to `scripts/train.py`.
2. Extract `tscan_checkpoints.zip` there too. You then have `checkpoints/tscan_fold0.pth` to `tscan_fold4.pth`, each with its `tscan_foldN_split.json`.
3. In the VS Code terminal, inside `rppg_tscan`:

```
pip install -r requirements_pipeline.txt
python -c "import cv2; print(cv2.__version__)"
python tests/test_inference.py
```

The second line must print `4.10.0`. If it prints 5.x, run `pip uninstall -y opencv-python opencv-python-headless` and then `pip install opencv-python==4.10.0.84` (not the headless version: it cannot open the live window). The last line must end with `12/12 passed`.

## Run

Put the video in `input_videos/`, then:

```
python scripts/predict_video.py input_videos/my_video.mp4
```

| Add this | What it does |
| --- | --- |
| `--fold 1` | uses one fold instead of the average of all five |
| `--oximeter 118` | shows the difference to your oximeter reading (it never changes the result) |

Results are saved in `results/predictions/my_video/`: `hr_over_time.csv`, `plot.png`, `summary.json`.

## Reading the result

| Output | Meaning |
| --- | --- |
| `Heart rate: 96 bpm` | at least half of the 12 s windows have a clear pulse |
| `... LOW CONFIDENCE` | a pulse is faintly visible, or the value is below 50 and may be breathing. For testing only |
| `Can't measure` | no usable signal. The reason is printed |

## What happens inside

**Preprocessing** (`src/rppg/inference/preprocess.py`), the same as for the training data:
1. Find the face in every frame, follow it, and smooth the box so the crop does not shake.
2. Cut out the face (1.5 x face size) and shrink it to 36x36 pixels.
3. Make the 6 input channels: 3 for motion (change to the next frame), 3 for appearance (the face itself).

**Model** (`src/rppg/inference/predictor.py`): every fold predicts how the pulse changes from frame to frame. The five predictions are averaged.

**Post-processing** (`src/rppg/inference/postprocess.py`):
1. Turn the changes back into a pulse wave and clean it (your `to_pulse()`, unchanged).
2. Look at overlapping 12 s windows, a new one every 2 s.
3. Remove most of the advantage that slow rhythms had. This is the fix for high HR read as 40-45.
4. Follow the HR through the windows without sudden jumps.
5. Check how clearly the pulse stands out, then report the HR or "Can't measure".

## Test results

Stored outputs of your trained models on real UBFC videos, in 12 s windows. "Within 6" is the share of windows within 6 bpm of the finger pulse. The settings were chosen on the TS-CAN validation outputs (22 subjects). The table is a check on your TS-CAN+ test outputs (42 subjects, 790 windows), because TS-CAN test outputs were not available here. The 22 validation subjects are among the 42, so this is not a fully independent test.

| Model output | Old method | New method |
| --- | --- | --- |
| as it is | 96% within 6 | 97% within 6 |
| with added noise | 82% | 93% |
| with an added slow rhythm (42 per minute) | 15% | 97% |
| same, only real HR above 100 | 0%, all read below 52 | 99%, none read below 52 |

The noise and the slow rhythm were added by the computer.

## Limits

- **Accuracy on your own videos is not known yet.** It needs videos with oximeter readings, including some at high HR.
- A steady movement at a pulse-like speed, such as rocking the head 80 times per minute, can give a wrong HR, even without a low-confidence note. Sit still.
- Very strong breathing or light changes can still win when the pulse is weak. In tests those results were below 50 bpm and marked LOW CONFIDENCE.
- Below about 22 fps you get a warning. High HR suffers most.
- Heart rate only. This is research software, not a medical device.

## Recording tips

30 fps, at least 30 seconds, phone or camera fixed (not hand-held), bright even light from the front, face still and not talking. Note the oximeter value during the recording.
