"""Face video or webcam -> heart rate, with five TS-CAN folds and shift 5.

    preprocess.py   face, 36x36 crops, model input          (both programs)
    frame_modes.py  shift 5: two passes per fold             (both programs)
    postprocess.py  12 s windows of one wave, with quality   (both programs)
    final_hr.py     the final HR rule                        (both programs)
    predictor.py    joins the parts above                    (both programs)
    video.py        output of scripts/predict_video_shift5.py
    live.py         camera, face tracking and 60 s measurement of scripts/live_webcam_shift5.py
    window.py       its window and terminal text
    records.py      CSV rows and the oximeter question      (both programs)
"""
from .final_hr import FinalHR, FoldReading, final_hr
from .postprocess import WindowHR, window_hrs
from .predictor import HeartRatePredictor, Result
from .preprocess import FaceVideo, VideoError, preprocess_video
