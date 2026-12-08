# Validation: how accurate are Perlustro's angles?

## Cross-check against hand-labelled cycling frames (2026-12-08)

**Data.** The public [vellamatthew/bike-fit](https://github.com/vellamatthew/bike-fit)
thesis repository contains 480 face-blurred frames from 20 home-trainer videos
posted for bike-fit advice, each with hand-labelled joints. The data is used
locally for testing only and is not copied into this repository.

**Method.** Ran Perlustro's pose model (MediaPipe Pose Landmarker Heavy) on
every frame and compared included joint angles with the labelled ones, on the
camera-facing side, skipping joints labelled as hidden. Scripts:
`tools/validate_run_mediapipe.py` then `tools/validate_compare_angles.py`.

| Angle | Frames | Bias (Perlustro − label) | Typical error (MAE) |
|---|---|---|---|
| Knee (hip-knee-ankle) | 475 | +6.7° (median +8.0°) | 10.2° |
| ↳ knee near bottom of stroke (label > 130°) | 66 | +4.1° (median +6.9°) | |
| Hip (shoulder-hip-knee) | 476 | +4.0° (median +2.6°) | 7.8° |
| Elbow | 477 | +1.1° | 8.1° |
| Shoulder (hip-shoulder-elbow) | 477 | +1.0° | 7.1° |

The knee reads more open than the labels in 19 of 20 videos. This matches
the thesis' own MediaPipe Heavy result (knee mean error +6.7°, ankle +17.7°)
and a study comparing MediaPipe with reflective markers on cyclists, which
found knee and hip errors of about 3-6° and poor ankle agreement
([Springer, Sport Sciences for Health](https://link.springer.com/article/10.1007/s11332-023-01075-7)).

**Change made.** `fit_rules/calibration.yaml` now subtracts 5° from knee
angles before scoring (a conservative value between the near-bottom mean and
median). Hip, elbow and shoulder are left uncorrected because their bias is
small and inconsistent between videos. The ankle stays unscored.

**Caveats.** The frames come from phone videos at many camera angles, and
labels are a person's estimate of joint centres, not markers on bony
landmarks. The best calibration is your own: measure your knee angle with a
goniometer at the bottom of the stroke and set
`offset = your measurement − Perlustro's reading`.

## Which pose model? (bias-corrected scatter, same 480 frames)

Bias is the average offset from the labels (correctable with calibration).
Scatter is the standard deviation left after removing that bias, which is
what calibration can't fix. Computed from the thesis' saved predictions with
`/tmp`-only scripts; numbers in degrees, included angles.

| Model | Knee bias / scatter | Hip bias / scatter | Elbow scatter | Speed (thesis GPU) |
|---|---|---|---|---|
| MediaPipe Heavy (default) | +6.7 / 13.1 | +4.0 / 15.9 | 18.3 | 76 ms/frame |
| ViTPose+ Base (COCO) | +9.6 / 3.6 | +6.5 / 3.8 | 4.9 | — |
| ViTPose+ Large (MPII) | +6.8 / 4.0 | +3.0 / 4.0 | 5.2 | 1.4 s/frame |
| HRNet-W32 384 | +9.4 / 3.9 | +7.0 / 4.5 | 6.6 | — |

MediaPipe's large scatter is mostly occasional bad frames; Perlustro smooths
over time and takes the median of many pedal strokes, which removes much of
it. ViTPose+ Base is available as the **High accuracy** option
(`requirements-accurate.txt`), with its own knee calibration of −7°.
