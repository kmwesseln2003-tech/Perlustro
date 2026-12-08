# Perlustro

Bike fitting from video, using joint analysis, with a focus on the triathlon
and time-trial position. A road mode (hands on the hoods) is also included.

## What it does today

Give it a side-view video of you pedalling on a trainer. It tracks your
joints with Google's MediaPipe pose model, finds the bottom bracket from the
path of your foot, splits the video into pedal strokes, and measures:

- knee angle at the bottom and top of the stroke
- hip angle (shoulder, hip, bottom bracket)
- shoulder angle and upper-arm tilt
- torso, closed-hip and ankle angles (for information)

A **front view** mode checks knee tracking, hip and shoulder rocking, and
elbow width. Every video gets a **recording check** (camera angle, framing,
light, sharpness), and the **History** tab compares any two analyses
before and after a change.

Each is scored against the ranges in
[`fit_rules/tri_tt_ranges.yaml`](fit_rules/tri_tt_ranges.yaml), explained in
[`docs/fit-knowledge-base.md`](docs/fit-knowledge-base.md).

## Recording tips

- Phone on a tripod at hip height, exactly side-on, whole bike in frame.
- Good, even light; fitted clothing.
- Ride at race effort in the aero position for at least 20 seconds.

## Running it on your Mac

Double-click **Start Perlustro.command** in Finder. The first time, it sets
itself up (a few minutes); after that it opens Perlustro in your browser.
Pick a video from the sidebar, choose the steady part, and press
**Analyse my fit**. Results are saved in `output/` and listed under
History so you can compare before and after a change.

If macOS says the file can't be opened, right-click it and choose Open.

## Command line

```
python3 -m perlustro path/to/video.mov --start 5 --duration 15 [--mode road] [--view front]
```

The pose model downloads once to `~/.perlustro/models`.
