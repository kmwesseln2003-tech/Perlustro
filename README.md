# Perlustro

Bike fitting from video, using joint analysis, with a focus on the triathlon
and time-trial position.

## What it does today

Give it a side-view video of you pedalling on a trainer. It tracks your
joints with Google's MediaPipe pose model, finds the bottom bracket from the
path of your foot, splits the video into pedal strokes, and measures:

- knee angle at the bottom and top of the stroke
- hip angle (shoulder, hip, bottom bracket)
- shoulder angle and upper-arm tilt
- torso, closed-hip and ankle angles (for information)

Each is scored against the ranges in
[`fit_rules/tri_tt_ranges.yaml`](fit_rules/tri_tt_ranges.yaml), explained in
[`docs/fit-knowledge-base.md`](docs/fit-knowledge-base.md).

## Recording tips

- Phone on a tripod at hip height, exactly side-on, whole bike in frame.
- Good, even light; fitted clothing.
- Ride at race effort in the aero position for at least 20 seconds.

## Running it (command line, for now)

```
python3 -m pip install -r requirements.txt
python3 -m perlustro path/to/video.mov --start 5 --duration 15
```

It prints the scorecard and saves `output/report.json` plus
`bottom_of_stroke.jpg` and `top_of_stroke.jpg` with the skeleton drawn on.
The pose model downloads once to `~/.perlustro/models`.

A browser app with a double-click launcher for Mac is the next step.
