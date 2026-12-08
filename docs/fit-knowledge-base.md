# Fit knowledge base (triathlon / TT)

This is the "coach brain" Perlustro scores your position against. The numbers
live in [`fit_rules/tri_tt_ranges.yaml`](../fit_rules/tri_tt_ranges.yaml) so they
can be changed without touching code.

## What gets scored

| Measurement | Target | OK range | How sure | Main fix |
|---|---|---|---|---|
| Knee angle, bottom of stroke | 140-148° | 137-150° | High | Saddle height |
| Knee angle, top of stroke | 65-75° | 62-80° | Low | Saddle height, crank length |
| Hip angle (shoulder-hip-bottom bracket) | 97-103° | 95-105° | Medium | Arm pad height, saddle fore/aft |
| Shoulder angle (hip-shoulder-elbow) | 85-95° | 80-100° | Medium | Reach to arm pads |
| Upper arm from vertical | 0-15° | -5 to 20° | Low | Arm pad fore/aft |

All angles are included angles (180° = straight) measured **while pedalling**.

Also reported, but not scored because there is no solid published range:
torso angle from horizontal, closed hip angle at top of stroke, and ankle angle.

## Why these numbers

- **Knee at the bottom.** A 2019 review of bike-fit research found dynamic knee
  flexion of about 33-43° at easy effort and 30-40° at hard effort, measured at
  the bottom of the stroke (about 137-150° included). Static measurements (a
  goniometer with the rider stopped) read roughly 5-8° more bent than dynamic,
  which is why Perlustro only uses dynamic numbers. Record at race effort.
- **Knee at the top.** Fitters commonly quote about 110° of knee *flexion* at
  the top from motion capture, which is about 70° as an included angle. Treat
  as a hint.
- **Hip angle.** Slowtwitch reports riders almost always self-select 95-105°,
  measured from the hip to the shoulder and hip to the bottom bracket; BikeFit
  aims for about 100°. This is the main aero-versus-power trade-off: open it by
  raising the front, close it by lowering the front.
- **Shoulder angle.** BikeFit aims for about 90°; the Empfield method uses
  about 80°. Around 90° lets the skeleton hold you up.
- **Upper arm.** 220 Triathlon suggests the upper arm sits between vertical and
  10-20° forward.

## Known limits

- One side-on camera only sees the side facing it. Knee tracking (knees
  wobbling in and out) needs a front view, planned for later.
- Pose models place joints at estimated centres, not the bony landmarks a
  fitter palpates, so expect a few degrees of difference. On cyclists the
  model tends to put the hip a little high and behind the true hip joint,
  which can read the hip angle a few degrees open. Fitted clothing and good
  light help most.
- Flexibility, injury history and race distance matter. These ranges are a
  starting point, not a prescription.

## Sources

- [Cycling Biomechanics Optimization: the (R)Evolution of Bicycle Fitting, Curr Sports Med Rep 2019](https://pubmed.ncbi.nlm.nih.gov/31834181/)
- [Holliday & Swart 2021, Anthropometrics, flexibility and training history as determinants for bicycle configuration](https://pmc.ncbi.nlm.nih.gov/articles/PMC9219349)
- [Slowtwitch: Retul or go(niometer) it alone?](https://slowtwitch.com/industry/retul-or-goniometer-it-alone/)
- [Slowtwitch forum: Retul knee angle](https://forum.slowtwitch.com/t/retul-knee-angle/720566)
- [Slowtwitch: Hip angle](https://www.slowtwitch.com/industry/hip-angle/)
- [BikeFit: How to fit a triathlon or TT bike, part 3](https://bikefit.com/blogs/bikefit-blog/how-to-fit-a-triathlon-or-tt-bike-part-3-upper-body-positioning)
- [220 Triathlon: What should be measured in a good triathlon bike fitting](https://www.220triathlon.com/gear/bike/what-should-be-measured-in-a-good-triathlon-bike-fitting/)
- [Roadman Cycling: Triathlon aero position guide](https://roadmancycling.com/blog/triathlon-aero-position-guide)
