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

## Road mode (hands on the hoods)

Numbers live in [`fit_rules/road_ranges.yaml`](../fit_rules/road_ranges.yaml).

| Measurement | Target | OK range | How sure | Main fix |
|---|---|---|---|---|
| Knee angle, bottom of stroke | 140-148° | 137-150° | High | Saddle height |
| Knee angle, top of stroke | 65-75° | 62-80° | Low | Saddle height, crank length |
| Hip angle at top of stroke (shoulder-hip-knee) | 55-65° | 50-70° | Low | Bar height, stem |
| Torso angle from horizontal | 35-50° | 30-55° | Medium | Bar height, stem |
| Shoulder angle (hip-shoulder-elbow) | 85-95° | 80-100° | Medium | Stem length |
| Elbow angle (shoulder-elbow-wrist) | 150-165° | 145-172° | Medium | Stem length, relax |

- **Knee** ranges are the same research as triathlon mode.
- **Hip at the top:** 55-65° on a road bike (Burt 2014, summarised by Holliday & Swart 2021).
- **Torso:** 30-45° racing, 40-50° fitness, 50-60° casual with hands on the hoods (Pruitt & Matheny), so 35-50° covers sporty-to-fitness riding.
- **Shoulder:** BikeFit uses about 90° for road as well as triathlon.
- **Elbow:** 20-30° of bend on the hoods (Burt) to a "soft bend of about 10°" (Cyclingnews).

## Front view

Numbers live in [`fit_rules/front_ranges.yaml`](../fit_rules/front_ranges.yaml).
Published normal ranges for front-view cycling video are scarce, so these are
fitter rules of thumb (low confidence) and most values are shown for
information. Left-right differences usually tell you more than absolute
values. Distances are a percentage of hip width, so camera distance doesn't
matter.

| Measurement | Target | OK range | How sure | Main fix |
|---|---|---|---|---|
| Hip rocking (tilt of the hip line per stroke) | 0-4° | 0-7° | Low | Saddle height, leg length |
| Left-right knee tracking difference | 0-30% | 0-50% | Low | Cleats, foot support |

Also shown: each knee's side-to-side travel, knee inside or outside the ankle,
shoulder rocking, and elbow width compared with hip width. For arm pads,
Fitwerx suggests upper arms that shield, but are not wider than, your thighs
and hips. A sample motion-capture fit report shows knee side-to-side travel of
about 15-35 mm per stroke, with left and right differing.

## Recording check

Every analysis is checked for: rider found in every frame, joints clearly
visible, whole rider in frame, lighting, sharpness, camera square to the bike
(side-on or head-on, matching the chosen view), and at least 5 pedal strokes.
If the camera view looks wrong, the app holds back its advice.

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
- [Cyclingnews: Bike fit, a comprehensive guide](https://www.cyclingnews.com/features/bike-fit-guide/)
- [Fitwerx: Aerobar arm pad width](https://fitwerx.com/aerobar-arm-pad-width/)
- [Bike Fit Studio: sample Retul fit report](https://bikefitstudio.ie/wp-content/uploads/2014/05/sample-fit-report.pdf)
- [Roadman Cycling: Triathlon aero position guide](https://roadmancycling.com/blog/triathlon-aero-position-guide)
