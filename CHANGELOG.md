# Changelog

## 2.4.0

Fixes from the first production run on uploaded characters.

**Faces keep their own width**
- `fit-guide --face` places the real face in the centre panel at official size and true proportions, so the engine starts from it. On six generated sheets the measured width was within 1% of the reference.
- `fit-check` measures face width by registering the generated face onto the reference (`face.width`), and fails from 6%. Eye and mouth distance ratios are no longer used: they move by 5% and more with image size alone.
- `face-fix` corrects a frontal close-up up to 16% too wide or thin, without a generation.
- YuNet (232 KB, MIT, bundled) replaces the Haar cascades as first choice: glasses, beards, children and turned heads are found, backs of heads are not. Haar stays as fallback.

**Bodies come from the reference**
- `fit-measure` reads the real outline from a body photo, a transparent cut-out or an older character sheet, and writes one single-figure crop per view.
- `fit-guide --body-ref` uses that outline, with the photos themselves (`--wear keep`) or as a line (`--wear change`).
- Five new presets: `teen_13_17`, `adult_tall`, `adult_muscular`, `adult_very_large`, `fantasy_dwarf`.
- `--garment` and `--prop` take lists. Jackets are widest at the sleeves and draw in at the hem; coats fall straight; skirts and capes flare.
- On 21:9 the spare width goes to the bodies first; close-ups stay near their official shape.
- Prompt text gives positions as shares of the image, never pixels.

**Checks and repairs**
- Floor shadow is no longer taken for cut shoes; shoes that are cut still fail.
- A sheet returned in the wrong shape, a crushed centre panel, a wrong head size and a tilted or turned frontal head are reported. `--diag` writes a comparison picture.
- `wall-fix` removes the tone lines on the wall between the bodies, without a mask. A sleeve or hand edge is never taken for one.
- `composite --keep-faces` holds every face bit-exact on edits that do not change it; without it a nudged face returns `WARN_REVIEW` with `faces_touched`.
- `left_behind` also lists old clothing the new take replaced outside a window.
- `pad-ref` prepares a reference for a 21:9 call with more than one image.
- Panel edges are found on sheets without their guide report even when hair makes a false edge.

**Plan gate and Studio data**
- `gate` accepts `model`, `resolution` and similar fields, names any field it refuses, and lets a second engine the user asked for overlap (`comparison_authorized`).
- `studio-data` reads the sheet size from the baseline, QC report or raw take, takes `--baseline-map`, and marks an estimate as such.

## 2.3.0
- `fit-guide`: the two left panels are always filled by the body, front and back, cut at the chin by the top edge and standing at the bottom edge. No smaller bodies, no heads in the body panels.
- Faces are never narrowed. A body that does not fit the official 16:9 panels gets a 21:9 sheet: body panels as wide as that body needs, close-ups at official size or larger.
- `5view`, `3view` and `5view-rear` keep all their panels for every body type, garment, prop and headpiece. Official 16:9 geometry is unchanged.
- `fit-check` measures every panel: chin crop, body filling its panel, true proportions, width of the faces, back of the head without a face, cut clothing, floor line, wall tone.
- `baseline` measures the real panel edges of each sheet and moves the colour probes onto the real cheeks and wall. `composite --baseline` and `layer-comp --baseline` use them, and stop when a sheet needs them.
- `gate`, the Studio page and `verify-video` support 21:9 sheets.
- `composite` lines up the edited bodies by the direction of the parent's own edges. It used to judge scale by the soles, which contact shadows threw off by up to 20 px on real edits. On 140 displaced copies of real sheets the shift left over is 0.3 px on average (was 16.8 px). A figure that already matches is not moved. `sole_drift_*_px` is read from the shoes and lower legs in the same way.
- Edit windows (`qc.rear.json`): `left_behind` lists old clothing still visible just outside a window, and the verdict becomes `WARN_REVIEW`. A wrong coordinate now says which range is valid.
- On unevenly lit faces the nose midline of the frontal close-up stays between the eyes.
- Official guide art is packaged in `csstudio/assets/`. `tests/test_fit.py` needs no photos.
- Replaces 2.2.0, which was never tagged; its `3view-wide` layout and `--mode`, `--pad`, `--size` options are gone.

## 2.1.0
- Dual-engine 2K and 4K pixel lock, layered RGBA editing, Studio page and verification video.
