# Changelog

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
