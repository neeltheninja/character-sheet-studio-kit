# character-sheet-studio-kit (`csstudio` v2.3)

Dual-engine (**Nano Banana 3 + Seedream 5.5**) and dual-resolution (**native `2K` & `4K`**) toolkit for **Single-Generation Studio Character Sheets**, 16:9 and 21:9 (`5view`, `3view`, and `5view-rear`).

## Capabilities

1. **Both `2K` & `4K` Native Resolution Support (`csstudio/layouts.py`, `composite.py`, `baseline.py`)**
   - Dynamically scales locked `5view` (`f8-neck-v1`), `3view` (`f3-neck-v1`), and `5view-rear` (`f8-neck-rear-v1`) geometry, probe boxes, and morphological radii to **any 16:9 native `2K` or `4K` size** (`2828×1590`, `2752×1536`, `3840×2160`, `4096×2304`, `5504×3072`).
   - Preserves native `4K` anchor resolution end-to-end, including **Cross-Resolution Compositing** (`2K` fast edits composited onto a `4K` master with Chromatic Retinex micro-texture & local 4K film-grain restoration).
   - **32-bit Floating-Point CIE Lab + Shadow-Toe Protection:** Eliminates 8-bit Lab color quantization and dark-shadow crush permanently.

2. **Full Nano Banana 3 (`nano-banana-3`) & Seedream 5.5 (`seedream-5-5`) Workflow Support**
   - **Seedream 5.5 (`2K` or `4K`):** Fastest, lowest-cost clean-RGB whole-sheet anchors and wardrobe/hair/accessory delta edits.
   - **Nano Banana 3 (`2K` or `4K`, up to 14 refs):** Supports whole-sheet 2K/4K generation/editing PLUS:
     - **Transparent RGBA Layered Editing (`csstudio layer-comp`):** Non-destructive full-resolution layer stack compositing (Layer 0 anchor + N aligned NB3 transparent RGBA accessory/wardrobe/prop layers with fringe scrubbing, SIFT auto-registration, optional contact shadows, and `0Δ` outside proof).
     - **Level-2 Sketch Annotation Guides (`csstudio sketch`):** Draws colored dashed circles, boxes, and directional arrows onto a disposable `@Image2` copy (leaving `@Image1` 100% clean).
     - **Level-3 Binary Edit Masks (`csstudio mask-prep` + `composite --edit-mask`):** Hard spatial lock for complex boundaries.
     - **SIFT-Registered RGBA Occluder Shields (`composite --occluder-matte`):** Locks wispy hair, lace, or beard crossing swapped high-contrast garments (`occluder_solid_max_diff == 0`).
     - **Curved 3D Garment Typography, Exact `#RRGGBB` Brand Colors & Busy-Backdrop RGBA Cutouts.**

3. **7-Technique VFX Masking Engine (`csstudio/mask_engine.py`)**
   - Wall-adjacent wispy hair soft alpha matting, multi-scale joint-luminance guided snapping, dark-on-dark solid garment closure, dual-path thin-feature preserver (wire glasses, chains, watches, studs), silhouette-jitter pruning, contact-shadow luminance tail, and guarded `5view-rear` posterior windows (`locked_changed_px == 0`).

4. **Minimal Gallery Manto Artifact (`studio/character_sheet_studio.html`) & Shareable Verification Film (`csstudio/verify_video.py`)**
   - Native `2K` & `4K` single-file `< 1 MiB` Manto Studio UI (`Compare` · `Levels` stacked Eye/Nose/Lip micro-strips · `0-Diff` zero-CORS GPU binary proof · `Proof` dossier · `8×` Split Loupe · `window.frameo` Redo popover).
   - 20-second 1920×1080 30 fps HyperFrames + GSAP 3.14.2 verification MP4 with stereo studio sound design and zero lint findings.

## Body fit: any body, garment or prop (new in v2.3)

Two rules hold for every person, in all three layouts:

1. **The two left panels are filled by the body.** The top edge of the image cuts at the chin and the shoes stand just above the bottom edge.
2. **The faces are never narrowed.** A body that needs wider panels makes the sheet wider, from 16:9 to 21:9. The close-ups stay at official size or larger.

`fit-guide` draws the placement guide for one character and writes the prompt text that belongs to it. `fit-check` measures the returned sheet against that guide.

| Character | Option | `5view`, `5view-rear` | `3view` |
|---|---|---|---|
| Lean, average, age 10-12 | `adult_lean`, `adult_average`, `youth_10_12` | 16:9 | 16:9 |
| Child 4-9, toddler | `child_4_6`, `child_7_9`, `toddler_2_3` | 21:9 | 16:9 |
| Dwarfism, broad, plus-size | `adult_dwarfism`, `adult_broad`, `adult_plus` | 21:9 | 21:9 |
| Coat, cape, skirt | `--garment '{"top":"shoulder","hem":0.93,"half":0.21}'` | by width | by width |
| Full-length veil or raised hood | `--garment '{"name":"veil","top":"crown","hem":0.98,"half":0.25}'` | 21:9 | 21:9 |
| Staff, walking stick, shield | `--prop '{"name":"staff","side":"viewer_left","top":1.12,"half":0.02}'` | by width | by width |
| Turban, hat, crown | `--headwear '{"name":"turban","rise":0.22,"half":0.46}'` | close-ups make room | close-ups make room |

- Garment and prop numbers are fractions of standing height. `half` is half the width. A prop's `top` is measured up from the floor; one taller than the chin leaves through the top edge, like the head. Headwear numbers are fractions of head height.
- `--set '{"hw":[...]}'` replaces a preset's proportions with ones measured from a reference.
- `verdict`: `OK`, `TUCKED` (the garment or prop is drawn closer to the body, see `tucked`) or `ASK` (it cannot fit; `ask` says why).
- 21:9 sheets: pass the guide **first** and leave the aspect ratio out. Seedream 5.5 returned 4096x1754 at 4K and 3240x1388 at 2K, Nano Banana 3 6122x2624 at 4K.
- `fit-check` exits 2 on `FAIL`.

```bash
python3 -m csstudio fit-guide --preset adult_dwarfism --layout 5view-rear --out guide.png --report fit.json
python3 -m csstudio fit-check sheet.png --fit fit.json --out fit_check.json
python3 -m csstudio baseline sheet.png --layout 5view-rear --fit fit.json --out baseline.json
python3 tests/test_fit.py
```

## CLI Reference

```bash
# 1. Measure 2K or 4K anchor baseline + Eye/Nose/Lip/Sole/Rear-Head levels
uv run --with opencv-contrib-python-headless --with numpy --with scipy --with pillow \
  python3 -m csstudio baseline anchor.png --layout 5view-rear --out baseline.json

# 2. Optional NB3 Level-2 Sketch Annotation (@Image2) or Coord Grid
python3 -m csstudio sketch anchor.png --out sketch.jpg --spec '[{"type":"dashed_circle","box":[0.45,0.72,0.70,0.98],"color":"blue"}]'
python3 -m csstudio sketch anchor.png --out coords.jpg --coords

# 3. Pixel-lock 2K or 4K Wave B edit (with optional NB3 --edit-mask and --occluder-matte)
uv run --with opencv-contrib-python-headless --with numpy --with scipy --with pillow \
  python3 -m csstudio composite \
    --anchor anchor.png --baseline baseline.json --d1-anchor anchor.png --cand raw.png \
    [--edit-mask edit_mask.png] [--occluder-matte occ_rgba.png] [--retinex-detail] \
    --layout 5view-rear --out pixel_locked.png --diag qc_diag.png --report qc.json

# 4. NB3 Non-Destructive Transparent RGBA Layer Stack Compositor (0 extra sheet credits!)
python3 -m csstudio layer-comp --manifest layers.json --layout 5view-rear --out layered.png --report layered_qc.json

# 5. Export 1080p shareable verification video (supports both 2K & 4K sheets)
python3 -m csstudio verify-video --anchor anchor.png --locked pixel_locked.png --report qc.json \
  --character "Victor Tillman" --look-label "D1 → D2" --out verification_reel.mp4

# 6. Build studio_data.json for Manto Character Sheet Studio artifact
python3 -m csstudio studio-data --run-state run_state.json --qc-map qc_map.json --data-out studio_data.json

# 7. Run all 10 dual-resolution / dual-engine stress tests
python3 tests/test_suite.py anchor_2k.png [d2_real_raw.png]
```
