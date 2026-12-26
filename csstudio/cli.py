"""Unified CLI for character-sheet-studio-kit v2.4 (`python -m csstudio <cmd>`)."""
import argparse, json
from pathlib import Path
from .baseline import measure_baseline
from .composite import require_official, run_pixel_lock
from .cutout import run_cutout
from .layers import compose_layers, prep_binary_mask
from .facefix import fix_face_width
from .wallfix import fix_wall_line
from .figure import measure_reference, pad_like
from .fit import PRESETS, build_fit_guide, check_fit
from .layouts import LAYOUTS
from .rear_guide import build_rear_guide
from .sheet_gate import validate
from .sketch import draw_coord_grid, draw_sketch
from .studio_data import build_studio_data

def main(argv=None):
    ap = argparse.ArgumentParser(prog="csstudio", description="Character Sheet Studio Kit v2.4 CLI (2K & 4K · Seedream 5.5 + Nano Banana 3)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("baseline")
    p.add_argument("anchor"); p.add_argument("--layout", choices=tuple(LAYOUTS), default="5view"); p.add_argument("--out", default="baseline.json")
    p.add_argument("--fit", default=None, help="fit.json of the guide this anchor was made from")

    p = sub.add_parser("cutout")
    p.add_argument("src"); p.add_argument("out_rgba"); p.add_argument("preview_jpg")
    p.add_argument("--mode", choices=("auto", "flat_lay", "neck_crop", "legacy_3view", "scrub_rgba"), default="neck_crop")
    p.add_argument("--top-frac", type=float, default=0.17); p.add_argument("--t", type=float, default=22.0)
    p.add_argument("--alpha-thresh", type=int, default=16); p.add_argument("--match-aspect", default=None)

    p = sub.add_parser("sketch")
    p.add_argument("src"); p.add_argument("--out", required=True)
    p.add_argument("--spec", default=None, help="JSON string or file path of NB3 sketch marks")
    p.add_argument("--coords", action="store_true", help="Render offline coordinate grid instead of sketch marks")

    p = sub.add_parser("mask-prep")
    p.add_argument("mask"); p.add_argument("--width", type=int, required=True); p.add_argument("--height", type=int, required=True)
    p.add_argument("--out", required=True); p.add_argument("--dilate", type=int, default=8)

    p = sub.add_parser("composite")
    p.add_argument("--anchor", required=True); p.add_argument("--cand", required=True)
    p.add_argument("--d1-anchor", default=None); p.add_argument("--layout", choices=tuple(LAYOUTS), default="5view")
    p.add_argument("--config", default=None); p.add_argument("--retinex-detail", action="store_true")
    p.add_argument("--keep-faces", action="store_true", help="The edit does not change the face: keep every face bit-exact, forehead to chin")
    p.add_argument("--edit-mask", default=None, help="Optional NB3 Level-3 binary edit mask PNG")
    p.add_argument("--occluder-matte", default=None, help="Optional NB3 transparent RGBA foreground occluder shield")
    p.add_argument("--out", required=True); p.add_argument("--diag", required=True)
    p.add_argument("--report", required=True); p.add_argument("--diff-out", default=None)
    p.add_argument("--baseline", default=None, help="baseline.json of this same anchor: use its measured panel edges")

    p = sub.add_parser("layer-comp")
    p.add_argument("--manifest", required=True); p.add_argument("--out", required=True)
    p.add_argument("--report", default=None); p.add_argument("--layout", choices=tuple(LAYOUTS), default="5view")
    p.add_argument("--baseline", default=None, help="baseline.json of this same anchor: use its measured panel edges")

    p = sub.add_parser("rear-guide")
    p.add_argument("donor"); p.add_argument("out"); p.add_argument("--target-size", default=None, help="Optional WxH e.g. 3840x2160")

    p = sub.add_parser("fit-measure", help="Real proportions of a body photo, cut-out or older character sheet, for fit-guide --body-ref")
    p.add_argument("image"); p.add_argument("--out", required=True, help="report JSON"); p.add_argument("--rear", default=None, help="photo of the back, when there is one")
    p.add_argument("--chin", type=float, default=None, help="chin line in image pixels, only when it cannot be found")
    p.add_argument("--kind", choices=("auto", "photo") + tuple(LAYOUTS), default="auto"); p.add_argument("--crops", default=None, help="file prefix for the single-figure crops")

    p = sub.add_parser("pad-ref", help="Put a reference on a canvas of the parent sheet's shape, for a 21:9 Wave B edit with a reference")
    p.add_argument("ref"); p.add_argument("--like", required=True, help="the parent sheet"); p.add_argument("--out", required=True)

    p = sub.add_parser("face-fix", help="Bring a slightly widened or thinned frontal close-up back to the reference's width, without a generation")
    p.add_argument("sheet"); p.add_argument("--out", required=True); p.add_argument("--fit", default=None); p.add_argument("--identity", default=None)
    p.add_argument("--layout", choices=tuple(LAYOUTS), default=None); p.add_argument("--report", default=None)

    p = sub.add_parser("wall-fix", help="Remove the faint tone line on the wall between the front and back bodies, without a generation")
    p.add_argument("sheet"); p.add_argument("--out", required=True); p.add_argument("--layout", choices=tuple(LAYOUTS), default=None)
    p.add_argument("--fit", default=None); p.add_argument("--report", default=None)

    p = sub.add_parser("fit-guide", help="Placement guide in which this body fills both body panels, chin to shoes")
    p.add_argument("--preset", choices=tuple(PRESETS), default=None); p.add_argument("--out", required=True); p.add_argument("--report", required=True)
    p.add_argument("--layout", choices=tuple(LAYOUTS), required=True, help="The layout the user chose. Its panels stay; a body that needs wider panels makes the sheet 21:9")
    p.add_argument("--garment", default=None, help='JSON, e.g. {"top":"waist","hem":0.99,"half":0.33}')
    p.add_argument("--prop", default=None, help='JSON, e.g. {"side":"viewer_left","top":1.12,"half":0.02}')
    p.add_argument("--headwear", default=None, help='JSON in fractions of head height, e.g. {"name":"turban","rise":0.28,"half":0.48}')
    p.add_argument("--face", default=None, help="Front face photo of this person: placed in the centre panel at natural proportions")
    p.add_argument("--body-ref", default=None, help="Report of fit-measure: use this person's own outline instead of a preset")
    p.add_argument("--wear", choices=("keep", "change"), default="keep", help="keep: place the reference's body photos, clothes included; change: draw only the outline")
    p.add_argument("--upper", default=None, help="Photo for the upper right panel"); p.add_argument("--lower", default=None, help="Photo for the lower right panel of 5view")
    p.add_argument("--rear-head", default=None, help="Photo of the back of the head for 5view-rear")
    p.add_argument("--body", default=None, help="Body sentence for the prompt, below the neck only; replaces the preset's")
    p.add_argument("--identity", default="@Image1", help="Where facial proportions come from: @Image1, or 'the description' for a text-only character")
    p.add_argument("--set", default=None, help="JSON with measured proportions that replace the preset's")
    p.add_argument("--height", type=int, default=2160, help="Guide height in pixels: 2160 for 4K, 1590 for 2K"); p.add_argument("--mask-out", default=None)

    p = sub.add_parser("fit-check", help="Measure a returned sheet against its fit-guide report; exit 2 on FAIL")
    p.add_argument("sheet"); p.add_argument("--fit", required=True); p.add_argument("--out", default=None)
    p.add_argument("--identity", default=None, help="Front face photo to measure the face width against; not needed when the guide was built with --face")
    p.add_argument("--diag", default=None, help="Comparison picture: front beside mirrored back, reference face beside the sheet's")

    p = sub.add_parser("gate"); p.add_argument("plan_json")

    p = sub.add_parser("studio-data")
    p.add_argument("--run-state", required=True); p.add_argument("--data-out", required=True)
    p.add_argument("--title", default=None); p.add_argument("--qc-map", default=None)
    p.add_argument("--baseline-map", default=None, help='JSON file {"<slug>": "baseline.json"}')

    p = sub.add_parser("verify-video")
    p.add_argument("--anchor", required=True); p.add_argument("--locked", required=True)
    p.add_argument("--report", required=True); p.add_argument("--out", required=True)
    p.add_argument("--raw", default=None); p.add_argument("--title", default="Character Sheet Verification")
    p.add_argument("--character", default="Character"); p.add_argument("--look-label", default="D1 → D2")
    p.add_argument("--fps", type=int, default=30); p.add_argument("--silent", action="store_true")
    p.add_argument("--workdir", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "baseline":
        print(json.dumps(measure_baseline(args.anchor, args.layout, args.out, args.fit), indent=2))
    elif args.cmd == "cutout":
        print(json.dumps(run_cutout(args.src, args.out_rgba, args.preview_jpg, args.mode, args.top_frac, args.t, args.alpha_thresh, args.match_aspect), indent=2))
    elif args.cmd == "sketch":
        if args.coords:
            print(json.dumps(draw_coord_grid(args.src, args.out), indent=2))
        else:
            sp = json.loads(args.spec) if args.spec.strip().startswith(("[", "{")) else json.loads(Path(args.spec).read_text(encoding="utf-8"))
            print(json.dumps(draw_sketch(args.src, args.out, sp), indent=2))
    elif args.cmd == "mask-prep":
        print(json.dumps(prep_binary_mask(args.mask, args.width, args.height, args.out, args.dilate), indent=2))
    elif args.cmd == "composite":
        if not args.baseline: require_official(args.anchor, args.layout)
        print(json.dumps(run_pixel_lock(args.anchor, args.cand, args.out, args.diag, args.report, args.layout, args.d1_anchor, args.config, args.retinex_detail, args.diff_out, args.edit_mask, args.occluder_matte, args.baseline, args.keep_faces), indent=2))
    elif args.cmd == "layer-comp":
        if not args.baseline:
            m = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
            require_official(m["base"], m.get("layout", args.layout))
        print(json.dumps(compose_layers(args.manifest, args.out, args.report, args.layout, args.baseline), indent=2))
    elif args.cmd == "rear-guide":
        print(json.dumps(build_rear_guide(args.donor, args.out, args.target_size), indent=2))
    elif args.cmd == "fit-guide":
        js = lambda v: json.loads(v) if v else None
        print(json.dumps(build_fit_guide(args.preset, args.out, args.report, args.layout, js(args.garment), js(args.prop), js(args.headwear), js(args.set),
                                         args.height, args.mask_out, args.body, args.identity, args.face, args.body_ref, args.wear, args.upper, args.lower, args.rear_head), indent=2, ensure_ascii=False))
    elif args.cmd == "fit-measure":
        print(json.dumps(measure_reference(args.image, args.out, args.rear, args.chin, args.kind, args.crops), indent=2))
    elif args.cmd == "pad-ref":
        print(json.dumps(pad_like(args.ref, args.like, args.out), indent=2))
    elif args.cmd == "wall-fix":
        print(json.dumps(fix_wall_line(args.sheet, args.out, args.layout, args.fit, args.report), indent=2))
    elif args.cmd == "face-fix":
        print(json.dumps(fix_face_width(args.sheet, args.out, args.fit, args.identity, args.layout, args.report), indent=2))
    elif args.cmd == "fit-check":
        r = check_fit(args.sheet, args.fit, args.out, args.identity, args.diag)
        print(json.dumps(r, indent=2, default=int))
        raise SystemExit(2 if r["verdict"] == "FAIL" else 0)
    elif args.cmd == "gate":
        d = json.loads(Path(args.plan_json).read_text(encoding="utf-8"))
        print("DIRECT WHOLE-SHEET REQUESTS:", validate(d["setup"], d["look"], str(d["take_id"])))
    elif args.cmd == "studio-data":
        rs = json.loads(Path(args.run_state).read_text(encoding="utf-8"))
        qcm = json.loads(Path(args.qc_map).read_text(encoding="utf-8")) if args.qc_map else {}
        bm = json.loads(Path(args.baseline_map).read_text(encoding="utf-8")) if args.baseline_map else {}
        data = build_studio_data(rs, args.title, qcm, bm)
        Path(args.data_out).write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(json.dumps({"ok": True, "data": args.data_out, "characters": len(data["characters"])}))
    elif args.cmd == "verify-video":
        from .verify_video import export_verification_video
        print(json.dumps(export_verification_video(args.anchor, args.locked, args.report, args.out, raw_path=args.raw,
                         title=args.title, character=args.character, look_label=args.look_label,
                         fps=args.fps, silent=args.silent, workdir=args.workdir), indent=2))

if __name__ == "__main__":
    main()
