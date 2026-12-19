"""Unified CLI for character-sheet-studio-kit v2.1 (`python -m csstudio <cmd>`)."""
import argparse, json
from pathlib import Path
from .baseline import measure_baseline
from .composite import run_pixel_lock
from .cutout import run_cutout
from .layers import compose_layers, prep_binary_mask
from .layouts import LAYOUTS
from .rear_guide import build_rear_guide
from .sheet_gate import validate
from .sketch import draw_coord_grid, draw_sketch
from .studio_data import build_studio_data

def main(argv=None):
    ap = argparse.ArgumentParser(prog="csstudio", description="Character Sheet Studio Kit v2.1 CLI (2K & 4K · Seedream 5.5 + Nano Banana 3)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("baseline")
    p.add_argument("anchor"); p.add_argument("--layout", choices=tuple(LAYOUTS), default="5view"); p.add_argument("--out", default="baseline.json")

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
    p.add_argument("--edit-mask", default=None, help="Optional NB3 Level-3 binary edit mask PNG")
    p.add_argument("--occluder-matte", default=None, help="Optional NB3 transparent RGBA foreground occluder shield")
    p.add_argument("--out", required=True); p.add_argument("--diag", required=True)
    p.add_argument("--report", required=True); p.add_argument("--diff-out", default=None)

    p = sub.add_parser("layer-comp")
    p.add_argument("--manifest", required=True); p.add_argument("--out", required=True)
    p.add_argument("--report", default=None); p.add_argument("--layout", choices=tuple(LAYOUTS), default="5view")

    p = sub.add_parser("rear-guide")
    p.add_argument("donor"); p.add_argument("out"); p.add_argument("--target-size", default=None, help="Optional WxH e.g. 3840x2160")

    p = sub.add_parser("gate"); p.add_argument("plan_json")

    p = sub.add_parser("studio-data")
    p.add_argument("--run-state", required=True); p.add_argument("--data-out", required=True)
    p.add_argument("--title", default=None); p.add_argument("--qc-map", default=None)

    p = sub.add_parser("verify-video")
    p.add_argument("--anchor", required=True); p.add_argument("--locked", required=True)
    p.add_argument("--report", required=True); p.add_argument("--out", required=True)
    p.add_argument("--raw", default=None); p.add_argument("--title", default="Character Sheet Verification")
    p.add_argument("--character", default="Character"); p.add_argument("--look-label", default="D1 → D2")
    p.add_argument("--fps", type=int, default=30); p.add_argument("--silent", action="store_true")
    p.add_argument("--workdir", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "baseline":
        print(json.dumps(measure_baseline(args.anchor, args.layout, args.out), indent=2))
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
        print(json.dumps(run_pixel_lock(args.anchor, args.cand, args.out, args.diag, args.report, args.layout, args.d1_anchor, args.config, args.retinex_detail, args.diff_out, args.edit_mask, args.occluder_matte), indent=2))
    elif args.cmd == "layer-comp":
        print(json.dumps(compose_layers(args.manifest, args.out, args.report, args.layout), indent=2))
    elif args.cmd == "rear-guide":
        print(json.dumps(build_rear_guide(args.donor, args.out, args.target_size), indent=2))
    elif args.cmd == "gate":
        d = json.loads(Path(args.plan_json).read_text(encoding="utf-8"))
        print("DIRECT WHOLE-SHEET REQUESTS:", validate(d["setup"], d["look"], str(d["take_id"])))
    elif args.cmd == "studio-data":
        rs = json.loads(Path(args.run_state).read_text(encoding="utf-8"))
        qcm = json.loads(Path(args.qc_map).read_text(encoding="utf-8")) if args.qc_map else {}
        data = build_studio_data(rs, args.title, qcm)
        Path(args.data_out).write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(json.dumps({"ok": True, "data": args.data_out, "characters": len(data["characters"])}))
    elif args.cmd == "verify-video":
        from .verify_video import export_verification_video
        print(json.dumps(export_verification_video(args.anchor, args.locked, args.report, args.out, raw_path=args.raw,
                         title=args.title, character=args.character, look_label=args.look_label,
                         fps=args.fps, silent=args.silent, workdir=args.workdir), indent=2))

if __name__ == "__main__":
    main()
