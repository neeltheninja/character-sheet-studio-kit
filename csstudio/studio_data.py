"""Build studio_data.json for Character Sheet Studio Manto Artifact from resolved run state."""
import json
from pathlib import Path
from .layouts import LAYOUTS, scale_layout

def _to_list(v):
    if isinstance(v, list): return v
    if isinstance(v, dict):
        return [v[k] for k in sorted(v.keys(), key=lambda x: int(x) if str(x).isdigit() else 999999)]
    return []

def _is_http(v):
    return isinstance(v, str) and (v.startswith("http://") or v.startswith("https://"))

def _latest_take(takes):
    if not isinstance(takes, dict): return None, {}
    keys = sorted(takes.keys(), key=lambda x: int(x) if str(x).isdigit() else 0)
    for k in reversed(keys):
        t = takes[k]
        if isinstance(t, dict) and (_is_http(t.get("pixel_locked")) or _is_http(t.get("raw"))):
            return str(k), t
    return (str(keys[-1]), takes[keys[-1]]) if keys else (None, {})

GEOMETRY = {k: v["geometry_id"] for k, v in LAYOUTS.items()}

def _panels(baseline, layout, dims):
    """Panel rectangles for the Studio page: measured on the anchor when the baseline has them, else the locked ones."""
    if isinstance(baseline.get("panels"), dict):
        return {k: _to_list(v) for k, v in baseline["panels"].items()}
    return {k: list(v) for k, v in scale_layout(layout if layout in LAYOUTS else "5view", int(dims[0]), int(dims[1]))["rear_panels"].items()}

def build_studio_data(rs, title_override=None, qc_files=None):
    qc_files = qc_files or {}
    setup = rs.get("setup", {}) if isinstance(rs.get("setup"), dict) else {}
    layout = setup.get("layout") or "5view"
    geometry_id = setup.get("geometry_id") or GEOMETRY.get(layout, "f8-neck-v1")
    wave_a_model = setup.get("wave_a_model") or "seedream-5-5"
    wave_b_model = setup.get("wave_b_model") or wave_a_model
    heading = title_override or (rs.get("about", {}) or {}).get("title") or "Character Sheet Studio"

    chars_in = rs.get("characters", {}) if isinstance(rs.get("characters"), dict) else {}
    characters = []
    run_layout, run_geometry = layout, geometry_id
    for slug in sorted(chars_in.keys()):
        # a character may use its own layout inside one run
        own = (chars_in[slug] or {}).get("body_fit") if isinstance(chars_in[slug], dict) else None
        layout = (own.get("layout") if isinstance(own, dict) else None) or run_layout
        geometry_id = GEOMETRY.get(layout, run_geometry) if layout != run_layout else run_geometry
        ch = chars_in[slug]
        if not isinstance(ch, dict): continue
        name = ch.get("name") or slug.replace("_", " ").title()
        baseline = ch.get("baseline", {}) if isinstance(ch.get("baseline"), dict) else {}
        looks_in = ch.get("looks", {}) if isinstance(ch.get("looks"), dict) else {}
        look_keys = sorted(looks_in.keys(), key=lambda k: (0 if k == "D1" else 1, int(k[1:]) if len(k) > 1 and k[1:].isdigit() else 999, k))

        d1 = looks_in.get("D1", {}) if isinstance(looks_in.get("D1"), dict) else {}
        _, d1_take = _latest_take(d1.get("takes", {}))
        anchor_url = d1.get("clean_anchor") or d1.get("final") or d1_take.get("pixel_locked") or d1_take.get("raw") or ""
        if not _is_http(anchor_url):
            for lk in look_keys:
                _, lt = _latest_take(looks_in[lk].get("takes", {}))
                cand_u = looks_in[lk].get("final") or lt.get("pixel_locked") or lt.get("raw") or ""
                if _is_http(cand_u): anchor_url = cand_u; break

        looks_out = []
        for lk in look_keys:
            lo = looks_in[lk]
            if not isinstance(lo, dict): continue
            reuse_of = lo.get("reuse_of")
            t_id, t = _latest_take(lo.get("takes", {}))
            img_url = lo.get("final") or lo.get("clean_anchor") or t.get("pixel_locked") or t.get("raw") or ""
            if reuse_of and not _is_http(img_url):
                ref_lo = looks_in.get(reuse_of, {})
                _, rt = _latest_take(ref_lo.get("takes", {}))
                img_url = ref_lo.get("final") or rt.get("pixel_locked") or rt.get("raw") or anchor_url
            if not _is_http(img_url): continue

            qc = t.get("qc", {}) if isinstance(t.get("qc"), dict) else {}
            if f"{slug}:{lk}" in qc_files:
                qc = json.loads(Path(qc_files[f"{slug}:{lk}"]).read_text(encoding="utf-8"))
            elif lk in qc_files:
                qc = json.loads(Path(qc_files[lk]).read_text(encoding="utf-8"))

            parent_url = t.get("parent") if _is_http(t.get("parent")) else anchor_url
            raw_url = t.get("raw") if _is_http(t.get("raw")) and t.get("raw") != img_url else None
            diff_url = t.get("diff_proof") if _is_http(t.get("diff_proof")) else None
            wr = lo.get("wardrobe_read", {}) if isinstance(lo.get("wardrobe_read"), dict) else {}
            summary = lo.get("summary") or wr.get("summary") or ("Clean Studio Anchor" if lk == "D1" else (f"Rewear of {reuse_of}" if reuse_of else f"Pixel-Locked Edit · {lk}"))
            looks_out.append({
                "id": f"{slug}_{lk}", "character": slug, "look": lk, "is_anchor": lk == "D1", "reuse_of": reuse_of,
                "label": f"{lk} · {lo.get('title') or ('Anchor' if lk == 'D1' else 'Edited Look')}",
                "summary": str(summary), "image": img_url, "parent_image": parent_url,
                "raw_image": raw_url, "diff_image": diff_url,
                "model": lo.get("model") or (wave_a_model if lk == "D1" else wave_b_model),
                "take_id": t_id, "verdict": qc.get("verdict") or ("ANCHOR" if lk == "D1" else "PASS"),
                "zero_change_proof": qc.get("zero_change_proof"), "landmarks_qc": qc.get("landmarks_qc"),
                "final_qc": qc.get("final_qc"), "locks": qc.get("locks"), "panel_rects": qc.get("panel_rects"),
                "changed_islands": _to_list(qc.get("changed_islands")), "elapsed_s": qc.get("elapsed_s"),
            })

        dims = (baseline.get("dims") if isinstance(baseline.get("dims"), (list, tuple)) and len(baseline.get("dims")) == 2 else None) or [2828, 1590]
        if looks_out:
            for lo_i in looks_out:
                if isinstance(lo_i.get("final_qc"), dict) and isinstance(lo_i["final_qc"].get("dims"), list) and len(lo_i["final_qc"]["dims"]) == 2:
                    dims = lo_i["final_qc"]["dims"]; break
            res_tier = baseline.get("resolution_tier") or ("4K" if max(dims) >= 3400 else "2K")
            characters.append({"slug": slug, "name": name, "layout": layout, "geometry_id": geometry_id,
                               "width": int(dims[0]), "height": int(dims[1]), "resolution_tier": res_tier,
                               "panels": _panels(baseline, layout, dims), "anchor_image": anchor_url, "baseline": baseline, "looks": looks_out})

    used = {c["layout"] for c in characters}
    layout, geometry_id = (characters[0]["layout"], characters[0]["geometry_id"]) if len(used) == 1 else (run_layout, run_geometry)
    total_looks = sum(len(c["looks"]) for c in characters)
    w_top = characters[0]["width"] if characters else 2828
    h_top = characters[0]["height"] if characters else 1590
    tier_top = characters[0]["resolution_tier"] if characters else "2K"
    return {
        "schema": "character_sheet_studio_v1", "heading": heading,
        "subheading": f"{layout} ({geometry_id}) · {tier_top} ({w_top}×{h_top}) · {len(characters)} character{'s' if len(characters)!=1 else ''} · {total_looks} look{'s' if total_looks!=1 else ''}",
        "width": w_top, "height": h_top, "resolution_tier": tier_top, "layout": layout, "geometry_id": geometry_id, "characters": characters,
    }
