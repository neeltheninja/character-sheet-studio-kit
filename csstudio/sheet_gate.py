"""Validate one look before dispatch. Enforces the single-generation one-sheet contract."""
from .layouts import LAYOUTS

LAYOUT = {k: v["geometry_id"] for k, v in LAYOUTS.items()}
OPEN = {
    ("A", "16:9"): "Render the entire supplied layout as one complete 16:9 photographic character sheet in a single image.",
    ("A", "21:9"): "Turn @Image1 into one complete photographic character sheet in a single image, keeping its exact canvas shape and every panel border exactly where it is drawn.",
    ("B", "16:9"): "Edit the entire 16:9 sheet in @Image1 and return one complete image with every region in place.",
    ("B", "21:9"): "Edit the entire 21:9 sheet in @Image1 and return one complete image with every region in place.",
}

NEED = {"wave", "calls", "n_iterations", "target", "canvas", "reference", "save_to"}
ALSO = {"sized_refs", "model", "model_name", "resolution", "aspect_ratio", "image_urls", "placement_kind", "placement_group", "title", "quality", "background"}

def check(condition, message):
    if not condition:
        raise ValueError(message)

def validate(setup, look, take_id):
    check(setup.get("assembly") == "native_full_sheet", "no assembly or stale plans")
    key = setup.get("layout")
    check(key in LAYOUT and setup.get("geometry_id") == LAYOUT[key], "wrong geometry")
    if look.get("reuse_of"):
        check(not look.get("takes") and not look.get("jobs"), "rewear must not generate")
        return 0
    check(not any(k in look for k in ("views", "jobs", "panel_jobs", "prompts", "assembly")), "split look")
    text = look.get("prompt")
    check(isinstance(text, str) and text.strip(), "one string prompt required")
    takes = look.get("takes", {})
    check(take_id in takes, "missing take")
    t = takes[take_id]
    check(not any(k in t for k in ("views", "raw_view_project", "assembly", "assembly_revision", "jobs", "prompts", "raw", "task_id", "generation_id")), "split, submitted or completed take")
    check(t.get("status") == "ready" and t.get("prompt") == text, "not a single ready prompt")
    model = lambda x: (x.get("dispatch") or {}).get("model") or (x.get("dispatch") or {}).get("model_name") or x.get("model")
    for k, x in takes.items():
        if k != take_id and x.get("status") in ("ready", "submitting", "pending", "unknown"):
            # the user may ask for the same sheet from a second engine while the first still runs; nothing else may overlap
            check(t.get("comparison_authorized") is True and model(t) and model(x) and model(t) != model(x),
                  f"take {k} is still {x['status']}: wait for it, or set comparison_authorized: true and a different dispatch.model on both takes when the user asked for a second engine")
    if len(takes) > 1:
        check(t.get("redo_authorized") is True or t.get("comparison_authorized") is True, "no unapproved second attempt: set redo_authorized: true once the user asked for it")
    job = t.get("dispatch", {})
    check(isinstance(job, dict), "expected one dispatch object")
    check(NEED <= set(job), f"dispatch is missing {sorted(NEED - set(job))}")
    check(set(job) <= NEED | ALSO, f"dispatch has fields that do not belong to one whole-sheet request: {sorted(set(job) - NEED - ALSO)}")
    wave = job["wave"]
    check((wave, job["canvas"]) in OPEN, "canvas must be 16:9 or 21:9")
    check(text.startswith(OPEN[wave, job["canvas"]]), "missing full-sheet instruction for this sheet shape")
    check(job["calls"] == job["n_iterations"] == 1 and job["target"] == "whole_sheet", "split or repeated render")
    target = setup.get("template_url") if wave == "A" else t.get("parent")
    check(isinstance(target, str) and target and job["reference"] == target, "use exact uncut template or parent")
    if wave == "A" and job["canvas"] == "21:9" and "image_urls" in job:
        check(not job.get("aspect_ratio"), "a 21:9 sheet takes no aspect_ratio")
        check(set(job["image_urls"][1:]) <= set(job.get("sized_refs") or []), "on 21:9 every image after the guide must be padded to the sheet's shape (pad-ref) and upscaled so its size is on record; list those in sized_refs")
    path = job["save_to"]
    check(isinstance(path, str) and path.endswith("/takes/" + take_id + "/raw"), "one raw destination")
    return 1
