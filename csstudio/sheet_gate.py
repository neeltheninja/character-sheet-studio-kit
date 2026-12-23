"""Validate one look before dispatch. Enforces the single-generation one-sheet contract."""
from .layouts import LAYOUTS

LAYOUT = {k: v["geometry_id"] for k, v in LAYOUTS.items()}
OPEN = {
    ("A", "16:9"): "Render the entire supplied layout as one complete 16:9 photographic character sheet in a single image.",
    ("A", "21:9"): "Turn @Image1 into one complete photographic character sheet in a single image, keeping its exact canvas shape and every panel border exactly where it is drawn.",
    ("B", "16:9"): "Edit the entire 16:9 sheet in @Image1 and return one complete image with every region in place.",
    ("B", "21:9"): "Edit the entire 21:9 sheet in @Image1 and return one complete image with every region in place.",
}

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
    check(not any(x.get("status") in ("ready", "submitting", "pending", "unknown") for k, x in takes.items() if k != take_id), "another active take")
    if len(takes) > 1:
        check(t.get("redo_authorized") is True, "no unapproved second attempt")
    job = t.get("dispatch", {})
    check(isinstance(job, dict) and set(job) == {"wave", "calls", "n_iterations", "target", "canvas", "reference", "save_to"}, "expected one dispatch object")
    wave = job["wave"]
    check((wave, job["canvas"]) in OPEN, "canvas must be 16:9 or 21:9")
    check(text.startswith(OPEN[wave, job["canvas"]]), "missing full-sheet instruction for this sheet shape")
    check(job["calls"] == job["n_iterations"] == 1 and job["target"] == "whole_sheet", "split or repeated render")
    target = setup.get("template_url") if wave == "A" else t.get("parent")
    check(isinstance(target, str) and target and job["reference"] == target, "use exact uncut template or parent")
    path = job["save_to"]
    check(isinstance(path, str) and path.endswith("/takes/" + take_id + "/raw"), "one raw destination")
    return 1
