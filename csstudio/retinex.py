"""Edge-damped Chromatic Retinex micro-texture transfer and local grain restoration."""
import math
import cv2
import numpy as np

_SRGB_TO_LIN = np.where(
    np.arange(256, dtype=np.float32) / 255.0 <= 0.04045,
    (np.arange(256, dtype=np.float32) / 255.0) / 12.92,
    (((np.arange(256, dtype=np.float32) / 255.0) + 0.055) / 1.055) ** 2.4,
).astype(np.float32)

_LIN_N = 4096
_LIN_G = np.linspace(0.0, 1.0, _LIN_N, dtype=np.float32)
_LIN_TO_SRGB = np.clip(
    np.where(_LIN_G <= 0.0031308, _LIN_G * 12.92, 1.055 * (_LIN_G ** (1.0 / 2.4)) - 0.055) * 255.0,
    0.0, 255.0,
).astype(np.float32)

def chromatic_retinex_detail_bgr(orig_bgr, edit_bgr, sigma_tex=1.6):
    """Transfers original high-frequency weave/micro-grain where gradient orientations correlate, with edge damping."""
    r_rgb = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2RGB)
    e_rgb = cv2.cvtColor(edit_bgr, cv2.COLOR_BGR2RGB)
    R_lin = _SRGB_TO_LIN[r_rgb]
    E_lin = _SRGB_TO_LIN[e_rgb]
    R_low = cv2.GaussianBlur(R_lin, (0, 0), sigma_tex)
    E_low = cv2.GaussianBlur(E_lin, (0, 0), sigma_tex)
    H_R = R_lin - R_low
    H_E = E_lin - E_low
    R_Y = 0.2126 * R_low[:, :, 0] + 0.7152 * R_low[:, :, 1] + 0.0722 * R_low[:, :, 2]
    E_Y = 0.2126 * E_low[:, :, 0] + 0.7152 * E_low[:, :, 1] + 0.0722 * E_low[:, :, 2]
    H_RY = 0.2126 * H_R[:, :, 0] + 0.7152 * H_R[:, :, 1] + 0.0722 * H_R[:, :, 2]
    grad_r = np.hypot(cv2.Sobel(R_Y, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(R_Y, cv2.CV_32F, 0, 1, ksize=3))
    edge_damp = np.clip(1.0 - (grad_r - 0.06) / 0.14, 0.0, 1.0)[:, :, None]
    mod = np.clip(H_RY / (R_Y + 0.03), -0.32, 0.32)[:, :, None] * edge_damp
    H_tr = E_low * mod + 0.12 * H_RY[:, :, None] * edge_damp * np.clip(1.0 - E_Y[:, :, None] * 2.5, 0.0, 1.0)

    H, W = orig_bgr.shape[:2]
    sw, sh = max(32, W // 2), max(32, H // 2)
    rg = cv2.cvtColor(cv2.resize(orig_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    eg = cv2.cvtColor(cv2.resize(edit_bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    rgx, rgy = cv2.Sobel(rg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(rg, cv2.CV_32F, 0, 1, ksize=3)
    egx, egy = cv2.Sobel(eg, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(eg, cv2.CV_32F, 0, 1, ksize=3)
    dot = cv2.GaussianBlur(rgx * egx + rgy * egy, (0, 0), 7.0)
    nr = np.sqrt(cv2.GaussianBlur(rgx * rgx + rgy * rgy, (0, 0), 7.0) + 16.0)
    ne = np.sqrt(cv2.GaussianBlur(egx * egx + egy * egy, (0, 0), 7.0) + 16.0)
    corr = dot / (nr * ne)
    not_clip = np.clip((0.82 - cv2.resize(R_Y, (sw, sh), interpolation=cv2.INTER_AREA)) / 0.22, 0.0, 1.0)
    smooth_b = np.clip((16.0 - np.maximum(nr, ne)) / 10.0, 0.0, 1.0)
    w_s = cv2.GaussianBlur((np.maximum(np.clip((corr - 0.25) / 0.45, 0.0, 1.0), smooth_b) * not_clip).astype(np.float32), (0, 0), 5.0)
    w_k = cv2.resize(w_s, (W, H), interpolation=cv2.INTER_LINEAR)[:, :, None]
    out_lin = np.clip(E_low + w_k * H_tr + (1.0 - w_k) * H_E, 0.0, 1.0)
    out_rgb = _LIN_TO_SRGB[np.clip(np.rint(out_lin * (_LIN_N - 1)), 0, _LIN_N - 1).astype(np.int32)]
    return cv2.cvtColor(np.rint(out_rgb).astype(np.uint8), cv2.COLOR_RGB2BGR)

def match_local_grain_bgr(edit_bgr, base_bgr, core_b, ring_b, seed=42):
    if core_b.sum() < 100 or ring_b.sum() < 400:
        return edit_bgr
    ef = edit_bgr.astype(np.float32)
    bf = base_bgr.astype(np.float32)
    b_sig = float(np.median(np.abs((bf - cv2.GaussianBlur(bf, (0, 0), 1.0))[ring_b])) * 1.4826)
    c_sig = float(np.median(np.abs((ef - cv2.GaussianBlur(ef, (0, 0), 1.0))[core_b])) * 1.4826)
    need = min(3.5, math.sqrt(max(0.0, b_sig * b_sig - c_sig * c_sig)))
    if need < 0.35:
        return edit_bgr
    H, W = ef.shape[:2]
    rng = np.random.default_rng(seed)
    noisy = ef + rng.normal(0.0, need * 0.88, (H, W, 1)).astype(np.float32) + rng.normal(0.0, need * 0.22, (H, W, 3)).astype(np.float32)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)
