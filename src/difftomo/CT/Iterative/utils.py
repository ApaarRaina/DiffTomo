"""
Utilities for gain-optimised FBP.

Contents
--------
- sinogram preparation
- sinogram view interpolation (Fourier zero-padding, linear, custom) + range matching
- FBP ramp filter construction
- regularisers: kernel (streak), TV, TGV
- RED-style denoisers: NLM, BM3D
"""

import math

import torch
import torch.nn.functional as F

try:
    import bm3d as _bm3d
except ImportError:
    _bm3d = None


REG_TYPES = ("kernel", "tv", "tgv", "nlm", "bm3d")
GAIN_INITS = ("zeros", "random")
FILTER_TYPES = ("ram-lak", "shepp-logan", "cosine", "hamming", "hann")
INTERP_METHODS = ("fourier", "fourier_flip", "linear", "none")
INTERP_RANGES = ("clip", "rescale", None)


def bm3d_available():
    return _bm3d is not None


# ==========================================================
# SINOGRAM PREPARATION
# ==========================================================

def prepare_sinogram(sinogram, num_views, num_detectors, device):
    """Return a (B, 1, V, D) float32 tensor on `device`."""

    sinogram = sinogram.to(device=device, dtype=torch.float32)

    if sinogram.ndim == 2:
        sinogram = sinogram.unsqueeze(0).unsqueeze(0)
    elif sinogram.ndim == 3:
        sinogram = sinogram.unsqueeze(1)
    elif sinogram.ndim != 4:
        raise ValueError("Expected (V,D), (B,V,D), or (B,C,V,D).")

    if sinogram.shape[1] != 1:
        raise ValueError("Only single-channel sinograms are supported.")

    if sinogram.shape[-2:] != (num_views, num_detectors):
        raise ValueError(
            f"Expected ({num_views},{num_detectors}), "
            f"got {tuple(sinogram.shape[-2:])}."
        )

    return sinogram


# ==========================================================
# SINOGRAM VIEW INTERPOLATION (sparse V -> dense V_dense)
# ==========================================================

def _fourier_resample_views(sino, num_out):
    """
    Centered zero-padding interpolation along the view axis (dim 2).
    fft -> fftshift -> place in the middle of a zero array -> ifftshift -> ifft.
    sino: (B, C, V, D) -> (B, C, num_out, D)
    """

    V = sino.shape[2]

    if num_out < V:
        raise ValueError("num_out must be >= number of sparse views.")

    if num_out == V:
        return sino

    spec = torch.fft.fftshift(torch.fft.fft(sino, dim=2), dim=2)

    padded = torch.zeros(
        sino.shape[0], sino.shape[1], num_out, sino.shape[3],
        device=sino.device, dtype=spec.dtype
    )

    # Align DC: it sits at index V//2 in the sparse spectrum and
    # num_out//2 in the padded one.
    start = num_out // 2 - V // 2

    padded[:, :, start:start + V] = spec

    out = torch.fft.ifft(torch.fft.ifftshift(padded, dim=2), dim=2).real

    # ifft divides by num_out, fft did not divide by V -> restore amplitude
    return out * (num_out / V)


def fourier_interpolate_views(sino, num_out, mode="periodic"):
    """
    Fourier interpolation of a sinogram along the view axis.

    mode = "periodic": views span a full 360 deg (fan-beam) -> periodic in view.
    mode = "flip"    : views span 180 deg parallel-style, using
                       p(theta + pi, t) = p(theta, -t). The sinogram is extended
                       to 360 deg by flipping the detector axis, resampled and
                       cropped.
    """

    if mode == "periodic":
        return _fourier_resample_views(sino, num_out)

    if mode == "flip":
        ext = torch.cat([sino, sino.flip(-1)], dim=2)
        out = _fourier_resample_views(ext, 2 * num_out)
        return out[:, :, :num_out]

    raise ValueError("mode must be 'periodic' or 'flip'.")


def linear_interpolate_views(sino, num_out):

    return F.interpolate(
        sino, size=(num_out, sino.shape[-1]),
        mode="bilinear", align_corners=True
    )


def _match_range(out, ref, mode):
    """Force `out` into the [min, max] range of `ref`, per batch item."""

    if mode is None:
        return out

    dims = (1, 2, 3)
    lo = ref.amin(dim=dims, keepdim=True)
    hi = ref.amax(dim=dims, keepdim=True)

    if mode == "clip":
        return torch.minimum(torch.maximum(out, lo), hi)

    if mode == "rescale":
        o_lo = out.amin(dim=dims, keepdim=True)
        o_hi = out.amax(dim=dims, keepdim=True)
        scaled = (out - o_lo) / (o_hi - o_lo).clamp(min=1e-12)
        return scaled * (hi - lo) + lo

    raise ValueError(f"match_range must be one of {INTERP_RANGES}.")


def interpolate_sinogram(sino, num_out, method="fourier",
                         match_range="clip", **kwargs):
    """
    method: "fourier" | "fourier_flip" | "linear" | "none" | callable.
        A callable must have the signature  f(sino (B,1,V,D), num_out, **kwargs)
        and return (B,1,num_out,D). Use this to plug in a custom algorithm.

    match_range: "clip" | "rescale" | None
        clip    : clamp the result to [min, max] of the sparse sinogram.
        rescale : affinely map the result's min/max onto the sparse min/max.
        None    : leave the interpolated values untouched.
    """

    with torch.no_grad():

        if callable(method):
            out = method(sino, num_out, **kwargs)
        elif method == "fourier":
            out = fourier_interpolate_views(sino, num_out, "periodic")
        elif method == "fourier_flip":
            out = fourier_interpolate_views(sino, num_out, "flip")
        elif method == "linear":
            out = linear_interpolate_views(sino, num_out)
        elif method == "none":
            if num_out != sino.shape[2]:
                raise ValueError("interp_method='none' needs equal view counts.")
            out = sino
        else:
            raise ValueError(
                f"interp_method must be one of {INTERP_METHODS} or a callable."
            )

        if out.shape != (sino.shape[0], sino.shape[1], num_out, sino.shape[3]):
            raise ValueError(f"Interpolator returned shape {tuple(out.shape)}.")

        out = _match_range(out, sino, match_range)

    return out.detach()


# ==========================================================
# FBP FILTER
# ==========================================================

def build_fbp_filter(projector, pad_len, filter_type, device, dtype):
    """1-D frequency response (F_bins,) of the chosen FBP filter."""

    if filter_type not in FILTER_TYPES:
        raise ValueError(f"Unknown filter type: {filter_type}")

    spacing = float(projector.detector_spacing)

    freqs = torch.fft.rfftfreq(pad_len, d=spacing).to(
        device=device, dtype=dtype
    )

    filt = torch.abs(freqs)

    f_max = 1.0 / (2.0 * spacing)
    x = filt / f_max

    if filter_type == "shepp-logan":
        filt = filt * projector._sinc(x / 2)
    elif filter_type == "cosine":
        filt = filt * torch.cos(torch.pi * x / 2)
    elif filter_type == "hamming":
        filt = filt * (0.54 + 0.46 * torch.cos(torch.pi * x))
    elif filter_type == "hann":
        filt = filt * (0.5 * (1 + torch.cos(torch.pi * x)))

    return filt


# ==========================================================
# KERNEL (STREAK) REGULARISER
# ==========================================================

def _ridge_kernel(angle_deg, length_sigma, size, width, device):

    r = size // 2

    coords = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")

    theta = math.radians(angle_deg)

    a = xx * math.cos(theta) + yy * math.sin(theta)
    c = -xx * math.sin(theta) + yy * math.cos(theta)

    across = (1.0 - c**2 / width**2) * torch.exp(-c**2 / (2.0 * width**2))
    along = torch.exp(-a**2 / (2.0 * length_sigma**2))

    return across * along


def _make_zero_sum(k):

    k = k - k.mean()

    return k / k.clamp(min=0.0).sum()


def build_reg_kernels(
    line_angles,
    x_arms,
    kernel_size,
    line_width,
    length_sigma,
    device
):
    """Returns (kernels (K,1,k,k), names list)."""

    if length_sigma is None:
        length_sigma = kernel_size / 4.0

    kernels, names = [], []

    for angle in line_angles:
        k = _ridge_kernel(angle, length_sigma, kernel_size, line_width, device)
        kernels.append(_make_zero_sum(k))
        names.append(f"line {angle:g} deg")

    for a1, a2 in x_arms:
        k = (
            _ridge_kernel(a1, length_sigma, kernel_size, line_width, device)
            + _ridge_kernel(a2, length_sigma, kernel_size, line_width, device)
        )
        kernels.append(_make_zero_sum(k))
        names.append(f"X {a1:g}/{a2:g} deg")

    return torch.stack(kernels).unsqueeze(1).contiguous(), names


def kernel_regulariser(image, kernels, energy="l1", reduce="mean",
                       tau=None, eps=1e-8):

    response = F.conv2d(image, kernels)

    if tau is not None:
        e = torch.log1p(response**2 / tau**2)
    elif energy == "l1":
        e = torch.sqrt(response**2 + eps)
    else:
        e = response**2

    if reduce == "max":
        e = e.max(dim=1).values
    elif reduce == "sum":
        e = e.sum(dim=1)
    else:
        e = e.mean(dim=1)

    return e.mean()


# ==========================================================
# TV / TGV
# ==========================================================

def dx(u):

    up = F.pad(u, (0, 1, 0, 1), mode="replicate")

    return up[:, :, :-1, 1:] - up[:, :, :-1, :-1]


def dy(u):

    up = F.pad(u, (0, 1, 0, 1), mode="replicate")

    return up[:, :, 1:, :-1] - up[:, :, :-1, :-1]


def grad(u):

    return torch.cat([dx(u), dy(u)], dim=1)


def tv_regulariser(image, eps=1e-6):

    g = grad(image)

    return torch.sqrt((g**2).sum(dim=1) + eps).mean()


def tgv_regulariser(image, w, alpha1=1.0, alpha0=2.0, eps=1e-6):

    if w is None or w.shape[0] != image.shape[0]:
        raise RuntimeError("tgv_w is not initialised; call reconstruct().")

    residual = grad(image) - w

    term1 = torch.sqrt((residual**2).sum(dim=1) + eps)

    w1 = w[:, 0:1]
    w2 = w[:, 1:2]

    e11 = dx(w1)
    e22 = dy(w2)
    e12 = 0.5 * (dy(w1) + dx(w2))

    term0 = torch.sqrt(
        (e11**2 + e22**2 + 2.0 * e12**2).sum(dim=1) + eps
    )

    return alpha1 * term1.mean() + alpha0 * term0.mean()


# ==========================================================
# NLM
# ==========================================================

def _nlm_pass(x, h, patch_radius, search_radius):

    B, C, H, W = x.shape

    s = search_radius
    p = patch_radius

    offsets = [
        (dy_, dx_)
        for dy_ in range(-s, s + 1)
        for dx_ in range(-s, s + 1)
        if (dy_, dx_) != (0, 0)
    ]

    padded = F.pad(x, (s, s, s, s), mode="reflect")

    def shifted(dy_, dx_):
        return padded[:, :, s + dy_:s + dy_ + H, s + dx_:s + dx_ + W]

    distances = []

    for dy_, dx_ in offsets:

        diff_sq = (x - shifted(dy_, dx_)) ** 2

        if p > 0:
            d = F.avg_pool2d(
                diff_sq,
                kernel_size=2 * p + 1,
                stride=1,
                padding=p,
                count_include_pad=False
            )
        else:
            d = diff_sq

        distances.append(d)

    d_min = distances[0]
    for d in distances[1:]:
        d_min = torch.minimum(d_min, d)

    numerator = x.clone()
    denominator = torch.ones_like(x)

    for (dy_, dx_), d in zip(offsets, distances):

        w = torch.exp(-(d - d_min) / (h**2))

        numerator += w * shifted(dy_, dx_)
        denominator += w

    return numerator / denominator


def nlm_denoise(image, h, patch_radius=2, search_radius=5,
                passes=1, positivity=False):

    with torch.no_grad():

        out = image.detach()

        for _ in range(passes):
            out = _nlm_pass(out, h, patch_radius, search_radius)

        if positivity:
            out = torch.clamp(out, min=0.0)

    return out.detach()


# ==========================================================
# BM3D
# ==========================================================

def bm3d_denoise(image, sigma, positivity=False):

    if _bm3d is None:
        raise ImportError("BM3D requires: pip install bm3d")

    with torch.no_grad():

        x = image.detach().cpu().numpy().astype("float32")

        out = x.copy()

        for b in range(x.shape[0]):
            out[b, 0] = _bm3d.bm3d(
                x[b, 0],
                sigma_psd=float(sigma),
                stage_arg=_bm3d.BM3DStages.ALL_STAGES
            )

        out = torch.from_numpy(out).to(
            device=image.device, dtype=image.dtype
        )

        if positivity:
            out = torch.clamp(out, min=0.0)

    return out.detach()