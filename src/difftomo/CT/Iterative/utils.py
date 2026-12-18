import math

import torch
import torch.nn.functional as F

import numpy as np
import SimpleITK as sitk
from torch.utils import data
import copy


GAIN_INITS = ("zeros", "random")
FILTER_TYPES = ("ram-lak", "shepp-logan", "cosine", "hamming", "hann")
INTERP_METHODS = ("fourier", "fourier_flip", "linear", "none")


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


def interpolate_sinogram(sino, num_out, method="fourier", **kwargs):
    """
    method: "fourier" | "fourier_flip" | "linear" | "none" | callable.
        A callable must have the signature  f(sino (B,1,V,D), num_out, **kwargs)
        and return (B,1,num_out,D). Use this to plug in a custom algorithm.

    The interpolated values are returned untouched (no clipping or rescaling).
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

"""
Fan-beam ray construction for SCOPE (replaces the parallel-beam build_coordinate_train / TestData /
TrainData of the original code).

Conventions (everything in pixel units, pixel size = 1):
  * image frame: origin at the image centre, x = column direction, y = row direction,
    extent x in [-W/2, W/2], y in [-H/2, H/2]
  * network input: u = (x + W/2) / W, v = (y + H/2) / H, both in [0, 1]  (what tinycudann expects)
  * view angle beta = angle_sign * angle + angle_offset; source = sid * (cos beta, sin beta);
    the detector lies on the opposite side, detector axis = (-sin beta, cos beta)
  * detector bin j sits at u_j = detector_sign * spacing * (j - (M-1)/2 + detector_shift)
    flat detector : u_j is the position on the detector line, at distance sdd from the source
    curved detector: u_j is the arc length on a circle of radius sdd around the source
  * a ray sum is  step * sum_k f(p_k),  with p_k midpoint samples of the part of the ray inside the image,
    so it approximates the line integral in pixel units (image value * path length in pixels)

angle_sign / angle_offset / detector_sign / detector_shift are the knobs that depend on how YOUR projector
orders views and bins. Do not guess them: run check_geometry() against projector.forward(image).
"""

class FanGeometry:
    def __init__(self, image_shape, sid, sdd, detector_spacing, num_bins, coverage_deg=360.0,
                 curved=False, n_samples=None, angle_sign=1.0, angle_offset=0.0,
                 detector_sign=1.0, detector_shift=0.0):
        self.H, self.W = int(image_shape[-2]), int(image_shape[-1])
        self.sid = float(sid)
        self.sdd = float(sdd)
        self.detector_spacing = float(detector_spacing)
        self.num_bins = int(num_bins)
        self.coverage_deg = float(coverage_deg)
        self.curved = bool(curved)
        # samples per ray inside the image (step <= 1 pixel along the longest chord by default)
        self.n_samples = int(n_samples) if n_samples else int(math.ceil(math.hypot(self.H, self.W)))
        self.angle_sign = float(angle_sign)
        self.angle_offset = float(angle_offset)
        self.detector_sign = float(detector_sign)
        self.detector_shift = float(detector_shift)

    @classmethod
    def from_projector(cls, projector, image_shape, sid=None, sdd=None, **kwargs):
        """
        Reads distance / detector_spacing / detectors / coverage from the projector. sid = D and sdd = 2D
        (flat detector D behind the centre) and detector_shift = -0.5 are the readings assumed for the
        Siddon FanBeamProjector earlier in this project: they are NOT verified, run check_geometry().
        Distances and spacing must be in pixel units.
        """
        D = float(projector.distance)
        kwargs.setdefault("detector_shift", -0.5)
        return cls(image_shape,
                   sid=D if sid is None else sid,
                   sdd=2.0 * D if sdd is None else sdd,
                   detector_spacing=float(projector.detector_spacing),
                   num_bins=int(projector.detectors),
                   coverage_deg=math.degrees(float(projector.coverage)),
                   **kwargs)

    def with_conventions(self, **kwargs):
        g = copy.copy(self)
        for k, v in kwargs.items():
            if k not in ("angle_sign", "angle_offset", "detector_sign", "detector_shift"):
                raise ValueError(f"unknown convention {k!r}")
            setattr(g, k, float(v))
        return g

    def view_angles(self, num_views):
        """Same as np.linspace(0, coverage, num_views + 1)[:-1] of the original code."""
        return np.arange(num_views) * self.coverage_deg / num_views

    def rays(self, angle_deg, bin_idx=None):
        """
        Rays of one view. bin_idx: detector bins (default: all).
        Returns coords (m, n_samples, 2) float32 in [0, 1] (columns: u, v) and step (m,) float32
        (path length per sample in pixels; 0 for rays that miss the image).
        """
        bin_idx = np.arange(self.num_bins) if bin_idx is None else np.asarray(bin_idx)
        n = self.n_samples
        beta = math.radians(self.angle_sign * angle_deg + self.angle_offset)
        axis = np.array([math.cos(beta), math.sin(beta)])
        perp = np.array([-math.sin(beta), math.cos(beta)])
        src = self.sid * axis

        u = self.detector_sign * self.detector_spacing * (bin_idx - (self.num_bins - 1) / 2.0 + self.detector_shift)
        if self.curved:
            gamma = u / self.sdd
            d = -np.cos(gamma)[:, None] * axis[None, :] + np.sin(gamma)[:, None] * perp[None, :]
        else:
            d = -self.sdd * axis[None, :] + u[:, None] * perp[None, :]
            d = d / np.linalg.norm(d, axis=1, keepdims=True)

        # intersection with the image box (slab method)
        hx, hy = self.W / 2.0, self.H / 2.0
        with np.errstate(divide="ignore", invalid="ignore"):
            tx1, tx2 = (-hx - src[0]) / d[:, 0], (hx - src[0]) / d[:, 0]
            ty1, ty2 = (-hy - src[1]) / d[:, 1], (hy - src[1]) / d[:, 1]
        tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
        tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
        t0 = np.maximum(tmin, 0.0)
        ok = np.isfinite(t0) & np.isfinite(tmax) & (tmax > t0)
        t0 = np.where(ok, t0, 0.0)
        length = np.where(ok, tmax - t0, 0.0)

        k = (np.arange(n) + 0.5) / n                                       # midpoint rule
        t = t0[:, None] + length[:, None] * k[None, :]                     # (m, n)
        pts = src[None, None, :] + t[..., None] * d[:, None, :]            # (m, n, 2)
        coords = np.stack([(pts[..., 0] + hx) / self.W, (pts[..., 1] + hy) / self.H], axis=-1)
        coords = np.clip(coords, 0.0, 1.0).astype(np.float32)
        return coords, (length / n).astype(np.float32)


def build_coordinate_train(geometry, angle, bin_idx=None):
    """Fan-beam version of the original function: coordinates (m, n_samples, 2) and step (m,) of one view."""
    return geometry.rays(angle, bin_idx)


class TestData(data.Dataset):
    def __init__(self, theta, geometry):
        self.geometry = geometry
        self.angles = geometry.view_angles(theta)      # theta dense views over the full coverage

    def __len__(self):
        return len(self.angles)

    def __getitem__(self, item):
        rays, step = build_coordinate_train(self.geometry, self.angles[item])   # (M, n, 2), (M,)
        return rays, step


class TrainData(data.Dataset):
    def __init__(self, theta, sinogram, sample_N, geometry):
        self.sample_N = sample_N
        self.geometry = geometry
        # sparse-view sinogram (K, M), given directly instead of loaded from a path
        if isinstance(sinogram, torch.Tensor):
            sinogram = sinogram.detach().cpu().numpy()
        self.sinogram = np.squeeze(np.asarray(sinogram))
        num_angles, L = self.sinogram.shape
        if L != geometry.num_bins or num_angles != theta:
            raise ValueError(f"sinogram {self.sinogram.shape} does not match theta={theta}, "
                             f"num_bins={geometry.num_bins}")
        self.angles = geometry.view_angles(theta)

    def __len__(self):
        return len(self.angles)

    def __getitem__(self, item):
        # sample rays of the view (rays are built on the fly, only the sampled ones)
        sample_indices = np.random.choice(self.geometry.num_bins, self.sample_N, replace=False)
        ray_sample, step = build_coordinate_train(self.geometry, self.angles[item], sample_indices)  # (S, n, 2), (S,)
        projection_l_sample = self.sinogram[item, sample_indices].astype(np.float32)               # (S,)
        return ray_sample, step, projection_l_sample


def check_geometry(geometry, image, sinogram, n_check=6, search=True, verbose=True):
    """
    Validates the ray geometry without any training: the ray sums through the KNOWN image (bilinear
    interpolation, i.e. an oracle network) must reproduce projector.forward(image).

        sino = projector.forward(image_tensor)         # same image, same projector, K views
        best = check_geometry(geometry, image_np, sino)
        geometry = geometry.with_conventions(**{k: best[k] for k in
                                                ("angle_sign", "angle_offset", "detector_sign", "detector_shift")})

    A good geometry gives rel_err_scaled of a few percent at most and scale ~ 1. scale != 1 with a small
    scaled error means a units problem (sid / sdd / spacing not in pixel units, or the projector's pixel
    size is not 1); a large error everywhere means a wrong geometry (sid, sdd, curved/flat, spacing).
    """
    from scipy.ndimage import map_coordinates

    image = np.asarray(image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else image, dtype=np.float32)
    image = np.squeeze(image)
    sino = sinogram.detach().cpu().numpy() if isinstance(sinogram, torch.Tensor) else np.asarray(sinogram)
    sino = np.squeeze(sino).astype(np.float64)
    K, M = sino.shape
    H, W = image.shape
    if M != geometry.num_bins:
        raise ValueError(f"sinogram has {M} bins, geometry {geometry.num_bins}")

    sel = np.unique(np.linspace(0, K - 1, n_check).round().astype(int))
    angles = geometry.view_angles(K)[sel]
    target = sino[sel]

    def forward(g):
        out = np.zeros((len(sel), M))
        for a, ang in enumerate(angles):
            rays, step = g.rays(ang)                                         # (M, n, 2), (M,)
            pix = np.stack([rays[..., 1] * H - 0.5, rays[..., 0] * W - 0.5]).reshape(2, -1)   # (row, col)
            vals = map_coordinates(image, pix, order=1, mode="constant", cval=0.0).reshape(M, -1)
            out[a] = vals.sum(axis=1) * step
        return out

    cur = dict(angle_sign=geometry.angle_sign, angle_offset=geometry.angle_offset,
               detector_sign=geometry.detector_sign, detector_shift=geometry.detector_shift)
    candidates = [cur]
    if search:
        for a_s in (1.0, -1.0):
            for a_o in (0.0, 90.0, 180.0, 270.0):
                for d_s in (1.0, -1.0):
                    for d_sh in (-0.5, 0.0, 0.5):
                        c = dict(angle_sign=a_s, angle_offset=a_o, detector_sign=d_s, detector_shift=d_sh)
                        if c not in candidates:
                            candidates.append(c)

    tn = np.linalg.norm(target) + 1e-12
    results = []
    for c in candidates:
        pred = forward(geometry.with_conventions(**c))
        scale = float((pred * target).sum() / ((pred * pred).sum() + 1e-12))
        results.append(dict(c, scale=scale,
                            rel_err=float(np.linalg.norm(pred - target) / tn),
                            rel_err_scaled=float(np.linalg.norm(scale * pred - target) / tn)))

    current = results[0]
    results.sort(key=lambda r: r["rel_err_scaled"])
    if verbose:
        print(f"current settings : rel_err={current['rel_err']:.4f}  rel_err_scaled={current['rel_err_scaled']:.4f}  "
              f"scale={current['scale']:.4f}")
        for r in results[:5]:
            print(f"  angle_sign={r['angle_sign']:+.0f} angle_offset={r['angle_offset']:5.0f} "
                  f"detector_sign={r['detector_sign']:+.0f} detector_shift={r['detector_shift']:+.1f} | "
                  f"rel_err_scaled={r['rel_err_scaled']:.4f} scale={r['scale']:.4f}")
    return results[0]