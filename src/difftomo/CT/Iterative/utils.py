import math

import torch
import torch.nn.functional as F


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

# --------------------------------------------------------------------------------------
# Parallel-beam geometry
# --------------------------------------------------------------------------------------
def detector_positions(n_detectors, device="cpu", spacing=1.0, shift=0.0):
    """rho_j = (j - (M - 1) / 2 + shift) * spacing   (shift in detector bins)"""
    return (torch.arange(n_detectors, device=device, dtype=torch.float32) - (n_detectors - 1) / 2.0 + shift) * spacing


def num_ray_samples(height, width):
    """Number of 1-pixel-spaced samples needed to cover the image diagonal."""
    return int(math.ceil(math.sqrt(height ** 2 + width ** 2)))


def ray_points(theta, rho, n_samples):
    """
    theta: (k,) radians, rho: (k, m) -> sample points (k, m, S, 2) as (x, y) in centred pixel units.
        p(s) = rho * (cos, sin) + s * (-sin, cos)      (lies on  x cos + y sin = rho)
    """
    s = torch.arange(n_samples, device=theta.device, dtype=torch.float32) - (n_samples - 1) / 2.0
    c = torch.cos(theta)[:, None, None]
    sn = torch.sin(theta)[:, None, None]
    r = rho[:, :, None]
    x = r * c - s * sn
    y = r * sn + s * c
    return torch.stack((x, y), dim=-1)


def fan_ray_points(theta, u, n_samples, sid, sdd, curved=False):
    """
    Fan-beam rays. Source at sid * (cos theta, sin theta); the detector sits on the opposite side of the
    rotation centre at source-detector distance sdd. u (k, m) is the detector coordinate of each ray
    (distance from the central ray: along a flat detector, or arc length on a curved/equiangular one).
    -> sample points (k, m, S, 2), spaced 1 pixel apart along each ray (ray direction is a unit vector).
    """
    n = torch.stack((torch.cos(theta), torch.sin(theta)), dim=-1)[:, None, None, :]    # centre -> source
    t = torch.stack((-torch.sin(theta), torch.cos(theta)), dim=-1)[:, None, None, :]   # detector axis
    gamma = (u / sdd) if curved else torch.atan(u / sdd)                               # fan angle of each ray
    cg, sg = torch.cos(gamma)[..., None, None], torch.sin(gamma)[..., None, None]
    d = -cg * n + sg * t                                                               # (k, m, 1, 2) unit dir
    src = sid * n
    s_c = sid * cg                                                                     # source -> closest point to centre
    s = s_c + (torch.arange(n_samples, device=theta.device, dtype=torch.float32) - (n_samples - 1) / 2.0)[None, None, :, None]
    return src + s * d


class RayGeometry:
    """Where the rays are: parallel beam (mode 'p') or fan beam (mode 'f')."""

    def __init__(self, mode="p", sid=None, sdd=None, curved=False):
        self.mode, self.sid, self.sdd, self.curved = mode, sid, sdd, curved

    def points(self, theta, rho, n_samples):
        """theta (k,) radians, rho (k, m) detector coordinates -> (k, m, S, 2)"""
        if self.mode == "p":
            return ray_points(theta, rho, n_samples)
        return fan_ray_points(theta, rho, n_samples, self.sid, self.sdd, self.curved)

    def __repr__(self):
        if self.mode == "p":
            return "parallel beam"
        return f"fan beam (sid={self.sid}, sdd={self.sdd}, {'curved' if self.curved else 'flat'} detector)"


def pixel_to_unit(points, height, width):
    """Centred pixel coords (..., 2) -> [0, 1]^2 coords over the full image area + validity mask."""
    u = (points[..., 0] + width / 2.0) / width
    v = (points[..., 1] + height / 2.0) / height
    unit = torch.stack((u, v), dim=-1)
    valid = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
    return unit, valid


def ray_transform(image, angles_deg, n_detectors=None, detector_spacing=1.0, geometry=None, view_chunk=32,
                  detector_shift=0.0, detector_sign=1.0):
    """
    Differentiable reference forward projector (parallel or fan beam, selected by `geometry`, a RayGeometry;
    default parallel). Bilinear sampling every 1 pixel along each ray, summed.
    image: (H, W) or (1, 1, H, W);  angles_deg: (K,)  ->  sinogram (K, M)
    """
    geometry = geometry or RayGeometry("p")
    image = image.reshape(1, 1, *image.shape[-2:]).float()
    H, W = image.shape[-2:]
    device = image.device
    M = n_detectors or num_ray_samples(H, W)
    S = num_ray_samples(H, W)

    angles = torch.as_tensor(angles_deg, dtype=torch.float32, device=device)
    theta_all = torch.deg2rad(angles)
    rho_all = detector_sign * detector_positions(M, device, detector_spacing, detector_shift)

    out = []
    for start in range(0, len(angles), view_chunk):
        theta = theta_all[start:start + view_chunk]
        rho = rho_all[None].expand(len(theta), M)
        pts = geometry.points(theta, rho, S)                              # (k, M, S, 2)
        grid = torch.stack((pts[..., 0] / (W / 2.0), pts[..., 1] / (H / 2.0)), dim=-1)  # [-1, 1]
        vals = F.grid_sample(image.expand(len(theta), -1, -1, -1), grid,
                             mode="bilinear", padding_mode="zeros", align_corners=False)
        out.append(vals.squeeze(1).sum(dim=-1))                           # (k, M)
    return torch.cat(out, dim=0)


def radon_transform(image, angles_deg, n_detectors=None, detector_spacing=1.0, view_chunk=32):
    """Parallel-beam version of `ray_transform`."""
    return ray_transform(image, angles_deg, n_detectors, detector_spacing, RayGeometry("p"), view_chunk)


# --------------------------------------------------------------------------------------
# Filtered back-projection
# --------------------------------------------------------------------------------------
def ramp_filter(sinogram):
    """Ram-Lak filter along the detector axis (last dim), zero padded. sinogram: (..., M) -> (..., M)"""
    M = sinogram.shape[-1]
    n_pad = max(64, 2 ** int(math.ceil(math.log2(2 * M))))
    freqs = torch.fft.fftfreq(n_pad, d=1.0, device=sinogram.device).abs()
    padded = F.pad(sinogram.float(), (0, n_pad - M))
    return torch.fft.ifft(torch.fft.fft(padded, dim=-1) * freqs, dim=-1).real[..., :M]


def fbp(sinogram, angles_deg, output_size, view_chunk=60):
    """
    Parallel-beam FBP with a ramp (Ram-Lak) filter, consistent with `radon_transform`.

    sinogram: (K, M), angles_deg: (K,), output_size: (H, W)  ->  (H, W)
    """
    K, M = sinogram.shape
    H, W = output_size
    device = sinogram.device

    filtered = ramp_filter(sinogram)

    # ---- back-projection ----
    angles = torch.deg2rad(torch.as_tensor(angles_deg, dtype=torch.float32, device=device))
    xs = torch.arange(W, device=device, dtype=torch.float32) - (W - 1) / 2.0
    ys = torch.arange(H, device=device, dtype=torch.float32) - (H - 1) / 2.0
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xx, yy = xx.reshape(1, -1), yy.reshape(1, -1)

    recon = torch.zeros(H * W, device=device)
    for start in range(0, K, view_chunk):
        th = angles[start:start + view_chunk, None]
        t = xx * torch.cos(th) + yy * torch.sin(th) + (M - 1) / 2.0   # fractional detector index
        i0 = t.floor()
        w = t - i0
        i0 = i0.long()
        q = filtered[start:start + view_chunk]

        def sample(idx):
            ok = (idx >= 0) & (idx < M)
            return torch.gather(q, 1, idx.clamp(0, M - 1)) * ok

        recon += ((1 - w) * sample(i0) + w * sample(i0 + 1)).sum(dim=0)

    return (recon * math.pi / K).reshape(H, W)