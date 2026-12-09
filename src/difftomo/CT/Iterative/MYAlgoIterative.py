import math

import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import utils as U
from .utils import REG_TYPES, GAIN_INITS, FILTER_TYPES, INTERP_METHODS


class ADMMGainFBP:
    """
    Gain-optimised FBP on a dense sinogram with a learnable residual.

        y_int  = Dense(y_sparse)                     (fixed, dense views,
                                                      range-matched to y_sparse)
        y_d    = (y_int + R) * exp(w_s)              R: (Vd, D) residual
        x'     = A_dense^T F^-1 { |w| exp(w_f) F{ y_d } }

        min: 0.5*lambda_D*||A_sparse x' - y_sparse||^2
             + lambda_R*Reg(x') + 0.5*lambda_res*||R||^2

    The dense sinogram y_int is built by interp_method:
        "reproject" (default): plain FBP of y_sparse (sparse projector),
                               forward-projected with the DENSE projector.
        others                 : interpolation along the view axis
                               (fourier, fourier_flip, linear, none, callable).

    Data consistency uses the ORIGINAL sparse sinogram and sparse projector.

    w_s : (Vd, D)       log sinogram gain
    w_f : (Vd, F_bins)  log filter gain
    R   : (Vd, D)       additive residual on the dense sinogram

    REGULARISERS: kernel | tv | tgv | nlm | bm3d  (see utils.py)
    OPTIONAL POST-DENOISING (outside the objective): NLM, BM3D.
    """

    def __init__(
        self,
        projector,                    # SPARSE projector (data consistency)
        projector_dense=None,         # DENSE projector (dense FBP)
        image_size=(400, 400),

        # Dense sinogram construction
        interp_method="reproject",    # "reproject" | "fourier" | "fourier_flip" | "linear" | "none" | callable
        interp_kwargs=None,
        interp_range="clip",          # "clip" | "rescale" | None

        # Gain optimisation
        iterations=100,
        lr_gain=1e-4,
        lr_gain_s=None,
        lr_gain_f=None,
        lr_residual=None,

        # Objective weights
        lambda_D=1.0,
        lambda_R=1.0,
        lambda_res=0.0,

        # Identifiability
        center_sinogram_gain=True,

        # Gain initialisation
        gain_init="zeros",
        gain_init_range=1.0,
        gain_init_seed=None,

        # Regulariser selection
        reg_type="kernel",

        # Kernel regulariser
        reg_kernel_size=31,
        reg_line_width=1.5,
        reg_length_sigma=None,
        reg_line_angles=(0.0, 60.0, 120.0),
        reg_x_arms=((45.0, 135.0), (22.5, 112.5)),
        reg_energy="l1",
        reg_reduce="mean",
        reg_tau=None,
        reg_eps=1e-8,

        # TV
        tv_eps=1e-6,

        # TGV
        tgv_alpha1=1.0,
        tgv_alpha0=2.0,
        tgv_eps=1e-6,
        lr_tgv=None,

        # RED-style priors
        red_refresh=1,

        # NLM post-denoising
        nlm_post=False,
        nlm_patch_radius=2,
        nlm_search_radius=5,
        nlm_h=None,
        nlm_h_scale=0.1,
        nlm_passes=1,

        # BM3D post-denoising
        bm3d_post=False,
        bm3d_sigma=None,
        bm3d_sigma_scale=0.1,

        # FBP
        filter_type="shepp-logan",

        # Constraints
        positivity=False,

        verbose=True
    ):

        # ==================================================
        # VALIDATION
        # ==================================================

        if iterations < 1:
            raise ValueError("iterations must be positive.")
        for name, v in (("lr_gain", lr_gain),
                        ("lr_gain_s", lr_gain_s),
                        ("lr_gain_f", lr_gain_f),
                        ("lr_residual", lr_residual),
                        ("lr_tgv", lr_tgv)):
            if v is not None and v <= 0:
                raise ValueError(f"{name} must be positive.")
        if lambda_D < 0 or lambda_R < 0 or lambda_res < 0:
            raise ValueError("lambda_D, lambda_R, lambda_res must be nonnegative.")
        if gain_init not in GAIN_INITS:
            raise ValueError(f"gain_init must be one of {GAIN_INITS}.")
        if gain_init_range < 0:
            raise ValueError("gain_init_range must be nonnegative.")
        if not isinstance(reg_type, str) or reg_type.lower() not in REG_TYPES:
            raise ValueError(f"reg_type must be one of {REG_TYPES}.")
        reg_type = reg_type.lower()
        if (reg_type == "bm3d" or bm3d_post) and not U.bm3d_available():
            raise ImportError("BM3D requires: pip install bm3d")
        if (
            not callable(interp_method)
            and interp_method != "reproject"
            and interp_method not in INTERP_METHODS
        ):
            raise ValueError(
                f"interp_method must be 'reproject', one of {INTERP_METHODS}, "
                f"or a callable."
            )
        if interp_range not in U.INTERP_RANGES:
            raise ValueError(f"interp_range must be one of {U.INTERP_RANGES}.")
        if reg_kernel_size < 3 or reg_kernel_size % 2 == 0:
            raise ValueError("reg_kernel_size must be an odd integer >= 3.")
        if reg_line_width <= 0:
            raise ValueError("reg_line_width must be positive.")
        if reg_length_sigma is not None and reg_length_sigma <= 0:
            raise ValueError("reg_length_sigma must be positive.")
        if len(reg_line_angles) + len(reg_x_arms) < 1:
            raise ValueError("At least one line or X kernel is required.")
        for arms in reg_x_arms:
            if len(arms) != 2:
                raise ValueError("Each entry of reg_x_arms must be a pair.")
        if reg_energy not in ("l1", "l2"):
            raise ValueError("reg_energy must be l1 or l2.")
        if reg_reduce not in ("mean", "sum", "max"):
            raise ValueError("reg_reduce must be mean, sum or max.")
        if reg_tau is not None and reg_tau <= 0:
            raise ValueError("reg_tau must be positive.")
        if reg_eps <= 0 or tv_eps <= 0 or tgv_eps <= 0:
            raise ValueError("eps values must be positive.")
        if tgv_alpha1 < 0 or tgv_alpha0 < 0:
            raise ValueError("TGV alphas must be nonnegative.")
        if red_refresh < 1:
            raise ValueError("red_refresh must be >= 1.")
        if nlm_patch_radius < 0 or nlm_search_radius < 1:
            raise ValueError("Invalid NLM patch or search radius.")
        if nlm_h is not None and nlm_h <= 0:
            raise ValueError("nlm_h must be positive.")
        if nlm_h_scale <= 0 or nlm_passes < 1:
            raise ValueError("Invalid NLM scale or passes.")
        if bm3d_sigma is not None and bm3d_sigma <= 0:
            raise ValueError("bm3d_sigma must be positive.")
        if bm3d_sigma_scale <= 0:
            raise ValueError("bm3d_sigma_scale must be positive.")
        if filter_type not in FILTER_TYPES:
            raise ValueError(f"filter_type must be one of {FILTER_TYPES}.")

        # ==================================================
        # PROJECTORS
        # ==================================================

        self.projector = projector                       # sparse
        self.projector_dense = (
            projector if projector_dense is None else projector_dense
        )
        self.device = torch.device(projector.device)

        for p in (self.projector, self.projector_dense):
            if p.type != "line":
                raise ValueError(f"Unknown projector type: {p.type}")

        self.V_sparse = projector.projections
        self.V = self.projector_dense.projections        # dense view count
        self.D = projector.detectors

        if self.projector_dense.detectors != self.D:
            raise ValueError(
                "Sparse and dense projectors must share detector count."
            )
        if self.V < self.V_sparse:
            raise ValueError(
                "Dense projector must have >= views than the sparse one."
            )
        if self.V % self.V_sparse != 0 and verbose:
            print(
                "Warning: dense views are not an integer multiple of sparse "
                "views; the dense grid will not contain the sparse "
                "views exactly."
            )

        # ==================================================
        # CONFIGURATION
        # ==================================================

        self.interp_method = interp_method
        self.interp_kwargs = {} if interp_kwargs is None else dict(interp_kwargs)
        self.interp_range = interp_range

        self.image_size = tuple(image_size)

        self.iterations = int(iterations)

        self.lr_gain = float(lr_gain)
        self.lr_gain_s = self.lr_gain if lr_gain_s is None else float(lr_gain_s)
        self.lr_gain_f = self.lr_gain if lr_gain_f is None else float(lr_gain_f)
        self.lr_residual = (
            self.lr_gain if lr_residual is None else float(lr_residual)
        )

        self.lambda_D = float(lambda_D)
        self.lambda_R = float(lambda_R)
        self.lambda_res = float(lambda_res)

        self.center_sinogram_gain = center_sinogram_gain

        self.gain_init = gain_init
        self.gain_init_range = float(gain_init_range)
        self.gain_init_seed = gain_init_seed

        self.reg_type = reg_type

        self.reg_energy = reg_energy
        self.reg_reduce = reg_reduce
        self.reg_tau = reg_tau
        self.reg_eps = float(reg_eps)

        self.reg_kernels, self.reg_kernel_names = U.build_reg_kernels(
            line_angles=tuple(float(a) for a in reg_line_angles),
            x_arms=tuple((float(a), float(b)) for a, b in reg_x_arms),
            kernel_size=int(reg_kernel_size),
            line_width=float(reg_line_width),
            length_sigma=reg_length_sigma,
            device=self.device
        )

        self.tv_eps = float(tv_eps)

        self.tgv_alpha1 = float(tgv_alpha1)
        self.tgv_alpha0 = float(tgv_alpha0)
        self.tgv_eps = float(tgv_eps)
        self.lr_tgv = self.lr_gain if lr_tgv is None else float(lr_tgv)

        self.red_refresh = int(red_refresh)

        self.tgv_w = None
        self._red_cache = {}
        self._gain_step = 0

        self.nlm_post = bool(nlm_post)
        self.nlm_patch_radius = int(nlm_patch_radius)
        self.nlm_search_radius = int(nlm_search_radius)
        self.nlm_h = nlm_h
        self.nlm_h_scale = float(nlm_h_scale)
        self.nlm_passes = int(nlm_passes)

        self.bm3d_post = bool(bm3d_post)
        self.bm3d_sigma = bm3d_sigma
        self.bm3d_sigma_scale = float(bm3d_sigma_scale)

        self.filter_type = filter_type
        self.positivity = positivity
        self.verbose = verbose

        # ==================================================
        # FFT CONFIGURATION (detector axis)
        # ==================================================

        self.pad_len = max(64, 2 ** math.ceil(math.log2(2 * self.D)))
        self.F_bins = self.pad_len // 2 + 1

        # ==================================================
        # LEARNABLE TENSORS (dense grid)
        # ==================================================

        self.log_sinogram_gain = torch.nn.Parameter(
            torch.zeros(1, 1, self.V, self.D, device=self.device)
        )

        self.log_filter_gain = torch.nn.Parameter(
            torch.zeros(1, 1, self.V, self.F_bins, device=self.device)
        )

        self.residual = torch.nn.Parameter(
            torch.zeros(1, 1, self.V, self.D, device=self.device)
        )

        self._init_gains()

        self.gain_optimizer = self._build_gain_optimizer()

        # ==================================================
        # RESULTS
        # ==================================================

        self.reconstruction = None
        self.interp_reconstruction = None
        self.gain_only_reconstruction = None
        self.nlm_reconstruction = None
        self.bm3d_reconstruction = None

    # ======================================================
    # INITIALISATION / OPTIMISER
    # ======================================================

    def _init_gains(self):

        with torch.no_grad():

            self.residual.zero_()

            if self.gain_init == "zeros":
                self.log_sinogram_gain.zero_()
                self.log_filter_gain.zero_()
                return

            gen = torch.Generator(device=self.device)

            if self.gain_init_seed is not None:
                gen.manual_seed(int(self.gain_init_seed))
            else:
                gen.seed()

            r = self.gain_init_range

            for p in (self.log_sinogram_gain, self.log_filter_gain):
                u = torch.rand(
                    p.shape, device=self.device, dtype=p.dtype, generator=gen
                )
                p.copy_((2.0 * u - 1.0) * r)

            if self.center_sinogram_gain:
                self.log_sinogram_gain.sub_(self.log_sinogram_gain.mean())

    def _build_gain_optimizer(self):

        groups = [
            {"params": [self.log_sinogram_gain], "lr": self.lr_gain_s},
            {"params": [self.log_filter_gain], "lr": self.lr_gain_f},
            {"params": [self.residual], "lr": self.lr_residual},
        ]

        if self.reg_type == "tgv" and self.tgv_w is not None:
            groups.append({"params": [self.tgv_w], "lr": self.lr_tgv})

        return torch.optim.AdamW(groups)

    # ======================================================
    # MODIFIED FBP (projector-agnostic; defaults to DENSE grid)
    # ======================================================

    def modified_fbp(self, sinogram_dense, log_sinogram_gain, log_filter_gain,
                     projector=None):
        """sinogram: (B,1,V,D) -> image. Defaults to the DENSE projector.

        The number of views V is read from the sinogram, so the same routine
        serves both the sparse FBP (projector=self.projector) and the dense
        gain-optimised FBP.
        """

        proj = self.projector_dense if projector is None else projector

        B = sinogram_dense.shape[0]
        image_shape = (B, 1, *self.image_size)

        n = self.D
        pad_len = self.pad_len
        F_bins = self.F_bins
        V = sinogram_dense.shape[-2]

        dtype = sinogram_dense.dtype
        dev = sinogram_dense.device

        scale = torch.tensor(torch.pi / V, device=dev, dtype=dtype)

        if sinogram_dense.shape[-2:] != (V, n):
            raise ValueError("Sinogram has wrong dimensions.")

        if log_sinogram_gain.shape[-2:] != (V, n):
            raise ValueError("Invalid sinogram gain dimensions.")

        # Sinogram gain
        sino = sinogram_dense * torch.exp(log_sinogram_gain.to(dev, dtype))

        # Fan-beam pre-weighting
        if proj.pre_weighting:

            D_source = proj.distance

            t = (
                torch.arange(n, device=dev, dtype=dtype) - (n - 1) / 2
            ) * proj.detector_spacing

            preweight = D_source / torch.sqrt(D_source**2 + t**2)

            sino = sino * preweight[None, None, None, :]

        # Filter with gain
        filt = U.build_fbp_filter(
            proj, pad_len, self.filter_type, dev, dtype
        )

        if log_filter_gain.shape[-2:] != (V, F_bins):
            raise ValueError("Invalid filter gain dimensions.")

        modified_filter = (
            filt[None, None, None, :]
            * torch.exp(log_filter_gain.to(dev, dtype))
        )

        # FFT filtering along detectors
        sino_padded = F.pad(sino, (0, pad_len - n))

        F_Rf = torch.fft.rfft(sino_padded, dim=3)

        Rf_filtered = torch.fft.irfft(
            F_Rf * modified_filter, n=pad_len, dim=3
        )[:, :, :, :n].contiguous()

        # Backprojection
        reconstruction = proj.backward(Rf_filtered, image_shape=image_shape)

        return reconstruction * scale

    # ======================================================
    # DENSE SINOGRAM CONSTRUCTION
    # ======================================================

    def sparse_fbp(self, sinogram_sparse):
        """Plain FBP (no gains) of the sparse sinogram, SPARSE projector."""

        zs = torch.zeros(
            1, 1, self.V_sparse, self.D,
            device=self.device, dtype=sinogram_sparse.dtype
        )
        zf = torch.zeros(
            1, 1, self.V_sparse, self.F_bins,
            device=self.device, dtype=sinogram_sparse.dtype
        )

        img = self.modified_fbp(
            sinogram_sparse, zs, zf, projector=self.projector
        )

        return self._postprocess(img)

    def _match_range(self, dense, sparse):
        """Match the dense sinogram's range to the sparse sinogram's."""

        if self.interp_range == "clip":
            return torch.clamp(dense, sparse.min(), sparse.max())

        if self.interp_range == "rescale":
            d0, d1 = dense.min(), dense.max()
            s0, s1 = sparse.min(), sparse.max()
            return (dense - d0) / (d1 - d0).clamp_min(1e-12) * (s1 - s0) + s0

        return dense

    def build_dense_sinogram(self, sinogram_sparse):
        """Dense sinogram = dense forward projection of the sparse FBP.

        Falls back to view-axis interpolation for the other methods.
        """

        if self.interp_method == "reproject":
            with torch.no_grad():
                x_sparse = self.sparse_fbp(sinogram_sparse)
                dense = self.projector_dense.forward(x_sparse)
                return self._match_range(dense, sinogram_sparse).detach()

        return U.interpolate_sinogram(
            sinogram_sparse, self.V, self.interp_method,
            match_range=self.interp_range, **self.interp_kwargs
        )

    # ======================================================
    # REGULARISERS
    # ======================================================

    def denoiser_regulariser(self, image, kind):

        cached = self._red_cache.get(kind)

        if (
            cached is None
            or cached.shape != image.shape
            or self._gain_step % self.red_refresh == 0
        ):

            x = image.detach()

            if kind == "nlm":
                h = (
                    self.nlm_h if self.nlm_h is not None
                    else self.nlm_h_scale * x.std().item()
                )
                cached = U.nlm_denoise(
                    x, max(h, 1e-8),
                    self.nlm_patch_radius,
                    self.nlm_search_radius,
                    self.nlm_passes,
                    self.positivity
                )
            else:
                sigma = (
                    self.bm3d_sigma if self.bm3d_sigma is not None
                    else self.bm3d_sigma_scale * x.std().item()
                )
                cached = U.bm3d_denoise(
                    x, max(sigma, 1e-8), self.positivity
                )

            self._red_cache[kind] = cached

        return 0.5 * F.mse_loss(image, cached)

    def regulariser(self, image):

        if self.reg_type == "kernel":
            return U.kernel_regulariser(
                image, self.reg_kernels,
                self.reg_energy, self.reg_reduce,
                self.reg_tau, self.reg_eps
            )

        if self.reg_type == "tv":
            return U.tv_regulariser(image, self.tv_eps)

        if self.reg_type == "tgv":
            return U.tgv_regulariser(
                image, self.tgv_w,
                self.tgv_alpha1, self.tgv_alpha0, self.tgv_eps
            )

        return self.denoiser_regulariser(image, self.reg_type)

    # ======================================================
    # OPTIMISATION STEP
    # ======================================================

    def optimise_gains(self, sinogram_sparse, sino_interp):

        self.gain_optimizer.zero_grad(set_to_none=True)

        # Dense sinogram + residual; the sinogram gain is applied inside
        # modified_fbp on this sum.
        sino_dense = sino_interp + self.residual

        reconstruction = self.modified_fbp(
            sino_dense, self.log_sinogram_gain, self.log_filter_gain
        )

        if self.positivity:
            reconstruction = torch.clamp(reconstruction, min=0.0)

        # Data consistency: ORIGINAL sparse sinogram, SPARSE projector
        predicted = self.projector.forward(reconstruction)

        if predicted.shape != sinogram_sparse.shape:
            raise ValueError(
                f"Forward projection shape {tuple(predicted.shape)} "
                f"does not match sparse sinogram "
                f"{tuple(sinogram_sparse.shape)}."
            )

        data_loss = F.mse_loss(predicted, sinogram_sparse)

        reg_loss = self.regulariser(reconstruction)

        loss = 0.5 * self.lambda_D * data_loss + self.lambda_R * reg_loss

        if self.lambda_res > 0:
            loss = loss + 0.5 * self.lambda_res * (self.residual ** 2).mean()

        loss.backward()

        self.gain_optimizer.step()

        self._gain_step += 1

        if self.center_sinogram_gain:
            with torch.no_grad():
                self.log_sinogram_gain.sub_(self.log_sinogram_gain.mean())

        return loss.item(), data_loss.item(), reg_loss.item()

    # ======================================================
    # RECONSTRUCTION
    # ======================================================

    def _postprocess(self, img):
        return torch.clamp(img, min=0.0) if self.positivity else img

    def reconstruct(self, sinogram, return_intermediates=False):

        sinogram = U.prepare_sinogram(
            sinogram, self.V_sparse, self.D, self.device
        )

        # Reset state
        self._init_gains()
        self._gain_step = 0
        self._red_cache = {}

        # Dense sinogram (fixed, range-matched to the sparse one):
        # reprojection of the sparse FBP, or interpolation.
        sino_interp = self.build_dense_sinogram(sinogram)

        zeros_s = torch.zeros_like(self.log_sinogram_gain)
        zeros_f = torch.zeros_like(self.log_filter_gain)

        # Initial image: plain FBP of the dense sinogram
        # (no gains, no residual)
        with torch.no_grad():
            self.interp_reconstruction = self._postprocess(
                self.modified_fbp(sino_interp, zeros_s, zeros_f)
            ).detach()

        if self.reg_type == "tgv":

            self.tgv_w = torch.nn.Parameter(
                torch.zeros(
                    sinogram.shape[0], 2, *self.image_size,
                    device=self.device
                )
            )

            # Initialise w with the gradient of the dense FBP
            with torch.no_grad():
                self.tgv_w.copy_(U.grad(self.interp_reconstruction))

        else:
            self.tgv_w = None

        self.gain_optimizer = self._build_gain_optimizer()

        # Optimisation
        iterator = range(self.iterations)

        if self.verbose:
            iterator = tqdm(
                iterator,
                desc=f"Gain-Optimised FBP ({self.reg_type})"
            )

        for iteration in iterator:

            total_loss, data_loss, reg_loss = self.optimise_gains(
                sinogram, sino_interp
            )

            if self.verbose and (
                iteration % 10 == 0 or iteration == self.iterations - 1
            ):
                message = (
                    f"Iter {iteration + 1:03d}/{self.iterations} | "
                    f"Total: {total_loss:.6f} | "
                    f"Data: {data_loss:.6f} | "
                    f"Reg ({self.reg_type}): {reg_loss:.6f}"
                )

                if hasattr(iterator, "write"):
                    iterator.write(message)
                else:
                    print(message)

        with torch.no_grad():

            # Full: dense sinogram + residual + gains
            self.reconstruction = self._postprocess(
                self.modified_fbp(
                    sino_interp + self.residual,
                    self.log_sinogram_gain, self.log_filter_gain
                )
            ).detach()

            # Gain only: optimised gains on the dense sinogram,
            # residual dropped
            self.gain_only_reconstruction = self._postprocess(
                self.modified_fbp(
                    sino_interp,
                    self.log_sinogram_gain, self.log_filter_gain
                )
            ).detach()

        # Optional post-denoising
        self.nlm_reconstruction = None
        self.bm3d_reconstruction = None

        if self.nlm_post:

            h = (
                self.nlm_h if self.nlm_h is not None
                else self.nlm_h_scale * self.reconstruction.std().item()
            )

            self.nlm_reconstruction = U.nlm_denoise(
                self.reconstruction, max(h, 1e-8),
                self.nlm_patch_radius, self.nlm_search_radius,
                self.nlm_passes, self.positivity
            )

        if self.bm3d_post:

            sigma = (
                self.bm3d_sigma if self.bm3d_sigma is not None
                else self.bm3d_sigma_scale * self.reconstruction.std().item()
            )

            self.bm3d_reconstruction = U.bm3d_denoise(
                self.reconstruction, max(sigma, 1e-8), self.positivity
            )

        if return_intermediates:

            return {
                "interp_reconstruction": self.interp_reconstruction,
                "gain_only_reconstruction": self.gain_only_reconstruction,
                "gain_reconstruction": self.reconstruction,
                "nlm_reconstruction": self.nlm_reconstruction,
                "bm3d_reconstruction": self.bm3d_reconstruction
            }

        return self.reconstruction