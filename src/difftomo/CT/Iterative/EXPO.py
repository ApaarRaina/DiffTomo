import math

import torch
import torch.nn.functional as F
from tqdm import tqdm

from . import utils as U
from .utils import GAIN_INITS, FILTER_TYPES, INTERP_METHODS

VALID_REG_TYPES = ("kernel", "tv", "tgv")


class ADMMGainFBP:
    """
    Gain-optimised FBP on a dense (reprojected) sinogram.

    DENSE SINOGRAM
        y_int = A_dense x0      x0 = plain FBP of the sparse sinogram
                                (or view-axis interpolation of y_sparse,
                                 see interp_method)

    GAIN OPTIMISATION (dense grid, DENSE projector)
        y_d = (y_int + R) * exp(w_s)
        x   = A_dense^T F^-1 { |w| exp(w_f) F{ y_d } }
        min: 0.5*lambda_D*||A_sparse x - y_sparse||^2 + lambda_R*Reg(x)
             + 0.5*lambda_res*||R||^2

    Data consistency uses the ORIGINAL sparse sinogram and the SPARSE
    projector.

    interp_method:
        "reproject" (default): dense forward projection of the plain sparse FBP
        others                 : fourier, fourier_flip, linear, none, callable

    REGULARISERS: kernel | tv | tgv  (see utils.py)
    """

    def __init__(
        self,
        projector,                    # SPARSE projector (data consistency)
        projector_dense=None,         # DENSE projector
        image_size=(400, 400),

        # Dense sinogram construction
        interp_method="reproject",
        interp_kwargs=None,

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

        # FBP
        filter_type="shepp-logan",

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
        if not isinstance(reg_type, str) or reg_type.lower() not in VALID_REG_TYPES:
            raise ValueError(f"reg_type must be one of {VALID_REG_TYPES}.")
        reg_type = reg_type.lower()
        if (
            not callable(interp_method)
            and interp_method != "reproject"
            and interp_method not in INTERP_METHODS
        ):
            raise ValueError(
                f"interp_method must be 'reproject', one of {INTERP_METHODS}, "
                f"or a callable."
            )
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
        self.tgv_w = None

        self.filter_type = filter_type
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

        # ==================================================
        # RESULTS
        # ==================================================

        self.reconstruction = None
        self.sparse_fbp_reconstruction = None
        self.interp_reconstruction = None
        self.gain_only_reconstruction = None

    # ======================================================
    # INITIALISATION / OPTIMISER
    # ======================================================

    def _init_gains(self):

        s, f, r = self.log_sinogram_gain, self.log_filter_gain, self.residual

        with torch.no_grad():

            r.zero_()

            if self.gain_init == "zeros":
                s.zero_()
                f.zero_()
                return

            gen = torch.Generator(device=self.device)

            if self.gain_init_seed is not None:
                gen.manual_seed(int(self.gain_init_seed))
            else:
                gen.seed()

            rng = self.gain_init_range

            for p in (s, f):
                u = torch.rand(
                    p.shape, device=self.device, dtype=p.dtype, generator=gen
                )
                p.copy_((2.0 * u - 1.0) * rng)

            if self.center_sinogram_gain:
                s.sub_(s.mean())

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

    def modified_fbp(self, sinogram, log_sinogram_gain, log_filter_gain,
                     projector=None):
        """sinogram: (B,1,V,D) -> image. Defaults to the DENSE projector.

        V is read from the sinogram, so the same routine serves the sparse
        and the dense FBP.
        """

        proj = self.projector_dense if projector is None else projector

        B = sinogram.shape[0]
        image_shape = (B, 1, *self.image_size)

        n = self.D
        pad_len = self.pad_len
        F_bins = self.F_bins
        V = sinogram.shape[-2]

        dtype = sinogram.dtype
        dev = sinogram.device

        scale = torch.tensor(torch.pi / V, device=dev, dtype=dtype)

        if sinogram.shape[-2:] != (V, n):
            raise ValueError("Sinogram has wrong dimensions.")

        if log_sinogram_gain.shape[-2:] != (V, n):
            raise ValueError("Invalid sinogram gain dimensions.")

        # Sinogram gain
        sino = sinogram * torch.exp(log_sinogram_gain.to(dev, dtype))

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

        return self.modified_fbp(
            sinogram_sparse, zs, zf, projector=self.projector
        )

    def build_dense_sinogram(self, sinogram_sparse, sparse_image=None):
        """Dense sinogram = dense forward projection of the sparse FBP image.

        Falls back to view-axis interpolation for the other methods.
        """

        if self.interp_method == "reproject":
            with torch.no_grad():
                if sparse_image is None:
                    sparse_image = self.sparse_fbp(sinogram_sparse)
                return self.projector_dense.forward(sparse_image).detach()

        return U.interpolate_sinogram(
            sinogram_sparse, self.V, self.interp_method,
            **self.interp_kwargs
        )

    # ======================================================
    # REGULARISER
    # ======================================================

    def regulariser(self, image):

        if self.reg_type == "kernel":
            return U.kernel_regulariser(
                image, self.reg_kernels,
                self.reg_energy, self.reg_reduce,
                self.reg_tau, self.reg_eps
            )

        if self.reg_type == "tv":
            return U.tv_regulariser(image, self.tv_eps)

        return U.tgv_regulariser(
            image, self.tgv_w,
            self.tgv_alpha1, self.tgv_alpha0, self.tgv_eps
        )

    # ======================================================
    # OPTIMISATION
    # ======================================================

    def optimise_gains(self, optimizer, sinogram_sparse, sino_base):
        """One step on (gain, filter gain, residual)."""

        optimizer.zero_grad(set_to_none=True)

        reconstruction = self.modified_fbp(
            sino_base + self.residual,
            self.log_sinogram_gain, self.log_filter_gain
        )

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
        optimizer.step()

        if self.center_sinogram_gain:
            with torch.no_grad():
                self.log_sinogram_gain.sub_(self.log_sinogram_gain.mean())

        return loss.item(), data_loss.item(), reg_loss.item()

    def _run(self, sinogram, sino_base, init_image):
        """Run the gain optimisation. init_image seeds TGV's auxiliary w."""

        if self.reg_type == "tgv":

            self.tgv_w = torch.nn.Parameter(
                torch.zeros(
                    sinogram.shape[0], 2, *self.image_size,
                    device=self.device
                )
            )

            with torch.no_grad():
                self.tgv_w.copy_(U.grad(init_image))

        else:
            self.tgv_w = None

        optimizer = self._build_gain_optimizer()

        iterator = range(self.iterations)

        if self.verbose:
            iterator = tqdm(iterator, desc=f"Gain FBP ({self.reg_type})")

        for iteration in iterator:

            total_loss, data_loss, reg_loss = self.optimise_gains(
                optimizer, sinogram, sino_base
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

    # ======================================================
    # RECONSTRUCTION
    # ======================================================

    def reconstruct(self, sinogram, return_intermediates=False):

        sinogram = U.prepare_sinogram(
            sinogram, self.V_sparse, self.D, self.device
        )

        self._init_gains()

        # Plain sparse FBP (unclipped)
        with torch.no_grad():
            self.sparse_fbp_reconstruction = self.sparse_fbp(sinogram).detach()

        # Dense sinogram
        sino_interp = self.build_dense_sinogram(
            sinogram, self.sparse_fbp_reconstruction
        )

        zeros_s = torch.zeros_like(self.log_sinogram_gain)
        zeros_f = torch.zeros_like(self.log_filter_gain)

        # Initial dense image: plain FBP of the dense sinogram
        with torch.no_grad():
            self.interp_reconstruction = self.modified_fbp(
                sino_interp, zeros_s, zeros_f
            ).detach()

        # Gain optimisation on the dense grid
        self._run(sinogram, sino_interp, self.interp_reconstruction)

        with torch.no_grad():

            # Full: dense sinogram + residual + gains
            self.reconstruction = self.modified_fbp(
                sino_interp + self.residual,
                self.log_sinogram_gain, self.log_filter_gain
            ).detach()

            # Gain only: residual dropped
            self.gain_only_reconstruction = self.modified_fbp(
                sino_interp,
                self.log_sinogram_gain, self.log_filter_gain
            ).detach()

        if return_intermediates:

            return {
                "sparse_fbp_reconstruction": self.sparse_fbp_reconstruction,
                "interp_reconstruction": self.interp_reconstruction,
                "gain_only_reconstruction": self.gain_only_reconstruction,
                "gain_reconstruction": self.reconstruction,
            }

        return self.reconstruction