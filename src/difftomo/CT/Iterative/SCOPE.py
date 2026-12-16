import math

import torch
import torch.nn.functional as F
from tqdm import tqdm
import warnings

from difftomo.CT.Models import MLPSCOPE
from .utils import (
    RayGeometry,
    detector_positions,
    num_ray_samples,
    pixel_to_unit,
    fbp,
    ray_transform,
)


class SCOPE:
    """
    Self-supervised COordinate Projection nEtwork for sparse-view CT
    (Wu et al., "Self-Supervised Coordinate Projection Network for Sparse-View CT", arXiv:2209.05483)

    1. Learn an implicit function f_theta(x, y) -> intensity (hash encoding + MLP) by matching
       its ray sums to the acquired sparse-view sinogram (L1 loss, Eq. 3-5).
    2. Re-projection: use the trained network to synthesise a dense-view sinogram, swap the
       acquired views back in (projection swapping), and run FBP on it.

    Works with parallel beam (projector.mode == 'p') and fan beam (projector.mode == 'f').

    projector : optional projector used for the final FBP (can also be given to reconstruct /
                check_geometry). It must be configured for the *dense* sinogram: projections = number of
                re-projection views and detector_bins = number of detector bins of the acquired sinogram.
    convention : "siddon" (default) = the exact ray geometry of your Siddon CUDA kernel, derived from
                projector.mode / distance / coverage / detector_spacing (nothing to tune);
                "custom" = use angle_sign / angle_offset / detector_sign / detector_shift / fan_geometry
                below (also set automatically by `check_geometry` if the siddon geometry does not match).
    angle_sign / angle_offset (degrees) / detector_sign / detector_shift (bins) : custom conventions;
                view angle used by SCOPE = angle_sign * angle + angle_offset.
    fan_geometry : custom fan beam: dict(sid=source-to-centre, sdd=source-to-detector, curved=False).
    """

    def __init__(self, projector=None, device="cuda", hidden_dim=64, num_layers=3, n_levels=8,
                 n_features=8, log2_hashmap_size=19, base_resolution=2, per_level_scale=2.0,
                 convention="siddon", angle_sign=1.0, angle_offset=0.0, detector_sign=1.0,
                 detector_shift=0.0, fan_geometry=None):
        self.projector = projector
        self.device = device
        self.convention = convention
        self.angle_sign = float(angle_sign)
        self.angle_offset = float(angle_offset)
        self.detector_sign = float(detector_sign)
        self.detector_shift = float(detector_shift)
        self.fan_geometry = fan_geometry
        self.net_kwargs = dict(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            n_levels=n_levels,
            n_features=n_features,
            log2_hashmap_size=log2_hashmap_size,
            base_resolution=base_resolution,
            per_level_scale=per_level_scale,
        )

    # ------------------------------------------------------------------ geometry
    def get_projector(self, projector=None):
        """The projector passed in (else the one given to __init__), validated through projector.mode."""
        p = projector if projector is not None else self.projector
        if p is None:
            return None
        mode = getattr(p, "mode", None)
        if mode not in ("p", "f"):
            raise ValueError(f"Unknown projector.mode {mode!r}, expected 'p' (parallel) or 'f' (fan beam)")
        return p

    def geometry(self, projector=None):
        """(detector_spacing, angular coverage in degrees), taken from the projector if given."""
        p = self.get_projector(projector)
        if p is None:
            return 1.0, 180.0
        return float(p.detector_spacing), math.degrees(float(p.coverage))

    def explicit_fan_geometry(self, p):
        """RayGeometry from fan_geometry / explicit sid-sdd attributes of the projector, else None."""
        g = dict(self.fan_geometry or {})

        def first(*names):
            for n in names:
                if getattr(p, n, None) is not None:
                    return float(getattr(p, n))
            return None

        sid = g.get("sid") or first("sid", "source_distance", "source_to_center", "source_to_origin",
                                    "source_to_isocenter")
        sdd = g.get("sdd") or first("sdd", "source_detector_distance", "source_to_detector",
                                    "source_to_detector_distance")
        curved = g["curved"] if "curved" in g else str(getattr(p, "detector_type", "flat")).lower() in ("curved", "arc", "equiangular")
        if sid is None or sdd is None:
            return None
        return RayGeometry("f", sid=float(sid), sdd=float(sdd), curved=bool(curved))

    def fan_candidates(self, p):
        """
        Possible fan geometries. If sid/sdd are known there is exactly one. Otherwise (a projector with a
        single `distance`, flat detector) the usual readings of that distance D are tried:
          (sid=D,   sdd=D )  detector through the rotation centre (spacing measured at the isocentre)
          (sid=D/2, sdd=D )  D = source-detector distance, centre halfway
          (sid=D,   sdd=2D)  detector as far behind the centre as the source is in front
        """
        known = self.explicit_fan_geometry(p)
        if known is not None:
            return [known]
        D = float(p.distance)
        return [RayGeometry("f", sid=D, sdd=D), RayGeometry("f", sid=D / 2, sdd=D), RayGeometry("f", sid=D, sdd=2 * D)]

    def ray_geometry(self, projector=None):
        """RayGeometry (parallel / fan) matching the projector."""
        p = self.get_projector(projector)
        if p is None or p.mode == "p":
            return RayGeometry("p")

        known = self.explicit_fan_geometry(p)
        if known is None:
            raise ValueError("The fan-beam distances are ambiguous (the projector only has `distance`). Run "
                             "scope.check_geometry(phantom, projector) first - it finds them and the angle "
                             "conventions - or pass SCOPE(..., fan_geometry=dict(sid=..., sdd=..., curved=False)).")
        return known

    def settings(self, projector=None):
        """
        Effective ray conventions for this projector.

        "siddon" - derived from your CUDA kernel (image coords: first axis = rows, second = columns, so
        everything is mirrored relative to SCOPE's x = column, y = row; detector bin j sits at
        u = spacing * (j - M/2), i.e. half a bin off-centre):
          parallel: angle_sign = -1;  fan: angle_sign = +1, source at distance D, detector line D behind
                    the centre (sid = D, sdd = 2D, flat), D = projector.distance
        """
        p = self.get_projector(projector)
        if p is not None and self.convention == "siddon":
            if p.mode == "p":
                return dict(angle_sign=-1.0, angle_offset=0.0, detector_sign=1.0, detector_shift=-0.5,
                            geom=RayGeometry("p"))
            D = float(p.distance)
            return dict(angle_sign=1.0, angle_offset=0.0, detector_sign=1.0, detector_shift=-0.5,
                        geom=RayGeometry("f", sid=D, sdd=2.0 * D))
        return dict(angle_sign=self.angle_sign, angle_offset=self.angle_offset, detector_sign=self.detector_sign,
                    detector_shift=self.detector_shift, geom=self.ray_geometry(p))

    @staticmethod
    def to_theta(angles_deg, st):
        """Projector view angles (degrees) -> the angles SCOPE's ray geometry uses (radians)."""
        return torch.deg2rad(st["angle_sign"] * angles_deg + st["angle_offset"])

    # ------------------------------------------------------------------ helpers
    def prepare_sinogram(self, sinogram):
        sinogram = torch.as_tensor(sinogram, dtype=torch.float32, device=self.device)
        if sinogram.dim() == 4:
            sinogram = sinogram[0, 0]
        elif sinogram.dim() == 3:
            sinogram = sinogram[0]
        if sinogram.dim() != 2:
            raise ValueError("sinogram must have shape (K, M), (1, K, M) or (1, 1, K, M)")
        return sinogram

    def project_rays(self, net, theta, rho, H, W, geom, chunk=2 ** 20):
        """
        Eq. 4: sum f_theta(p) over the sample points of each ray.
        theta: (k,) radians, rho: (k, m) detector coordinates  ->  predicted projections (k, m)
        """
        k, m = rho.shape
        S = num_ray_samples(H, W)

        pts = geom.points(theta, rho, S).reshape(-1, 2)
        unit, valid = pixel_to_unit(pts, H, W)

        # only query the network inside the image, points outside contribute 0
        inside = unit[valid]
        if inside.shape[0] <= chunk:
            vals = net(inside).squeeze(-1)
        else:
            vals = torch.cat([net(inside[i:i + chunk]).squeeze(-1) for i in range(0, inside.shape[0], chunk)])

        intensities = torch.zeros(pts.shape[0], device=pts.device, dtype=vals.dtype)
        intensities = intensities.masked_scatter(valid, vals)

        return intensities.reshape(k, m, S).sum(dim=-1)

    @torch.no_grad()
    def generate_dense_sinogram(self, net, dense_angles_deg, rho_all, H, W, st, view_chunk=8):
        """Query the trained network along K_d x M dense-view rays -> (K_d, M)."""
        M = rho_all.shape[0]
        out = []
        for start in tqdm(range(0, len(dense_angles_deg), view_chunk), desc="Re-projecting dense views"):
            theta = self.to_theta(dense_angles_deg[start:start + view_chunk], st)
            rho = rho_all[None].expand(len(theta), M)
            out.append(self.project_rays(net, theta, rho, H, W, st["geom"]))
        return torch.cat(out, dim=0)

    def swap_projections(self, dense_sinogram, sinogram, angles_deg, coverage_deg):
        """Projection swapping (Fig. 3): overwrite the dense views that coincide with acquired views."""
        K_d = dense_sinogram.shape[0]
        step = coverage_deg / K_d
        idx = torch.round((angles_deg % coverage_deg) / step).long() % K_d
        dense_sinogram = dense_sinogram.clone()
        dense_sinogram[idx] = sinogram
        return dense_sinogram

    def final_fbp(self, dense_sino, dense_angles_deg, H, W, filter_type=None, projector=None):
        """FBP of the dense sinogram: your projector's FBP if given, else the built-in (parallel) FBP."""
        p = self.get_projector(projector)
        if p is None:
            return fbp(dense_sino, dense_angles_deg, (H, W))

        kwargs = {} if filter_type is None else {"filter_type": filter_type}   # None -> the projector's own default
        out = p.FBP(dense_sino[None, None].contiguous(), image_shape=(1, 1, H, W), **kwargs)
        return out.reshape(H, W)

    @torch.no_grad()
    def check_geometry(self, image, projector=None, apply=True, tol=0.99):
        """
        Verify that SCOPE's rays reproduce projector.forward(image) (use an ASYMMETRIC phantom).
        Prints the correlation for the current convention (the exact siddon one by default); it should be
        ~0.99+ (not exactly 1: bilinear sampling vs exact Siddon path lengths). If it is below `tol`, every
        combination of angle direction, angle offset, detector direction / half-bin shift (and, for a fan
        projector, plausible readings of `distance`) is tried, and with apply=True the best one is stored
        on this object (convention="custom").
        """
        p = self.get_projector(projector)
        if p is None:
            raise ValueError("check_geometry needs a projector")
        image = torch.as_tensor(image, dtype=torch.float32, device=self.device)
        H, W = image.shape[-2:]
        spacing, coverage_deg = self.geometry(p)

        ref = p.forward(image.reshape(1, 1, H, W))[0, 0].float()                    # (P, M)
        P, M = ref.shape
        angles = torch.arange(P, device=self.device, dtype=torch.float32) * coverage_deg / P
        sel = torch.arange(0, P, max(1, P // 90), device=self.device)                # <= ~90 views is plenty
        ref_s, ang_s = ref[sel], angles[sel]

        def score(geom, a_sign, offset, d_sign, shift):
            mine = ray_transform(image, a_sign * ang_s + offset, M, spacing, geom,
                                 detector_shift=shift, detector_sign=d_sign)
            corr = torch.corrcoef(torch.stack([ref_s.flatten(), mine.flatten()]))[0, 1].item()
            return corr, (ref_s.sum() / mine.sum()).item()

        print(f"projector.mode = '{p.mode}', coverage {coverage_deg:.1f} deg, detector spacing {spacing}")
        st = self.settings(p)
        corr, scale = score(st["geom"], st["angle_sign"], st["angle_offset"], st["detector_sign"], st["detector_shift"])
        print(f"convention '{self.convention}': {st['geom']}, angle_sign={st['angle_sign']:+.0f}, "
              f"angle_offset={st['angle_offset']:.0f}, detector_sign={st['detector_sign']:+.0f}, "
              f"detector_shift={st['detector_shift']:+.1f} | corr {corr:.4f} | scale {scale:.4f}")
        if corr >= tol:
            print("-> geometry matches.")
            return {"correlation": corr, "scale": scale, "searched": False}

        print(f"-> correlation below {tol}; searching other conventions ...")
        geoms = [RayGeometry("p")] if p.mode == "p" else self.fan_candidates(p)
        results = []
        for geom in geoms:
            for offset in (0.0, 90.0, 180.0, 270.0):
                for a_sign in (1.0, -1.0):
                    for d_sign in (1.0, -1.0):
                        for shift in (0.0, -0.5):
                            c, sc = score(geom, a_sign, offset, d_sign, shift)
                            results.append((c, geom, a_sign, offset, d_sign, shift, sc))
        results.sort(key=lambda r: -r[0])
        for c, geom, a_sign, offset, d_sign, shift, sc in results[:5]:
            print(f"{geom} | angle_sign={a_sign:+.0f} angle_offset={offset:5.1f} detector_sign={d_sign:+.0f} "
                  f"detector_shift={shift:+.1f} | corr {c:.4f} | scale {sc:.4f}")

        c, geom, a_sign, offset, d_sign, shift, sc = results[0]
        if c < 0.95:
            warnings.warn(f"Best correlation is only {c:.3f}: no tested geometry matches the projector well.", UserWarning)
        best = {"angle_sign": a_sign, "angle_offset": offset, "detector_sign": d_sign, "detector_shift": shift,
                "correlation": c, "searched": True}
        if geom.mode == "f":
            best["fan_geometry"] = dict(sid=geom.sid, sdd=geom.sdd, curved=geom.curved)
        if apply:
            self.convention = "custom"
            self.angle_sign, self.angle_offset, self.detector_sign, self.detector_shift = a_sign, offset, d_sign, shift
            if geom.mode == "f":
                self.fan_geometry = best["fan_geometry"]
            print("-> best applied to this SCOPE object (convention='custom').")
        return best

    # ------------------------------------------------------------------ main entry
    def reconstruct(self, sinogram, image_size, angles=None, iterations=5000,
                    views_per_iter=3, rays_per_view=10, reprojection_views=None,
                    lr=1e-3, lr_decay=0.5, lr_step=500, fbp_filter=None, projector=None):
        """
        sinogram : sparse-view sinogram, shape (K, M)   (K views, M detector bins)
        image_size : (H, W), (C, H, W) or (B, C, H, W); only B = C = 1 is supported
        angles : K projection angles in degrees. Default: i * coverage / K  (coverage = 180 deg, or the projector's)
        reprojection_views : K_d, views of the generated dense sinogram. With a projector this is
                             projector.projections; otherwise default 720 (paper)
        fbp_filter : filter_type for the projector's FBP (None: the projector's default, e.g. 'shepp-logan' for fan)
        projector : parallel (mode 'p') or fan (mode 'f') projector for the dense FBP, configured with
                    projections = K_d and detector_bins = M. Overrides the one given to __init__.
        Returns the reconstructed image of shape (1, 1, H, W).
        """
        projector = self.get_projector(projector)

        if len(image_size) == 2:
            warnings.warn("Image size is 2D Expected size to be in 4D of shape (B, C, H, W) will go by (1, 1, H, W)", UserWarning)
            image_size = (1, 1, image_size[0], image_size[1])

        elif len(image_size) == 3:
            warnings.warn("Image size is 3D Expected size to be in 4D of shape (B, C, H, W) will go by (1, C, H, W)", UserWarning)
            image_size = (1, image_size[0], image_size[1], image_size[2])

        if image_size[0] != 1 or image_size[1] != 1:
            raise NotImplementedError("SCOPE is image-specific: only a single 1-channel image (1, 1, H, W) is supported")

        H, W = image_size[-2:]

        sinogram = self.prepare_sinogram(sinogram)
        K, M = sinogram.shape

        spacing, coverage_deg = self.geometry(projector)
        st = self.settings(projector)

        if projector is not None:
            if M != projector.detectors:
                raise ValueError(f"Sinogram has {M} detector bins but the projector has {projector.detectors}")
            K_d = int(projector.projections)
            if reprojection_views is not None and int(reprojection_views) != K_d:
                raise ValueError(f"reprojection_views={reprojection_views} but projector.projections={K_d}")
        else:
            K_d = int(reprojection_views or 720)

        if angles is None:
            angles_deg = torch.arange(K, device=self.device, dtype=torch.float32) * coverage_deg / K
        else:
            angles_deg = torch.as_tensor(angles, dtype=torch.float32, device=self.device)
        angles_rad = self.to_theta(angles_deg, st)
        rho_all = st["detector_sign"] * detector_positions(M, self.device, spacing, st["detector_shift"])

        k = min(int(views_per_iter), K)
        m = min(int(rays_per_view), M)

        net = MLPSCOPE(**self.net_kwargs).to(self.device)

        optimizer = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=lr_step, gamma=lr_decay)

        pbar = tqdm(range(int(iterations)))

        # ---- A. learn the implicit function from the sparse-view sinogram ----
        for i in pbar:
            view_idx = torch.randperm(K, device=self.device)[:k]
            ray_idx = torch.rand(k, M, device=self.device).topk(m, dim=1).indices

            pred = self.project_rays(net, angles_rad[view_idx], rho_all[ray_idx], H, W, st["geom"])
            target = sinogram[view_idx[:, None], ray_idx]

            loss = F.l1_loss(pred, target)

            pbar.set_postfix({"L1": f"{loss.item():.6f}"})

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

        # ---- B. re-projection reconstruction ----
        with torch.no_grad():
            dense_angles = torch.arange(K_d, device=self.device, dtype=torch.float32) * coverage_deg / K_d

            dense_sino = self.generate_dense_sinogram(net, dense_angles, rho_all, H, W, st)
            dense_sino = self.swap_projections(dense_sino, sinogram, angles_deg, coverage_deg)

            recon_img = self.final_fbp(dense_sino, dense_angles, H, W, fbp_filter, projector)

        return recon_img.reshape(image_size)