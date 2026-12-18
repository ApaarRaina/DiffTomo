from difftomo.data import SheppLogan
from difftomo.CT.Projector import FanBeamProjector
from difftomo.CT.Iterative import SCOPE
from difftomo.CT.Iterative.utils import FanGeometry, check_geometry
import matplotlib.pyplot as plt
import torch


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_PROJECTIONS = 90                # K_s, sparse views
SCOPE_REPROJECTION_VIEWS = 720      # K_d, dense views
DETECTOR_BINS = 2000
SCOPE_EPOCHS = 5000                 # one epoch = one pass over all K views
SCOPE_BATCH_SIZE = 3                # views per step (paper/official use 3)
SCOPE_SAMPLE_N = 10                 # rays per view per step
SCOPE_LR = 1e-3
SCOPE_GPU = 0
SCOPE_SUMMARY_EPOCH = 500
SCOPE_MODEL_PATH = "model/checkpoint.pth"

GEOMETRY_TOL = 0.05                 # max relative error of the ray model vs projector.forward
SCALE_TOL = 0.05                    # max deviation of the global scale from 1


def to_np(t):
    return t.detach().squeeze().cpu().numpy()


# Fan Beam Geometry

phantom = SheppLogan()
projector_sparse = FanBeamProjector(projections=NUM_PROJECTIONS, detector_bins=DETECTOR_BINS, device=DEVICE)
projector_full = FanBeamProjector(projections=SCOPE_REPROJECTION_VIEWS, detector_bins=DETECTOR_BINS, device=DEVICE)
img = phantom.data.to(DEVICE)
img = img.reshape(1, 1, *img.shape[-2:])        # (1, 1, H, W)
H, W = img.shape[-2:]

full_sinogram = projector_full.forward(img)
full_fbp_img = projector_full.FBP(full_sinogram)

sparse_sinogram = projector_sparse.forward(img)
sparse_fbp_img = projector_sparse.FBP(sparse_sinogram)


# Calibrate the ray geometry against YOUR projector (instead of just taking the last candidate)

D = float(projector_sparse.distance)

candidates = {
    "sid=D,   sdd=2D": dict(sid=D, sdd=2 * D),
    "sid=D,   sdd=D":  dict(sid=D, sdd=D),
    "sid=D/2, sdd=D":  dict(sid=D / 2, sdd=D),
}

img_np = to_np(img)                  # (H, W)
sino_np = to_np(sparse_sinogram)     # (K_s, DETECTOR_BINS)

print("\nCalibrating the fan-beam geometry against projector.forward(image)...")
best_geometry, best_result, best_name = None, None, None

for name, kw in candidates.items():
    geom = FanGeometry.from_projector(projector_sparse, (H, W), **kw)
    res = check_geometry(geom, img_np, sino_np, search=True, verbose=False)
    print(f"  {name:<16} rel_err_scaled={res['rel_err_scaled']:.4f}  scale={res['scale']:.4f}  "
          f"(angle_sign={res['angle_sign']:+.0f}, angle_offset={res['angle_offset']:.0f}, "
          f"detector_sign={res['detector_sign']:+.0f}, detector_shift={res['detector_shift']:+.1f})")
    if best_result is None or res["rel_err_scaled"] < best_result["rel_err_scaled"]:
        best_geometry, best_result, best_name = geom, res, name

geometry = best_geometry.with_conventions(
    angle_sign=best_result["angle_sign"], angle_offset=best_result["angle_offset"],
    detector_sign=best_result["detector_sign"], detector_shift=best_result["detector_shift"],
)
print(f"-> using {best_name}")

if best_result["rel_err_scaled"] > GEOMETRY_TOL:
    raise RuntimeError(
        f"The ray geometry does not reproduce the projector (rel_err_scaled="
        f"{best_result['rel_err_scaled']:.3f} > {GEOMETRY_TOL}); SCOPE would fit the wrong equations."
    )
if abs(best_result["scale"] - 1.0) > SCALE_TOL:
    raise RuntimeError(
        f"Geometry matches only up to a scale of {best_result['scale']:.3f}: the projector's units are "
        f"not pixels (pixel size or distances)."
    )


# SCOPE

scope = SCOPE(
    geometry=geometry,
    num_sv=NUM_PROJECTIONS,
    num_dv=SCOPE_REPROJECTION_VIEWS,
    model_path=SCOPE_MODEL_PATH,
    lr=SCOPE_LR,
    epoch=SCOPE_EPOCHS,
    gpu=SCOPE_GPU,
    summary_epoch=SCOPE_SUMMARY_EPOCH,
    sample_N=SCOPE_SAMPLE_N,
    batch_size=SCOPE_BATCH_SIZE,
)

scope.train(sparse_sinogram)

dense_sino_pre = scope.reprojection()                          # numpy (K_d, L)

dense_sino_pre = (
    torch.from_numpy(dense_sino_pre).float().to(DEVICE).unsqueeze(0).unsqueeze(0).contiguous()
)

recon_img = projector_full.FBP(dense_sino_pre)


# Plot

plt.figure(figsize=(16, 4.5))
for i, (title, im) in enumerate([
    ("Original Image", img),
    ("Sparse FBP Image", sparse_fbp_img),
    ("SCOPE Reconstruction", recon_img),
    ("Full FBP Image", full_fbp_img),
], start=1):
    plt.subplot(1, 4, i)
    plt.imshow(to_np(im), cmap="gray")
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()