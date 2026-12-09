from difftomo.data import SheppLogan
from difftomo.CT.Projector import ParallelBeamProjector, FanBeamProjector
from difftomo.CT.Iterative import DGR
from difftomo.CT.Iterative import CGLS
import matplotlib.pyplot as plts
import cv2 as cv
import torch
import matplotlib.pyplot as plt


# Parallel Beam Geometry

phantom = SheppLogan()
projector_sparse = ParallelBeamProjector(projections=100, detector_bins=900, device="cuda")
projector_full = ParallelBeamProjector(projections=1000, detector_bins=900, device="cuda")
img = phantom.data.to("cuda")

full_sinogram = projector_full.forward(img)
full_fbp_img = projector_full.FBP(full_sinogram)

sparse_sinogram = projector_sparse.forward(img)
sparse_fbp_img = projector_sparse.FBP(sparse_sinogram)

DGR_recon = DGR(projector_sparse, device="cuda")
recon_img = DGR_recon.reconstruct(sparse_sinogram, image_size=(400,400))

plt.figure(figsize=(10,10))
plt.subplot(1, 4, 1)
plt.imshow(img.cpu().numpy(), cmap='gray')
plt.title("Original Image")

plt.subplot(1, 4, 2)
plt.imshow(sparse_fbp_img.squeeze(0).squeeze(0).cpu().numpy(), cmap='gray')
plt.title("Sparse FBP Image")

plt.subplot(1, 4, 3)
plt.imshow(recon_img.squeeze(0).squeeze(0).cpu().detach().numpy(), cmap='gray')
plt.title("DGR Reconstruction")

plt.subplot(1, 4, 4)
plt.imshow(full_fbp_img.squeeze(0).squeeze(0).cpu().numpy(), cmap='gray')
plt.title("Full FBP Image")


plt.show()