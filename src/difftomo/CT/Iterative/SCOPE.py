"""
This module is adapted from the original implementation by Qing Wu
(ShanghaiTech University, April 17, 2023), extended from parallel-beam to fan-beam rays.

original implementation at: https://github.com/iwuqing/SCOPE
"""

import os

import numpy as np
import torch
import tinycudann as tcnn
from torch.utils import data
from torch.optim import lr_scheduler

from .utils import TestData, TrainData     # fan-beam versions (scope_fan_utils.py)


class SCOPE:
    """
    Self-supervised COordinate Projection nEtwork (Wu et al., arXiv:2209.05483), fan-beam rays.

    geometry   : FanGeometry (scope_fan_utils.py); gives the detector bins L and the samples per ray.
                 Validate it first with check_geometry(geometry, image, projector.forward(image)).
    num_sv, num_dv : number of sparse views (input) / dense views (re-projection)
    model_path : where train() stores the checkpoint that reprojection() loads

    Defaults are the values of the original config.json, except encoding['base_resolution'] = 4:
    the original feeds coordinates in [-1, 1] to a grid defined on [0, 1]; here the coordinates are in
    [0, 1], and doubling the base resolution gives the same finest grid over the image.
    """

    def __init__(self, geometry, num_sv=90, num_dv=720, model_path="model/checkpoint.pth",
                 lr=1e-3, epoch=5000, gpu=1, summary_epoch=500, sample_N=10, batch_size=1,
                 encoding=None, network=None):
        self.geometry = geometry
        self.num_sv = num_sv
        self.num_dv = num_dv
        self.L = geometry.num_bins                  # detector bins (rays per view)
        self.n_samples = geometry.n_samples         # sample points per ray
        self.model_path = model_path

        self.lr = lr
        self.epoch = epoch
        self.gpu = gpu
        self.summary_epoch = summary_epoch
        self.sample_N = sample_N
        self.batch_size = batch_size

        self.encoding = encoding if encoding is not None else {
            "otype": "Grid",
            "type": "Hash",
            "n_levels": 9,
            "n_features_per_level": 8,
            "log2_hashmap_size": 24,
            "base_resolution": 4,
            "per_level_scale": 1.95,
            "interpolation": "Linear"
        }
        self.network = network if network is not None else {
            "otype": "FullyFusedMLP",
            "activation": "ReLU",
            "output_activation": "Sigmoid",
            "n_neurons": 128,
            "n_hidden_layers": 4
        }

        self.device = torch.device('cuda:{}'.format(str(self.gpu) if torch.cuda.is_available() else 'cpu'))
        self.model = None
        self.sv_sinogram = None

    def _build_model(self):
        return tcnn.NetworkWithInputEncoding(n_input_dims=2, n_output_dims=1,
                                             encoding_config=self.encoding,
                                             network_config=self.network).to(self.device)

    def _prepare_sinogram(self, sinogram):
        if isinstance(sinogram, torch.Tensor):
            sinogram = sinogram.detach().cpu().numpy()
        sinogram = np.squeeze(np.asarray(sinogram))
        if sinogram.shape != (self.num_sv, self.L):
            raise ValueError(f"Expected a sparse sinogram of shape (num_sv, L) = "
                             f"({self.num_sv}, {self.L}), got {sinogram.shape}")
        return sinogram

    def train(self, sv_sinogram):
        """sv_sinogram: sparse-view fan-beam sinogram, shape (num_sv, L), numpy array or torch tensor."""
        sv_sinogram = self._prepare_sinogram(sv_sinogram)
        self.sv_sinogram = sv_sinogram

        num_sv, n = self.num_sv, self.n_samples
        epoch, sample_N = self.epoch, self.sample_N
        DEVICE = self.device

        # data
        # ------------------------------------
        train_loader = data.DataLoader(
            dataset=TrainData(theta=num_sv, sinogram=sv_sinogram, sample_N=sample_N, geometry=self.geometry),
            batch_size=self.batch_size,
            shuffle=True
        )

        # model & optimizer
        # ------------------------------------
        l1_loss_function = torch.nn.L1Loss()  # L1 Loss
        SCOPE = self._build_model()
        optimizer = torch.optim.Adam(params=SCOPE.parameters(), lr=self.lr)
        scheduler = lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.5)

        # train
        # ------------------------------------
        for e in range(epoch):
            SCOPE.train()
            loss_train = 0
            for i, (ray_sample, step, projection_l_sample) in enumerate(train_loader):
                B = ray_sample.shape[0]
                # the sampled rays, their step lengths and the corresponding projections
                ray_sample = ray_sample.to(DEVICE).float().view(-1, 2)  # (B*sample_N*n, 2)
                step = step.to(DEVICE).float()  # (B, sample_N)
                projection_l_sample = projection_l_sample.to(DEVICE).float()  # (B, sample_N)
                # forward (tcnn returns fp16: sum in fp32)
                pre_intensity = SCOPE(ray_sample).float().view(B, sample_N, n)  # (B, sample_N, n)
                projection_l_sample_pre = torch.sum(pre_intensity, dim=2) * step  # (B, sample_N)
                # compute loss
                loss = l1_loss_function(projection_l_sample_pre, projection_l_sample)
                # backward
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                # record and print loss
                loss_train += loss.item()
            scheduler.step()
            print('{}, (TRAIN0) Epoch[{}/{}], Lr:{}, Loss:{:.6f}'.
                  format(num_sv, e + 1, epoch, scheduler.get_last_lr()[0], loss_train / len(train_loader)))

            if (e + 1) % self.summary_epoch == 0:
                model_dir = os.path.dirname(self.model_path)
                if model_dir:
                    os.makedirs(model_dir, exist_ok=True)
                torch.save(SCOPE.state_dict(), self.model_path)

        self.model = SCOPE
        return SCOPE

    def reprojection(self, sv_sinogram=None):
        """
        Generates the dense-view fan-beam sinogram (num_dv, L) with the trained model (loaded from model_path),
        then swaps the acquired sparse views back in (data consistency). Returns a numpy array.
        """
        if sv_sinogram is None:
            if self.sv_sinogram is None:
                raise ValueError("Pass the sparse sinogram, or call train() first")
            sv_sinogram = self.sv_sinogram
        sin_original = self._prepare_sinogram(sv_sinogram)

        num_sv, num_dv, L, n = self.num_sv, self.num_dv, self.L, self.n_samples
        scale = int(num_dv / num_sv)
        DEVICE = self.device

        # dataloader
        # ------------------------------------
        test_loader = data.DataLoader(
            dataset=TestData(theta=num_dv, geometry=self.geometry),
            batch_size=self.batch_size,
            shuffle=False
        )

        # model
        # ------------------------------------
        SCOPE = self._build_model()
        SCOPE.load_state_dict(torch.load(self.model_path))

        # reprojetion
        # ------------------------------------
        sin_pre = np.zeros(shape=(num_dv, L))
        with torch.no_grad():
            SCOPE.eval()
            for i, (ray_sample, step) in enumerate(test_loader):
                print(i, len(test_loader))
                B = ray_sample.shape[0]
                # all the fan rays from each view
                ray_sample = ray_sample.to(DEVICE).float().view(-1, 2)  # (B*L*n, 2)
                step = step.to(DEVICE).float()  # (B, L)
                # forward
                pre_intensity = SCOPE(ray_sample).float().view(B, L, n)  # (B, L, n)
                # projection i.e, Equ. 2 (times the step length: line integral in pixel units)
                projection_l_sample_pre = torch.sum(pre_intensity, dim=2) * step  # (B, L)
                temp = projection_l_sample_pre.cpu().detach().float().numpy()
                if i == 0:
                    sin_pre = temp
                else:
                    sin_pre = np.concatenate((sin_pre, temp), axis=0)

        # data consistency
        k = 0
        for i in range(len(sin_pre)):
            if i % scale == 0:
                sin_pre[i, :] = sin_original[k, :]
                k = k + 1

        return sin_pre