import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class PositionalEncoding(nn.Module):
    def __init__(self, num_freqs: int = 10, log_sampling: bool = True):
        super().__init__()
        self.num_freqs = num_freqs
        self.log_sampling = log_sampling
        
        if log_sampling:
            freq_bands = 2.0 ** torch.linspace(0.0, num_freqs - 1, num_freqs)
        else:
            freq_bands = torch.linspace(2.0 ** 0.0, 2.0 ** (num_freqs - 1), num_freqs)
        
        self.register_buffer('freq_bands', freq_bands)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(-1)
        x = x * self.freq_bands.view(1, 1, -1)
        x = x.view(x.shape[0], x.shape[1], -1)
        return torch.cat([torch.sin(x), torch.cos(x)], dim=-1)


class NeRF(nn.Module):
    def __init__(
        self,
        input_dim: int = 3,
        hidden_dim: int = 256,
        num_layers: int = 8,
        skip_layers: Tuple[int] = (4,),
        num_freqs_xyz: int = 10,
        num_freqs_dir: int = 4,
        use_viewdirs: bool = True
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.skip_layers = skip_layers
        self.use_viewdirs = use_viewdirs
        
        self.xyz_encoding = PositionalEncoding(num_freqs_xyz)
        self.dir_encoding = PositionalEncoding(num_freqs_dir)
        
        xyz_dim = input_dim * 2 * num_freqs_xyz
        dir_dim = 3 * 2 * num_freqs_dir
        
        self.xyz_encoder = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                layer = nn.Linear(xyz_dim, hidden_dim)
            elif i in skip_layers:
                layer = nn.Linear(hidden_dim + xyz_dim, hidden_dim)
            else:
                layer = nn.Linear(hidden_dim, hidden_dim)
            self.xyz_encoder.append(layer)
        
        self.sigma_head = nn.Linear(hidden_dim, 1)
        
        if use_viewdirs:
            self.feature_head = nn.Linear(hidden_dim, hidden_dim)
            self.dir_encoder = nn.Linear(hidden_dim + dir_dim, hidden_dim // 2)
            self.rgb_head = nn.Linear(hidden_dim // 2, 3)
        else:
            self.rgb_head = nn.Linear(hidden_dim, 3)
        
        self._init_weights()
        
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)
    
    def forward(
        self,
        xyz: torch.Tensor,
        viewdirs: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        xyz_encoded = self.xyz_encoding(xyz)
        x = xyz_encoded
        
        for i, layer in enumerate(self.xyz_encoder):
            x = layer(x)
            x = F.relu(x)
            if i in self.skip_layers:
                x = torch.cat([x, xyz_encoded], dim=-1)
        
        sigma = F.relu(self.sigma_head(x))
        
        if self.use_viewdirs and viewdirs is not None:
            dir_encoded = self.dir_encoding(viewdirs)
            feature = self.feature_head(x)
            x = torch.cat([feature, dir_encoded], dim=-1)
            x = self.dir_encoder(x)
            x = F.relu(x)
        
        rgb = torch.sigmoid(self.rgb_head(x))
        
        return rgb, sigma


class NeRFRenderer(nn.Module):
    def __init__(
        self,
        nerf_coarse: NeRF,
        nerf_fine: Optional[NeRF] = None,
        num_samples: int = 64,
        num_importance: int = 128,
        near: float = 0.5,
        far: float = 6.0,
        white_background: bool = False
    ):
        super().__init__()
        self.nerf_coarse = nerf_coarse
        self.nerf_fine = nerf_fine
        self.num_samples = num_samples
        self.num_importance = num_importance
        self.near = near
        self.far = far
        self.white_background = white_background
        
    def _sample_points(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        num_samples: int,
        lindisp: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = rays_o.shape[0]
        
        if lindisp:
            t_vals = torch.linspace(0.0, 1.0, num_samples, device=rays_o.device)
            z_vals = 1.0 / (1.0 / self.near * (1.0 - t_vals) + 1.0 / self.far * t_vals)
        else:
            z_vals = torch.linspace(self.near, self.far, num_samples, device=rays_o.device)
        
        z_vals = z_vals.expand(batch_size, num_samples)
        
        mids = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
        upper = torch.cat([mids, z_vals[..., -1:]], -1)
        lower = torch.cat([z_vals[..., :1], mids], -1)
        t_rand = torch.rand(z_vals.shape, device=rays_o.device)
        z_vals = lower + (upper - lower) * t_rand
        
        points = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * z_vals.unsqueeze(-1)
        
        return points, z_vals
    
    def _volume_rendering(
        self,
        rgb: torch.Tensor,
        sigma: torch.Tensor,
        z_vals: torch.Tensor,
        rays_d: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dists = z_vals[..., 1:] - z_vals[..., :-1]
        dists = torch.cat([dists, torch.tensor([1e10], device=rgb.device).expand(dists[..., :1].shape)], -1)
        dists = dists * torch.norm(rays_d, dim=-1, keepdim=True)
        
        alpha = 1.0 - torch.exp(-sigma.squeeze(-1) * dists)
        weights = alpha * torch.cumprod(torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], -1), -1)[..., :-1]
        
        rgb_map = torch.sum(weights.unsqueeze(-1) * rgb, -2)
        depth_map = torch.sum(weights * z_vals, -1)
        acc_map = torch.sum(weights, -1)
        
        if self.white_background:
            rgb_map = rgb_map + (1.0 - acc_map.unsqueeze(-1))
        
        return rgb_map, depth_map, weights
    
    def _sample_importance(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        z_vals: torch.Tensor,
        weights: torch.Tensor,
        num_importance: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        z_vals_mid = 0.5 * (z_vals[..., 1:] + z_vals[..., :-1])
        
        weights_pad = torch.cat([weights[..., :1], weights, weights[..., -1:]], -1)
        weights_max = torch.maximum(weights_pad[..., :-1], weights_pad[..., 1:])
        weights_blur = 0.5 * (weights_max[..., :-1] + weights_max[..., 1:])
        
        weights = weights_blur + 0.01
        
        pdf = weights / torch.sum(weights, -1, keepdim=True)
        cdf = torch.cumsum(pdf, -1)
        cdf = torch.cat([torch.zeros_like(cdf[..., :1]), cdf], -1)
        
        u = torch.rand(list(cdf.shape[:-1]) + [num_importance], device=cdf.device)
        u = u.contiguous()
        
        inds = torch.searchsorted(cdf, u, right=True)
        below = torch.max(torch.zeros_like(inds - 1), inds - 1)
        above = torch.min((cdf.shape[-1] - 1) * torch.ones_like(inds), inds)
        inds_g = torch.stack([below, above], -1)
        
        matched_shape = list(inds_g.shape[:-1]) + [cdf.shape[-1]]
        cdf_g = torch.gather(cdf.unsqueeze(-2).expand(matched_shape), -1, inds_g)
        bins_g = torch.gather(z_vals_mid.unsqueeze(-2).expand(matched_shape), -1, inds_g)
        
        denom = cdf_g[..., 1] - cdf_g[..., 0]
        denom = torch.where(denom < 1e-5, torch.ones_like(denom), denom)
        t = (u - cdf_g[..., 0]) / denom
        samples = bins_g[..., 0] + t * (bins_g[..., 1] - bins_g[..., 0])
        
        samples, _ = torch.sort(torch.cat([z_vals, samples.detach()], -1), -1)
        
        points = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * samples.unsqueeze(-1)
        
        return points, samples
    
    def forward(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor
    ) -> dict:
        viewdirs = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
        
        points_coarse, z_vals_coarse = self._sample_points(rays_o, rays_d, self.num_samples)
        viewdirs_coarse = viewdirs.unsqueeze(1).expand(-1, self.num_samples, -1)
        
        rgb_coarse, sigma_coarse = self.nerf_coarse(
            points_coarse.reshape(-1, 3),
            viewdirs_coarse.reshape(-1, 3)
        )
        rgb_coarse = rgb_coarse.reshape(-1, self.num_samples, 3)
        sigma_coarse = sigma_coarse.reshape(-1, self.num_samples, 1)
        
        rgb_map_coarse, depth_map_coarse, weights_coarse = self._volume_rendering(
            rgb_coarse, sigma_coarse, z_vals_coarse, rays_d
        )
        
        if self.nerf_fine is not None and self.num_importance > 0:
            points_fine, z_vals_fine = self._sample_importance(
                rays_o, rays_d, z_vals_coarse, weights_coarse, self.num_importance
            )
            viewdirs_fine = viewdirs.unsqueeze(1).expand(-1, points_fine.shape[1], -1)
            
            rgb_fine, sigma_fine = self.nerf_fine(
                points_fine.reshape(-1, 3),
                viewdirs_fine.reshape(-1, 3)
            )
            rgb_fine = rgb_fine.reshape(-1, points_fine.shape[1], 3)
            sigma_fine = sigma_fine.reshape(-1, points_fine.shape[1], 1)
            
            rgb_map_fine, depth_map_fine, weights_fine = self._volume_rendering(
                rgb_fine, sigma_fine, z_vals_fine, rays_d
            )
            
            return {
                'rgb_coarse': rgb_map_coarse,
                'depth_coarse': depth_map_coarse,
                'rgb_fine': rgb_map_fine,
                'depth_fine': depth_map_fine
            }
        
        return {
            'rgb_coarse': rgb_map_coarse,
            'depth_coarse': depth_map_coarse
        }
    
    def render_image(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        batch_size: int = 4096
    ) -> dict:
        num_rays = rays_o.shape[0]
        all_outputs = {}
        
        for i in range(0, num_rays, batch_size):
            end = min(i + batch_size, num_rays)
            batch_rays_o = rays_o[i:end]
            batch_rays_d = rays_d[i:end]
            
            outputs = self.forward(batch_rays_o, batch_rays_d)
            
            for key, val in outputs.items():
                if key not in all_outputs:
                    all_outputs[key] = []
                all_outputs[key].append(val)
        
        for key in all_outputs:
            all_outputs[key] = torch.cat(all_outputs[key], dim=0)
        
        return all_outputs
