import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from tqdm import tqdm
from typing import Dict, List, Optional, Tuple
import yaml

from .model import NeRF, NeRFRenderer


class NeRFDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        poses: np.ndarray,
        focal: float,
        split: str = 'train',
        testskip: int = 8
    ):
        super().__init__()
        self.images = images
        self.poses = poses
        self.focal = focal
        self.split = split
        
        H, W = images.shape[1:3]
        self.H, self.W = H, W
        
        i, j = np.meshgrid(
            np.arange(W, dtype=np.float32),
            np.arange(H, dtype=np.float32),
            indexing='xy'
        )
        self.i = torch.from_numpy(i)
        self.j = torch.from_numpy(j)
        
        if split == 'train':
            indices = list(range(0, images.shape[0]))
        else:
            indices = list(range(0, images.shape[0], testskip))
        
        self.indices = indices
        
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        idx = self.indices[idx]
        image = torch.from_numpy(self.images[idx]).float()
        pose = torch.from_numpy(self.poses[idx]).float()
        
        return {
            'image': image,
            'pose': pose,
            'idx': idx
        }
    
    def get_rays(self, pose: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        directions = torch.stack([
            (self.i - self.W * 0.5) / self.focal,
            -(self.j - self.H * 0.5) / self.focal,
            -torch.ones_like(self.i)
        ], dim=-1)
        
        rays_d = directions @ pose[:3, :3].T
        rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
        rays_o = pose[:3, 3].expand(rays_d.shape)
        
        return rays_o.reshape(-1, 3), rays_d.reshape(-1, 3)


class NeRFTrainer:
    def __init__(self, config_path: str = 'config/config.yaml'):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        nerf_config = self.config['nerf']
        self.nerf_coarse = NeRF(
            hidden_dim=nerf_config['hidden_dim'],
            num_layers=nerf_config['num_layers']
        ).to(self.device)
        
        self.nerf_fine = NeRF(
            hidden_dim=nerf_config['hidden_dim'],
            num_layers=nerf_config['num_layers']
        ).to(self.device)
        
        self.renderer = NeRFRenderer(
            self.nerf_coarse,
            self.nerf_fine,
            num_samples=nerf_config['num_samples'],
            num_importance=nerf_config['num_importance']
        ).to(self.device)
        
        self.optimizer = optim.Adam(
            list(self.nerf_coarse.parameters()) + list(self.nerf_fine.parameters()),
            lr=nerf_config['learning_rate']
        )
        
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=250, gamma=0.1)
        
        self.criterion = nn.MSELoss()
        
        self.checkpoint_dir = nerf_config['checkpoint_dir']
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        self.batch_size = nerf_config['batch_size']
        self.num_epochs = nerf_config['num_epochs']
        
    def train(self, images: np.ndarray, poses: np.ndarray, focal: float):
        dataset = NeRFDataset(images, poses, focal, split='train')
        dataloader = DataLoader(dataset, batch_size=1, shuffle=True)
        
        best_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            self.nerf_coarse.train()
            self.nerf_fine.train()
            
            total_loss = 0.0
            num_batches = 0
            
            pbar = tqdm(dataloader, desc=f'Epoch {epoch+1}/{self.num_epochs}')
            
            for batch in pbar:
                image = batch['image'][0].to(self.device)
                pose = batch['pose'][0].to(self.device)
                
                rays_o, rays_d = dataset.get_rays(pose)
                target_rgb = image.reshape(-1, 3)
                
                img_loss = 0.0
                num_rays = rays_o.shape[0]
                indices = torch.randperm(num_rays, device=self.device)
                
                for i in range(0, num_rays, self.batch_size):
                    end = min(i + self.batch_size, num_rays)
                    batch_indices = indices[i:end]
                    
                    batch_rays_o = rays_o[batch_indices]
                    batch_rays_d = rays_d[batch_indices]
                    batch_target = target_rgb[batch_indices]
                    
                    self.optimizer.zero_grad()
                    
                    outputs = self.renderer(batch_rays_o, batch_rays_d)
                    
                    loss_coarse = self.criterion(outputs['rgb_coarse'], batch_target)
                    loss_fine = self.criterion(outputs['rgb_fine'], batch_target)
                    loss = loss_coarse + loss_fine
                    
                    loss.backward()
                    self.optimizer.step()
                    
                    img_loss += loss.item() * (end - i)
                
                img_loss /= num_rays
                total_loss += img_loss
                num_batches += 1
                
                pbar.set_postfix({'loss': f'{img_loss:.6f}'})
            
            avg_loss = total_loss / num_batches
            self.scheduler.step()
            
            print(f'Epoch {epoch+1}/{self.num_epochs}, Average Loss: {avg_loss:.6f}')
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                self.save_checkpoint('best_model.pth')
            
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f'epoch_{epoch+1}.pth')
        
        print('Training completed!')
        
    def save_checkpoint(self, filename: str):
        checkpoint = {
            'nerf_coarse_state_dict': self.nerf_coarse.state_dict(),
            'nerf_fine_state_dict': self.nerf_fine.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'config': self.config
        }
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save(checkpoint, path)
        print(f'Checkpoint saved to {path}')
    
    def load_checkpoint(self, filename: str = 'best_model.pth'):
        path = os.path.join(self.checkpoint_dir, filename)
        if os.path.exists(path):
            checkpoint = torch.load(path, map_location=self.device)
            self.nerf_coarse.load_state_dict(checkpoint['nerf_coarse_state_dict'])
            self.nerf_fine.load_state_dict(checkpoint['nerf_fine_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            print(f'Checkpoint loaded from {path}')
        else:
            print(f'Checkpoint not found at {path}')
    
    def render_view(self, pose: np.ndarray, H: int, W: int, focal: float) -> Dict[str, np.ndarray]:
        self.nerf_coarse.eval()
        self.nerf_fine.eval()
        
        with torch.no_grad():
            i, j = np.meshgrid(
                np.arange(W, dtype=np.float32),
                np.arange(H, dtype=np.float32),
                indexing='xy'
            )
            i = torch.from_numpy(i).to(self.device)
            j = torch.from_numpy(j).to(self.device)
            
            directions = torch.stack([
                (i - W * 0.5) / focal,
                -(j - H * 0.5) / focal,
                -torch.ones_like(i)
            ], dim=-1)
            
            pose_tensor = torch.from_numpy(pose).float().to(self.device)
            rays_d = directions @ pose_tensor[:3, :3].T
            rays_d = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
            rays_o = pose_tensor[:3, 3].expand(rays_d.shape)
            
            rays_o = rays_o.reshape(-1, 3)
            rays_d = rays_d.reshape(-1, 3)
            
            outputs = self.renderer.render_image(rays_o, rays_d, batch_size=self.batch_size)
            
            for key in outputs:
                outputs[key] = outputs[key].reshape(H, W, -1).cpu().numpy()
            
            return outputs
    
    def extract_density_field(
        self,
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        resolution: int = 128
    ) -> np.ndarray:
        self.nerf_coarse.eval()
        
        with torch.no_grad():
            x_min, x_max = bounds[0]
            y_min, y_max = bounds[1]
            z_min, z_max = bounds[2]
            
            x = torch.linspace(x_min, x_max, resolution, device=self.device)
            y = torch.linspace(y_min, y_max, resolution, device=self.device)
            z = torch.linspace(z_min, z_max, resolution, device=self.device)
            
            grid_x, grid_y, grid_z = torch.meshgrid(x, y, z, indexing='ij')
            points = torch.stack([grid_x, grid_y, grid_z], dim=-1)
            points = points.reshape(-1, 3)
            
            density = torch.zeros(points.shape[0], device=self.device)
            
            for i in range(0, points.shape[0], self.batch_size):
                end = min(i + self.batch_size, points.shape[0])
                batch_points = points[i:end]
                
                viewdirs = torch.zeros_like(batch_points)
                _, sigma = self.nerf_coarse(batch_points, viewdirs)
                density[i:end] = sigma.squeeze(-1)
            
            density = density.reshape(resolution, resolution, resolution)
            
            return density.cpu().numpy()
