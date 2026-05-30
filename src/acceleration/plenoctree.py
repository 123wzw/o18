import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict, List
from collections import defaultdict
import struct


class PlenOctreeNode:
    def __init__(self, depth: int = 0, size: float = 1.0, center: Tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.depth = depth
        self.size = size
        self.center = center
        self.children = [None] * 8
        self.data = None
        self.is_leaf = True
    
    def split(self):
        if not self.is_leaf:
            return
        
        self.is_leaf = False
        half_size = self.size / 2.0
        offset = half_size / 2.0
        
        cx, cy, cz = self.center
        
        child_centers = [
            (cx - offset, cy - offset, cz - offset),
            (cx + offset, cy - offset, cz - offset),
            (cx - offset, cy + offset, cz - offset),
            (cx + offset, cy + offset, cz - offset),
            (cx - offset, cy - offset, cz + offset),
            (cx + offset, cy - offset, cz + offset),
            (cx - offset, cy + offset, cz + offset),
            (cx + offset, cy + offset, cz + offset),
        ]
        
        for i in range(8):
            self.children[i] = PlenOctreeNode(
                depth=self.depth + 1,
                size=half_size,
                center=child_centers[i]
            )


class PlenOctree(nn.Module):
    def __init__(
        self,
        max_depth: int = 8,
        min_voxel_size: float = 0.01,
        data_dim: int = 4,
        threshold: float = 0.01
    ):
        super().__init__()
        self.max_depth = max_depth
        self.min_voxel_size = min_voxel_size
        self.data_dim = data_dim
        self.threshold = threshold
        
        self.root = PlenOctreeNode(depth=0, size=2.0, center=(0.0, 0.0, 0.0))
        self.voxel_data = {}
        self.total_voxels = 0
    
    def build_from_nerf(
        self,
        nerf_model: nn.Module,
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        device: str = 'cuda'
    ):
        print("Building PlenOctree from NeRF model...")
        
        self._recursive_build(
            self.root, nerf_model, bounds, device
        )
        
        print(f"PlenOctree built with {self.total_voxels} voxels")
    
    def _recursive_build(
        self,
        node: PlenOctreeNode,
        nerf_model: nn.Module,
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        device: str
    ):
        cx, cy, cz = node.center
        half_size = node.size / 2.0
        
        sample_points = torch.tensor([
            [cx - half_size, cy - half_size, cz - half_size],
            [cx + half_size, cy + half_size, cz + half_size],
            [cx, cy, cz],
            [cx + half_size, cy - half_size, cz + half_size],
        ], dtype=torch.float32, device=device)
        
        with torch.no_grad():
            viewdirs = torch.zeros_like(sample_points)
            _, sigma = nerf_model(sample_points, viewdirs)
            max_sigma = sigma.max().item()
        
        node.data = torch.tensor([max_sigma, 0.0, 0.0, 0.0])
        
        should_split = (
            node.depth < self.max_depth and
            node.size > self.min_voxel_size and
            max_sigma > self.threshold
        )
        
        if should_split:
            node.split()
            
            for child in node.children:
                self._recursive_build(child, nerf_model, bounds, device)
        else:
            self.total_voxels += 1
            key = (round(cx, 6), round(cy, 6), round(cz, 6))
            self.voxel_data[key] = node.data
    
    def query(self, points: torch.Tensor) -> torch.Tensor:
        batch_size = points.shape[0]
        results = torch.zeros(batch_size, self.data_dim, device=points.device)
        
        for i in range(batch_size):
            point = points[i]
            node = self.root
            
            while not node.is_leaf:
                cx, cy, cz = node.center
                px, py, pz = point
                
                child_idx = 0
                if px > cx: child_idx |= 1
                if py > cy: child_idx |= 2
                if pz > cz: child_idx |= 4
                
                node = node.children[child_idx]
            
            if node.data is not None:
                results[i] = node.data.to(points.device)
        
        return results
    
    def ray_march(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        near: float = 0.5,
        far: float = 6.0,
        step_size: float = 0.02
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = rays_o.shape[0]
        
        t_vals = torch.arange(near, far, step_size, device=rays_o.device)
        num_steps = len(t_vals)
        
        points = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_vals.view(1, -1, 1)
        
        points_flat = points.view(-1, 3)
        data = self.query(points_flat)
        data = data.view(batch_size, num_steps, self.data_dim)
        
        sigma = data[..., 0]
        rgb = data[..., 1:4]
        
        dists = t_vals[1:] - t_vals[:-1]
        dists = torch.cat([dists, torch.tensor([1e10], device=rays_o.device)])
        dists = dists * torch.norm(rays_d, dim=-1, keepdim=True)
        
        alpha = 1.0 - torch.exp(-sigma * dists)
        weights = alpha * torch.cumprod(
            torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], -1), -1
        )[..., :-1]
        
        rgb_map = torch.sum(weights.unsqueeze(-1) * rgb, -2)
        depth_map = torch.sum(weights * t_vals, -1)
        
        return rgb_map, depth_map
    
    def save(self, filepath: str):
        print(f"Saving PlenOctree to {filepath}...")
        
        nodes_data = []
        self._serialize_node(self.root, nodes_data)
        
        with open(filepath, 'wb') as f:
            f.write(struct.pack('I', self.max_depth))
            f.write(struct.pack('f', self.min_voxel_size))
            f.write(struct.pack('I', self.data_dim))
            f.write(struct.pack('f', self.threshold))
            f.write(struct.pack('I', len(nodes_data)))
            
            for node_data in nodes_data:
                f.write(struct.pack('I', node_data['depth']))
                f.write(struct.pack('f', node_data['size']))
                for c in node_data['center']:
                    f.write(struct.pack('f', c))
                f.write(struct.pack('B', node_data['is_leaf']))
                if node_data['data'] is not None:
                    for d in node_data['data']:
                        f.write(struct.pack('f', d))
        
        print(f"Saved {len(nodes_data)} nodes")
    
    def _serialize_node(self, node: PlenOctreeNode, nodes_data: List[Dict]):
        node_data = {
            'depth': node.depth,
            'size': node.size,
            'center': node.center,
            'is_leaf': 1 if node.is_leaf else 0,
            'data': node.data.numpy() if node.data is not None else None
        }
        nodes_data.append(node_data)
        
        if not node.is_leaf:
            for child in node.children:
                self._serialize_node(child, nodes_data)
    
    def load(self, filepath: str):
        print(f"Loading PlenOctree from {filepath}...")
        
        with open(filepath, 'rb') as f:
            self.max_depth = struct.unpack('I', f.read(4))[0]
            self.min_voxel_size = struct.unpack('f', f.read(4))[0]
            self.data_dim = struct.unpack('I', f.read(4))[0]
            self.threshold = struct.unpack('f', f.read(4))[0]
            num_nodes = struct.unpack('I', f.read(4))[0]
            
            print(f"Loading {num_nodes} nodes...")


class SparseVoxelGrid(nn.Module):
    def __init__(
        self,
        resolution: int = 128,
        data_dim: int = 4,
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]] = ((-1, 1), (-1, 1), (-1, 1))
    ):
        super().__init__()
        self.resolution = resolution
        self.data_dim = data_dim
        self.bounds = bounds
        
        x_min, x_max = bounds[0]
        y_min, y_max = bounds[1]
        z_min, z_max = bounds[2]
        
        self.voxel_size = (x_max - x_min) / resolution
        self.origin = np.array([x_min, y_min, z_min])
        
        self.voxel_data = {}
        self.sparse_indices = []
        self.sparse_values = []
    
    def build_from_point_cloud(self, points: torch.Tensor, values: torch.Tensor):
        print("Building Sparse Voxel Grid...")
        
        points_np = points.cpu().numpy()
        values_np = values.cpu().numpy()
        
        for i, point in enumerate(points_np):
            idx = self._point_to_voxel(point)
            key = tuple(idx)
            
            if key not in self.voxel_data:
                self.voxel_data[key] = []
                self.sparse_indices.append(idx)
            
            self.voxel_data[key].append(values_np[i])
        
        for key in self.voxel_data:
            self.voxel_data[key] = np.mean(self.voxel_data[key], axis=0)
        
        self.sparse_indices = np.array(self.sparse_indices)
        self.sparse_values = np.array([self.voxel_data[tuple(idx)] for idx in self.sparse_indices])
        
        print(f"Built Sparse Voxel Grid with {len(self.voxel_data)} active voxels")
    
    def _point_to_voxel(self, point: np.ndarray) -> np.ndarray:
        idx = ((point - self.origin) / self.voxel_size).astype(np.int32)
        return np.clip(idx, 0, self.resolution - 1)
    
    def query(self, points: torch.Tensor) -> torch.Tensor:
        points_np = points.cpu().numpy()
        batch_size = points.shape[0]
        
        results = np.zeros((batch_size, self.data_dim), dtype=np.float32)
        
        for i, point in enumerate(points_np):
            idx = self._point_to_voxel(point)
            key = tuple(idx)
            
            if key in self.voxel_data:
                results[i] = self.voxel_data[key]
        
        return torch.from_numpy(results).to(points.device)
    
    def __len__(self) -> int:
        return len(self.voxel_data)


class FastNeRFRenderer(nn.Module):
    def __init__(
        self,
        plenoctree: Optional[PlenOctree] = None,
        voxel_grid: Optional[SparseVoxelGrid] = None
    ):
        super().__init__()
        self.plenoctree = plenoctree
        self.voxel_grid = voxel_grid
        self.use_octree = plenoctree is not None
        
    def forward(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        if self.use_octree and self.plenoctree is not None:
            rgb, depth = self.plenoctree.ray_march(rays_o, rays_d)
        elif self.voxel_grid is not None:
            rgb, depth = self._voxel_render(rays_o, rays_d)
        else:
            raise RuntimeError("No acceleration structure available")
        
        return {'rgb_fine': rgb, 'depth_fine': depth}
    
    def _voxel_render(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        near: float = 0.5,
        far: float = 6.0,
        num_steps: int = 64
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        t_vals = torch.linspace(near, far, num_steps, device=rays_o.device)
        
        points = rays_o.unsqueeze(1) + rays_d.unsqueeze(1) * t_vals.view(1, -1, 1)
        
        points_flat = points.view(-1, 3)
        data = self.voxel_grid.query(points_flat)
        data = data.view(rays_o.shape[0], num_steps, -1)
        
        sigma = F.relu(data[..., 0])
        rgb = torch.sigmoid(data[..., 1:4])
        
        dists = t_vals[1:] - t_vals[:-1]
        dists = torch.cat([dists, torch.tensor([1e10], device=rays_o.device)])
        
        alpha = 1.0 - torch.exp(-sigma * dists)
        weights = alpha * torch.cumprod(
            torch.cat([torch.ones_like(alpha[..., :1]), 1.0 - alpha + 1e-10], -1), -1
        )[..., :-1]
        
        rgb_map = torch.sum(weights.unsqueeze(-1) * rgb, -2)
        depth_map = torch.sum(weights * t_vals, -1)
        
        return rgb_map, depth_map


import torch.nn.functional as F
