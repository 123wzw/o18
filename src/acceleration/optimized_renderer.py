import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional, Dict, List
import time
from collections import defaultdict

from src.nerf.model import NeRF, NeRFRenderer
from .plenoctree import PlenOctree, SparseVoxelGrid
from .pre_filter import ImagePreprocessor, DefectCandidateExtractor


class OptimizedInferencePipeline:
    def __init__(
        self,
        nerf_renderer: Optional[NeRFRenderer] = None,
        plenoctree: Optional[PlenOctree] = None,
        use_plenoctree: bool = True,
        use_preprocessing: bool = True,
        device: str = 'cuda'
    ):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.nerf_renderer = nerf_renderer
        self.plenoctree = plenoctree
        self.use_plenoctree = use_plenoctree and plenoctree is not None
        self.use_preprocessing = use_preprocessing
        
        self.preprocessor = ImagePreprocessor(
            enable_illumination=True,
            enable_edge_detection=True,
            enable_roi_crop=True
        )
        self.candidate_extractor = DefectCandidateExtractor()
        
        self.stats = {
            'preprocessing_time': 0.0,
            'nerf_time': 0.0,
            'total_time': 0.0,
            'roi_reduction': 0.0,
            'fps': 0.0
        }
        
        self._fps_buffer = []
    
    def build_plenoctree_from_nerf(
        self,
        nerf_model: nn.Module,
        bounds: Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]],
        max_depth: int = 8,
        threshold: float = 0.01
    ):
        print("Building PlenOctree acceleration structure...")
        
        self.plenoctree = PlenOctree(
            max_depth=max_depth,
            threshold=threshold
        )
        
        self.plenoctree.build_from_nerf(
            nerf_model, bounds, str(self.device)
        )
        
        self.use_plenoctree = True
        print("PlenOctree built successfully!")
    
    def render_view(
        self,
        pose: np.ndarray,
        H: int,
        W: int,
        focal: float,
        batch_size: int = 4096
    ) -> Dict[str, np.ndarray]:
        start_time = time.time()
        
        i, j = np.meshgrid(
            np.arange(W, dtype=np.float32),
            np.arange(H, dtype=np.float32),
            indexing='xy'
        )
        
        directions = np.stack([
            (i - W * 0.5) / focal,
            -(j - H * 0.5) / focal,
            -np.ones_like(i)
        ], axis=-1)
        
        rays_d = directions @ pose[:3, :3].T
        rays_d = rays_d / np.linalg.norm(rays_d, axis=-1, keepdims=True)
        rays_o = np.broadcast_to(pose[:3, 3], rays_d.shape)
        
        rays_o = torch.from_numpy(rays_o).float().to(self.device)
        rays_d = torch.from_numpy(rays_d).float().to(self.device)
        
        rays_o_flat = rays_o.reshape(-1, 3)
        rays_d_flat = rays_d.reshape(-1, 3)
        
        nerf_start = time.time()
        
        if self.use_plenoctree and self.plenoctree is not None:
            outputs = self._render_plenoctree(rays_o_flat, rays_d_flat, H, W)
        else:
            outputs = self._render_nerf(rays_o_flat, rays_d_flat, H, W, batch_size)
        
        nerf_time = time.time() - nerf_start
        total_time = time.time() - start_time
        
        self.stats['nerf_time'] = nerf_time * 1000
        self.stats['total_time'] = total_time * 1000
        self._update_fps(total_time)
        
        return outputs
    
    def _render_plenoctree(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        H: int,
        W: int
    ) -> Dict[str, np.ndarray]:
        rgb, depth = self.plenoctree.ray_march(rays_o, rays_d)
        
        return {
            'rgb_fine': rgb.reshape(H, W, 3).cpu().numpy(),
            'depth_fine': depth.reshape(H, W).cpu().numpy()
        }
    
    def _render_nerf(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        H: int,
        W: int,
        batch_size: int
    ) -> Dict[str, np.ndarray]:
        if self.nerf_renderer is None:
            raise RuntimeError("NeRF renderer not provided")
        
        self.nerf_renderer.eval()
        
        with torch.no_grad():
            outputs = self.nerf_renderer.render_image(rays_o, rays_d, batch_size)
        
        return {
            'rgb_fine': outputs['rgb_fine'].reshape(H, W, 3).cpu().numpy(),
            'depth_fine': outputs['depth_fine'].reshape(H, W).cpu().numpy()
        }
    
    def detect_defects_fast(
        self,
        test_image: np.ndarray,
        reference_image: np.ndarray,
        use_roi: bool = True
    ) -> Dict:
        total_start = time.time()
        
        if self.use_preprocessing:
            preprocess_result = self.preprocessor.process(test_image)
            
            if use_roi and preprocess_result['roi_bbox'] is not None:
                bbox = preprocess_result['roi_bbox']
                top, bottom, left, right = bbox
                
                test_roi = preprocess_result['roi_image']
                ref_roi = reference_image[top:bottom, left:right]
                
                candidates = self.candidate_extractor.extract_candidates(test_roi, ref_roi)
                
                preprocess_time = time.time() - total_start
                self.stats['preprocessing_time'] = preprocess_time * 1000
                self.stats['roi_reduction'] = self.preprocessor.stats['reduction_ratio']
                
                return {
                    'preprocessed': preprocess_result,
                    'candidates': candidates,
                    'num_candidates': len(candidates),
                    'stats': self.get_stats()
                }
        
        candidates = self.candidate_extractor.extract_candidates(test_image, reference_image)
        
        total_time = time.time() - total_start
        self.stats['total_time'] = total_time * 1000
        self._update_fps(total_time)
        
        return {
            'candidates': candidates,
            'num_candidates': len(candidates),
            'stats': self.get_stats()
        }
    
    def _update_fps(self, total_time: float):
        self._fps_buffer.append(1.0 / total_time)
        if len(self._fps_buffer) > 30:
            self._fps_buffer.pop(0)
        self.stats['fps'] = np.mean(self._fps_buffer)
    
    def get_stats(self) -> Dict:
        return self.stats.copy()
    
    def print_performance_report(self):
        print("=" * 50)
        print("Performance Report")
        print("=" * 50)
        print(f"Preprocessing: {self.stats['preprocessing_time']:.2f} ms")
        print(f"NeRF Render:    {self.stats['nerf_time']:.2f} ms")
        print(f"Total:          {self.stats['total_time']:.2f} ms")
        print(f"FPS:            {self.stats['fps']:.2f}")
        print(f"ROI Reduction:  {self.stats['roi_reduction'] * 100:.1f}%")
        print("=" * 50)


class HybridRenderer(nn.Module):
    def __init__(
        self,
        nerf_coarse: NeRF,
        plenoctree: PlenOctree,
        switch_threshold: int = 1024
    ):
        super().__init__()
        self.nerf_coarse = nerf_coarse
        self.plenoctree = plenoctree
        self.switch_threshold = switch_threshold
    
    def forward(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        batch_size = rays_o.shape[0]
        
        if batch_size > self.switch_threshold:
            rgb, depth = self.plenoctree.ray_march(rays_o, rays_d)
            return {'rgb_fine': rgb, 'depth_fine': depth}
        else:
            with torch.no_grad():
                viewdirs = rays_d / torch.norm(rays_d, dim=-1, keepdim=True)
                viewdirs = viewdirs.unsqueeze(1).expand(-1, 64, -1)
                
                from src.nerf.model import NeRFRenderer
                renderer = NeRFRenderer(self.nerf_coarse)
                outputs = renderer(rays_o, rays_d)
            
            return outputs


class PerformanceProfiler:
    def __init__(self):
        self.timings = defaultdict(list)
        self.current_section = None
        self.section_start = None
    
    def start(self, section: str):
        self.current_section = section
        self.section_start = time.time()
    
    def end(self, section: str = None):
        if section is None:
            section = self.current_section
        
        elapsed = (time.time() - self.section_start) * 1000
        self.timings[section].append(elapsed)
        
        return elapsed
    
    def get_stats(self, section: str) -> Dict:
        times = self.timings[section]
        return {
            'mean': np.mean(times),
            'std': np.std(times),
            'min': np.min(times),
            'max': np.max(times),
            'count': len(times)
        }
    
    def print_report(self):
        print("\n" + "=" * 60)
        print("PERFORMANCE PROFILE REPORT")
        print("=" * 60)
        
        for section in self.timings:
            stats = self.get_stats(section)
            print(f"\n{section}:")
            print(f"  Mean: {stats['mean']:.2f} ms")
            print(f"  Std:  {stats['std']:.2f} ms")
            print(f"  Min:  {stats['min']:.2f} ms")
            print(f"  Max:  {stats['max']:.2f} ms")
            print(f"  Count: {stats['count']}")
        
        print("=" * 60 + "\n")


class RealTimeDefectPipeline:
    def __init__(
        self,
        target_fps: int = 30,
        use_plenoctree: bool = True,
        use_preprocessing: bool = True,
        device: str = 'cuda'
    ):
        self.target_fps = target_fps
        self.target_frame_time = 1000.0 / target_fps
        
        self.use_plenoctree = use_plenoctree
        self.use_preprocessing = use_preprocessing
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        self.preprocessor = ImagePreprocessor()
        self.candidate_extractor = DefectCandidateExtractor()
        
        self.plenoctree = None
        self.nerf_renderer = None
        
        self.profiler = PerformanceProfiler()
    
    def process_frame(
        self,
        frame: np.ndarray,
        reference: Optional[np.ndarray] = None
    ) -> Dict:
        self.profiler.start('total')
        
        result = {
            'original': frame,
            'candidates': [],
            'defect_mask': None,
            'final_image': None
        }
        
        if self.use_preprocessing:
            self.profiler.start('preprocessing')
            pre_result = self.preprocessor.process(frame)
            self.profiler.end('preprocessing')
            
            result['normalized'] = pre_result['normalized']
            result['edges'] = pre_result['edges']
            result['roi_bbox'] = pre_result['roi_bbox']
            
            if pre_result['roi_image'] is not None:
                target_image = pre_result['roi_image']
                if reference is not None and pre_result['roi_bbox'] is not None:
                    t, b, l, r = pre_result['roi_bbox']
                    reference_roi = reference[t:b, l:r]
                else:
                    reference_roi = None
            else:
                target_image = frame
                reference_roi = reference
        else:
            target_image = frame
            reference_roi = reference
        
        self.profiler.start('candidate_extraction')
        candidates = self.candidate_extractor.extract_candidates(target_image, reference_roi)
        self.profiler.end('candidate_extraction')
        
        result['candidates'] = candidates
        
        if self.use_plenoctree and self.plenoctree is not None and len(candidates) > 0:
            self.profiler.start('plenoctree_verify')
            result['verified_defects'] = self._verify_candidates(candidates, target_image)
            self.profiler.end('plenoctree_verify')
        
        self.profiler.end('total')
        
        result['performance'] = self.profiler.get_stats('total')
        
        return result
    
    def _verify_candidates(
        self,
        candidates: List[Tuple[int, int, int, int]],
        image: np.ndarray
    ) -> List[Dict]:
        verified = []
        
        for i, (t, b, l, r) in enumerate(candidates):
            patch = image[t:b, l:r]
            patch_std = np.std(patch)
            
            if patch_std > 20:
                verified.append({
                    'id': i,
                    'bbox': (t, b, l, r),
                    'confidence': min(1.0, patch_std / 50.0)
                })
        
        return verified
    
    def get_performance_report(self) -> str:
        report = []
        report.append(f"Target FPS: {self.target_fps}")
        report.append(f"Target Frame Time: {self.target_frame_time:.2f} ms")
        
        total_stats = self.profiler.get_stats('total')
        report.append(f"\nActual FPS: {1000.0 / total_stats['mean']:.2f}")
        report.append(f"Avg Frame Time: {total_stats['mean']:.2f} ms")
        
        return "\n".join(report)
