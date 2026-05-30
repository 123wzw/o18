import numpy as np
import cv2
from scipy import ndimage
from skimage import measure, morphology
from typing import Dict, List, Tuple, Optional
import yaml
import os
from datetime import datetime

from src.multitask import DefectClassifier, DefectType


class DefectDetector:
    def __init__(self, config_path: str = 'config/config.yaml'):
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        defect_config = self.config['defect_detection']
        self.threshold = defect_config['threshold']
        self.min_defect_size = defect_config['min_defect_size']
        self.heatmap_alpha = defect_config['heatmap_alpha']
        self.comparison_method = defect_config['comparison_method']
        self.output_dir = defect_config['output_dir']
        
        os.makedirs(self.output_dir, exist_ok=True)
        
        self.reference_model = None
        self.reference_pose = None
        
        self.defect_classifier = DefectClassifier()
        self.enable_multi_class = True
        
    def set_reference_model(
        self,
        reference_image: np.ndarray,
        reference_depth: Optional[np.ndarray] = None,
        reference_pose: Optional[np.ndarray] = None
    ):
        self.reference_model = {
            'image': reference_image,
            'depth': reference_depth
        }
        self.reference_pose = reference_pose
    
    def compute_difference_map(
        self,
        test_image: np.ndarray,
        reference_image: np.ndarray,
        method: str = 'difference'
    ) -> np.ndarray:
        if method == 'difference':
            diff = np.abs(test_image.astype(np.float32) - reference_image.astype(np.float32))
            diff_map = np.mean(diff, axis=2) if len(diff.shape) == 3 else diff
        
        elif method == 'ssim':
            from skimage.metrics import structural_similarity as ssim
            test_gray = cv2.cvtColor(test_image, cv2.COLOR_RGB2GRAY) if len(test_image.shape) == 3 else test_image
            ref_gray = cv2.cvtColor(reference_image, cv2.COLOR_RGB2GRAY) if len(reference_image.shape) == 3 else reference_image
            
            _, diff_map = ssim(test_gray, ref_gray, full=True)
            diff_map = 1.0 - diff_map
        
        elif method == 'mse':
            diff = (test_image.astype(np.float32) - reference_image.astype(np.float32)) ** 2
            diff_map = np.mean(diff, axis=2) if len(diff.shape) == 3 else diff
        
        else:
            raise ValueError(f"Unknown comparison method: {method}")
        
        return diff_map
    
    def detect_defects(
        self,
        test_image: np.ndarray,
        test_depth: Optional[np.ndarray] = None,
        pose: Optional[np.ndarray] = None
    ) -> Dict:
        if self.reference_model is None:
            raise RuntimeError("Reference model not set. Call set_reference_model() first.")
        
        reference_image = self.reference_model['image']
        reference_depth = self.reference_model['depth']
        
        diff_map = self.compute_difference_map(
            test_image, reference_image, self.comparison_method
        )
        
        diff_map = cv2.GaussianBlur(diff_map, (5, 5), 0)
        
        if test_depth is not None and reference_depth is not None:
            depth_diff = np.abs(test_depth - reference_depth)
            depth_diff = (depth_diff - depth_diff.min()) / (depth_diff.max() + 1e-8)
            diff_map = 0.7 * diff_map + 0.3 * depth_diff
        
        diff_map_norm = (diff_map - diff_map.min()) / (diff_map.max() + 1e-8)
        
        defect_mask = diff_map_norm > self.threshold
        
        defect_mask = morphology.remove_small_objects(
            defect_mask, min_size=self.min_defect_size
        )
        
        defect_mask = morphology.remove_small_holes(
            defect_mask, area_threshold=self.min_defect_size
        )
        
        labeled_mask, num_defects = ndimage.label(defect_mask)
        
        defect_regions = []
        defect_type_counts = {}
        
        if num_defects > 0:
            regions = measure.regionprops(labeled_mask, intensity_image=diff_map_norm)
            
            for region in regions:
                bbox = region.bbox
                minr, minc, maxr, maxc = bbox
                
                defect_mask_single = np.zeros(defect_mask.shape, dtype=bool)
                defect_mask_single[minr:maxr, minc:maxc] = (labeled_mask[minr:maxr, minc:maxc] == region.label)
                
                defect_info = {
                    'id': region.label,
                    'area': region.area,
                    'bbox': bbox,
                    'centroid': region.centroid,
                    'max_intensity': region.max_intensity,
                    'mean_intensity': region.mean_intensity,
                    'severity_level': self._compute_severity_level(region)
                }
                
                if self.enable_multi_class:
                    test_image_patch = test_image[minr:maxr, minc:maxc]
                    defect_type, type_scores = self.defect_classifier.classify(
                        defect_mask_single[minr:maxr, minc:maxc],
                        test_image_patch
                    )
                    defect_info['type'] = defect_type
                    defect_info['type_scores'] = type_scores
                    defect_type_counts[defect_type] = defect_type_counts.get(defect_type, 0) + 1
                else:
                    defect_info['type'] = DefectType.UNKNOWN
                    defect_info['type_scores'] = {}
                
                defect_regions.append(defect_info)
        
        overall_score = np.mean(diff_map_norm[defect_mask]) if np.any(defect_mask) else 0.0
        
        results = {
            'defect_mask': defect_mask.astype(np.uint8) * 255,
            'diff_map': diff_map_norm,
            'num_defects': num_defects,
            'defect_regions': defect_regions,
            'overall_score': overall_score,
            'has_defects': num_defects > 0,
            'defect_type_counts': {k.value: v for k, v in defect_type_counts.items() if v > 0}
        }
        
        return results
    
    def _compute_severity(self, region) -> str:
        intensity = region.max_intensity
        area = region.area
        
        score = intensity * np.sqrt(area)
        
        if score > 0.5:
            return 'critical'
        elif score > 0.25:
            return 'major'
        else:
            return 'minor'
    
    def _compute_severity_level(self, region) -> int:
        intensity = region.max_intensity
        area = region.area
        score = intensity * np.sqrt(area)
        
        if score > 0.5:
            return 3
        elif score > 0.25:
            return 2
        elif score > 0.1:
            return 1
        else:
            return 0
    
    def update_threshold(self, threshold: float):
        self.threshold = max(0.0, min(1.0, threshold))
    
    def update_min_defect_size(self, size: int):
        self.min_defect_size = max(1, size)
    
    def save_defect_image(
        self,
        original_image: np.ndarray,
        results: Dict,
        filename: Optional[str] = None
    ) -> str:
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"defect_{timestamp}.png"
        
        filepath = os.path.join(self.output_dir, filename)
        
        heatmap = self.create_heatmap(results['diff_map'], original_image.shape[:2])
        
        overlay = cv2.addWeighted(
            original_image, 1 - self.heatmap_alpha,
            heatmap, self.heatmap_alpha, 0
        )
        
        for defect in results['defect_regions']:
            bbox = defect['bbox']
            
            defect_type = defect.get('type', DefectType.UNKNOWN)
            defect_info = DefectClassifier.get_defect_info(defect_type)
            color = defect_info['color']
            type_name = defect_info['name']
            
            cv2.rectangle(
                overlay,
                (bbox[1], bbox[0]),
                (bbox[3], bbox[2]),
                color, 2
            )
            
            label = f"#{defect['id']} {type_name}"
            cv2.putText(
                overlay, label, (bbox[1], bbox[0] - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1
            )
        
        cv2.imwrite(filepath, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
        
        return filepath
    
    def create_heatmap(
        self,
        diff_map: np.ndarray,
        output_shape: Tuple[int, int]
    ) -> np.ndarray:
        heatmap = (diff_map * 255).astype(np.uint8)
        heatmap = cv2.resize(heatmap, (output_shape[1], output_shape[0]))
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        return heatmap
    
    def get_statistics(self, results: Dict) -> Dict:
        from src.multitask import DEFECT_TYPES
        
        severity_counts = {'critical': 0, 'major': 0, 'minor': 0}
        for d in results['defect_regions']:
            if 'severity' in d:
                severity_counts[d['severity']] = severity_counts.get(d['severity'], 0) + 1
            elif 'severity_level' in d:
                level = d['severity_level']
                if level >= 3:
                    severity_counts['critical'] += 1
                elif level >= 2:
                    severity_counts['major'] += 1
                else:
                    severity_counts['minor'] += 1
        
        defect_type_stats = {}
        if 'defect_type_counts' in results:
            for type_idx, count in results['defect_type_counts'].items():
                defect_type = DefectType(type_idx)
                type_info = DEFECT_TYPES.get(defect_type, {})
                defect_type_stats[type_info.get('name', str(type_idx))] = count
        
        stats = {
            'num_defects': results['num_defects'],
            'total_defect_area': sum(d['area'] for d in results['defect_regions']),
            'avg_defect_area': np.mean([d['area'] for d in results['defect_regions']]) if results['num_defects'] > 0 else 0,
            'max_defect_area': max([d['area'] for d in results['defect_regions']]) if results['num_defects'] > 0 else 0,
            'severity_counts': severity_counts,
            'defect_type_counts': defect_type_stats,
            'overall_score': results['overall_score']
        }
        return stats
