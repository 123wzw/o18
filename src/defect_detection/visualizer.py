import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple, Optional
from io import BytesIO
from PIL import Image


class DefectVisualizer:
    def __init__(self):
        self.defect_colors = {
            'critical': (255, 0, 0),
            'major': (255, 165, 0),
            'minor': (255, 255, 0)
        }
    
    def create_defect_overlay(
        self,
        image: np.ndarray,
        defect_mask: np.ndarray,
        alpha: float = 0.5
    ) -> np.ndarray:
        overlay = image.copy()
        mask_rgb = np.zeros_like(image)
        mask_rgb[defect_mask > 0] = [255, 0, 0]
        
        return cv2.addWeighted(overlay, 1 - alpha, mask_rgb, alpha, 0)
    
    def create_heatmap_overlay(
        self,
        image: np.ndarray,
        diff_map: np.ndarray,
        alpha: float = 0.6
    ) -> np.ndarray:
        heatmap = (diff_map * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        else:
            image_bgr = image
        
        overlay = cv2.addWeighted(image_bgr, 1 - alpha, heatmap, alpha, 0)
        
        return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    
    def draw_bounding_boxes(
        self,
        image: np.ndarray,
        defect_regions: List[Dict]
    ) -> np.ndarray:
        result = image.copy()
        
        for defect in defect_regions:
            bbox = defect['bbox']
            severity = defect['severity']
            defect_id = defect['id']
            
            color = self.defect_colors.get(severity, (0, 255, 0))
            
            cv2.rectangle(
                result,
                (bbox[1], bbox[0]),
                (bbox[3], bbox[2]),
                color, 2
            )
            
            label = f"#{defect_id}"
            cv2.putText(
                result, label,
                (bbox[1], bbox[0] - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                color, 1, cv2.LINE_AA
            )
        
        return result
    
    def create_defect_mask_image(
        self,
        defect_mask: np.ndarray,
        color: Tuple[int, int, int] = (255, 0, 0)
    ) -> np.ndarray:
        mask_image = np.zeros((*defect_mask.shape, 3), dtype=np.uint8)
        mask_image[defect_mask > 0] = color
        return mask_image
    
    def create_comparison_view(
        self,
        reference_image: np.ndarray,
        test_image: np.ndarray,
        defect_mask: np.ndarray,
        diff_map: np.ndarray
    ) -> np.ndarray:
        h, w = reference_image.shape[:2]
        
        ref_display = reference_image.copy()
        test_display = self.create_heatmap_overlay(test_image, diff_map)
        mask_display = self.create_defect_mask_image(defect_mask)
        
        padding = 10
        total_width = 3 * w + 2 * padding
        result = np.ones((h, total_width, 3), dtype=np.uint8) * 255
        
        result[:, :w] = ref_display
        result[:, w + padding: 2 * w + padding] = test_display
        result[:, 2 * w + 2 * padding:] = mask_display
        
        cv2.putText(result, "Reference", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(result, "Test + Heatmap", (w + padding + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(result, "Defect Mask", (2 * w + 2 * padding + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return result
    
    def create_statistics_chart(
        self,
        statistics: Dict,
        figsize: Tuple[int, int] = (6, 4)
    ) -> np.ndarray:
        fig, ax = plt.subplots(figsize=figsize)
        
        labels = ['Critical', 'Major', 'Minor']
        counts = [
            statistics['severity_counts']['critical'],
            statistics['severity_counts']['major'],
            statistics['severity_counts']['minor']
        ]
        colors = ['#ff0000', '#ffa500', '#ffff00']
        
        bars = ax.bar(labels, counts, color=colors, edgecolor='black')
        
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                height,
                f'{int(height)}',
                ha='center', va='bottom', fontweight='bold'
            )
        
        ax.set_title('Defect Severity Distribution', fontweight='bold')
        ax.set_ylabel('Number of Defects')
        ax.set_ylim(0, max(counts) + 1 if max(counts) > 0 else 1)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100)
        plt.close(fig)
        
        buf.seek(0)
        img = Image.open(buf)
        return np.array(img)
    
    def create_depth_map_visualization(
        self,
        depth_map: np.ndarray,
        colormap: str = 'jet'
    ) -> np.ndarray:
        depth_normalized = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min() + 1e-8)
        depth_normalized = (depth_normalized * 255).astype(np.uint8)
        
        colormap_idx = getattr(cv2, f'COLORMAP_{colormap.upper()}', cv2.COLORMAP_JET)
        return cv2.applyColorMap(depth_normalized, colormap_idx)
    
    def create_summary_panel(
        self,
        statistics: Dict,
        width: int = 300,
        height: int = 400
    ) -> np.ndarray:
        panel = np.ones((height, width, 3), dtype=np.uint8) * 240
        
        y_offset = 30
        
        cv2.putText(
            panel, "Defect Detection Summary",
            (10, y_offset),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2
        )
        y_offset += 30
        
        items = [
            f"Total Defects: {statistics['num_defects']}",
            f"Total Area: {statistics['total_defect_area']:.1f} px",
            f"Avg Area: {statistics['avg_defect_area']:.1f} px",
            f"Max Area: {statistics['max_defect_area']:.1f} px",
            f"Overall Score: {statistics['overall_score']:.3f}",
            "",
            "Severity Breakdown:",
            f"  Critical: {statistics['severity_counts']['critical']}",
            f"  Major: {statistics['severity_counts']['major']}",
            f"  Minor: {statistics['severity_counts']['minor']}"
        ]
        
        for item in items:
            cv2.putText(
                panel, item,
                (10, y_offset),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
            )
            y_offset += 25
        
        return panel
