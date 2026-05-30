from enum import Enum
from typing import Dict, List, Tuple, Optional
import numpy as np


class DefectType(Enum):
    NORMAL = 0
    SCRATCH = 1
    DENT = 2
    CRACK = 3
    BURR = 4
    CORROSION = 5
    DISCOLORATION = 6
    FOREIGN_OBJECT = 7
    UNKNOWN = 8


DEFECT_TYPES = {
    DefectType.NORMAL: {
        'name': '正常',
        'name_en': 'Normal',
        'color': (0, 255, 0),
        'severity': 0,
        'description': '无缺陷'
    },
    DefectType.SCRATCH: {
        'name': '划痕',
        'name_en': 'Scratch',
        'color': (255, 255, 0),
        'severity': 1,
        'description': '表面线状或条状划痕',
        'typical_shape': 'linear',
        'aspect_ratio_range': (3.0, 20.0),
        'area_range': (10, 500)
    },
    DefectType.DENT: {
        'name': '凹坑',
        'name_en': 'Dent',
        'color': (255, 165, 0),
        'severity': 2,
        'description': '表面凹陷或凹坑',
        'typical_shape': 'circular',
        'aspect_ratio_range': (0.5, 2.0),
        'area_range': (50, 2000)
    },
    DefectType.CRACK: {
        'name': '裂纹',
        'name_en': 'Crack',
        'color': (255, 0, 0),
        'severity': 3,
        'description': '材料开裂或裂纹',
        'typical_shape': 'branching',
        'aspect_ratio_range': (5.0, 50.0),
        'area_range': (20, 1000)
    },
    DefectType.BURR: {
        'name': '毛刺',
        'name_en': 'Burr',
        'color': (255, 0, 255),
        'severity': 2,
        'description': '边缘毛刺或飞边',
        'typical_shape': 'irregular',
        'aspect_ratio_range': (1.0, 5.0),
        'area_range': (30, 800)
    },
    DefectType.CORROSION: {
        'name': '腐蚀',
        'name_en': 'Corrosion',
        'color': (128, 0, 128),
        'severity': 3,
        'description': '表面腐蚀或氧化',
        'typical_shape': 'diffuse',
        'aspect_ratio_range': (0.5, 3.0),
        'area_range': (100, 5000)
    },
    DefectType.DISCOLORATION: {
        'name': '变色',
        'name_en': 'Discoloration',
        'color': (0, 255, 255),
        'severity': 1,
        'description': '表面颜色不均或变色',
        'typical_shape': 'patch',
        'aspect_ratio_range': (0.5, 3.0),
        'area_range': (50, 3000)
    },
    DefectType.FOREIGN_OBJECT: {
        'name': '异物',
        'name_en': 'Foreign Object',
        'color': (0, 0, 255),
        'severity': 2,
        'description': '表面异物或杂质',
        'typical_shape': 'random',
        'aspect_ratio_range': (0.3, 5.0),
        'area_range': (20, 2000)
    },
    DefectType.UNKNOWN: {
        'name': '未知',
        'name_en': 'Unknown',
        'color': (128, 128, 128),
        'severity': 1,
        'description': '未识别缺陷类型'
    }
}


class DefectFeatureExtractor:
    def __init__(self):
        self.feature_names = [
            'area', 'aspect_ratio', 'extent', 'solidity',
            'mean_intensity', 'std_intensity', 'gradient_magnitude',
            'circularity', 'compactness', 'eccentricity'
        ]
    
    def extract_features(
        self,
        defect_mask: np.ndarray,
        image: Optional[np.ndarray] = None
    ) -> np.ndarray:
        from skimage import measure, morphology
        
        features = []
        
        labeled = measure.label(defect_mask)
        regions = measure.regionprops(labeled)
        
        if not regions:
            return np.zeros(len(self.feature_names))
        
        region = regions[0]
        
        area = region.area
        features.append(area)
        
        aspect_ratio = region.major_axis_length / (region.minor_axis_length + 1e-8)
        features.append(aspect_ratio)
        
        extent = area / (region.bbox_area + 1e-8)
        features.append(extent)
        
        solidity = region.solidity
        features.append(solidity)
        
        if image is not None:
            if len(image.shape) == 3:
                gray = np.mean(image, axis=2)
            else:
                gray = image
            
            mask = defect_mask > 0
            if np.any(mask):
                mean_intensity = np.mean(gray[mask])
                std_intensity = np.std(gray[mask])
            else:
                mean_intensity = 0
                std_intensity = 0
            features.append(mean_intensity)
            features.append(std_intensity)
            
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
            grad_mag = np.sqrt(gx**2 + gy**2)
            if np.any(mask):
                gradient_magnitude = np.mean(grad_mag[mask])
            else:
                gradient_magnitude = 0
            features.append(gradient_magnitude)
        else:
            features.extend([0, 0, 0])
        
        perimeter = region.perimeter
        circularity = 4 * np.pi * area / (perimeter**2 + 1e-8)
        features.append(circularity)
        
        compactness = perimeter**2 / (4 * np.pi * area + 1e-8)
        features.append(compactness)
        
        eccentricity = region.eccentricity
        features.append(eccentricity)
        
        return np.array(features)
    
    def get_feature_names(self) -> List[str]:
        return self.feature_names.copy()


class DefectClassifier:
    def __init__(self):
        self.feature_extractor = DefectFeatureExtractor()
        self.class_weights = self._initialize_class_weights()
    
    def _initialize_class_weights(self) -> Dict[DefectType, np.ndarray]:
        weights = {}
        
        for defect_type in DEFECT_TYPES:
            if defect_type == DefectType.NORMAL:
                continue
            
            info = DEFECT_TYPES[defect_type]
            weights[defect_type] = np.array([
                info.get('area_range', (100, 1000))[0],
                info.get('aspect_ratio_range', (1.0, 5.0))[0],
                0.5,
                0.8,
                100,
                50,
                50,
                0.5,
                2.0,
                0.5
            ])
        
        return weights
    
    def classify(
        self,
        defect_mask: np.ndarray,
        image: Optional[np.ndarray] = None
    ) -> Tuple[DefectType, Dict[DefectType, float]]:
        features = self.feature_extractor.extract_features(defect_mask, image)
        
        scores = {}
        for defect_type in [d for d in DefectType if d != DefectType.NORMAL]:
            score = self._compute_type_score(features, defect_type)
            scores[defect_type] = score
        
        total_score = sum(scores.values())
        if total_score > 0:
            normalized_scores = {k: v / total_score for k, v in scores.items()}
        else:
            normalized_scores = {k: 1.0 / len(scores) for k in scores}
        
        if max(normalized_scores.values()) < 0.1:
            return DefectType.UNKNOWN, normalized_scores
        
        predicted_type = max(normalized_scores.items(), key=lambda x: x[1])[0]
        
        return predicted_type, normalized_scores
    
    def _compute_type_score(self, features: np.ndarray, defect_type: DefectType) -> float:
        info = DEFECT_TYPES[defect_type]
        
        score = 0.0
        
        area = features[0]
        area_range = info.get('area_range', (10, 1000))
        if area_range[0] <= area <= area_range[1]:
            score += 0.3
        else:
            score -= 0.2
        
        aspect_ratio = features[1]
        ar_range = info.get('aspect_ratio_range', (1.0, 5.0))
        if ar_range[0] <= aspect_ratio <= ar_range[1]:
            score += 0.25
        else:
            score -= 0.15
        
        typical_shape = info.get('typical_shape', '')
        
        if typical_shape == 'linear':
            if aspect_ratio > 3.0:
                score += 0.2
        
        elif typical_shape == 'circular':
            circularity = features[7]
            if circularity > 0.7:
                score += 0.25
        
        elif typical_shape == 'branching':
            eccentricity = features[9]
            if eccentricity > 0.8 and aspect_ratio > 5.0:
                score += 0.2
        
        elif typical_shape == 'diffuse':
            extent = features[2]
            if extent < 0.3:
                score += 0.2
        
        std_intensity = features[5]
        if defect_type in [DefectType.CORROSION, DefectType.DISCOLORATION]:
            if std_intensity < 30:
                score += 0.15
        
        if defect_type in [DefectType.CRACK, DefectType.SCRATCH]:
            gradient_magnitude = features[6]
            if gradient_magnitude > 50:
                score += 0.15
        
        return max(0.0, score)
    
    @staticmethod
    def get_defect_info(defect_type: DefectType) -> Dict:
        return DEFECT_TYPES.get(defect_type, DEFECT_TYPES[DefectType.UNKNOWN])


import cv2
