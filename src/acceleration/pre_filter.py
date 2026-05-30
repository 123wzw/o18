import cv2
import numpy as np
from typing import Tuple, Optional, Dict, List
from skimage import exposure, restoration
from scipy import ndimage


class EdgeDetector:
    def __init__(
        self,
        low_threshold: int = 50,
        high_threshold: int = 150,
        aperture_size: int = 3,
        l2_gradient: bool = True
    ):
        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.aperture_size = aperture_size
        self.l2_gradient = l2_gradient
        
    def detect(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        edges = cv2.Canny(
            gray,
            self.low_threshold,
            self.high_threshold,
            apertureSize=self.aperture_size,
            L2gradient=self.l2_gradient
        )
        
        return edges
    
    def detect_multi_scale(self, image: np.ndarray, scales: List[float] = [0.5, 1.0, 2.0]) -> np.ndarray:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        combined_edges = np.zeros_like(gray, dtype=np.uint8)
        
        for scale in scales:
            if scale != 1.0:
                scaled = cv2.resize(gray, None, fx=scale, fy=scale)
            else:
                scaled = gray
            
            edges = cv2.Canny(
                scaled,
                self.low_threshold,
                self.high_threshold,
                apertureSize=self.aperture_size,
                L2gradient=self.l2_gradient
            )
            
            if scale != 1.0:
                edges = cv2.resize(edges, (gray.shape[1], gray.shape[0]))
            
            combined_edges = cv2.bitwise_or(combined_edges, edges)
        
        return combined_edges
    
    def update_thresholds(self, low: int, high: int):
        self.low_threshold = max(0, min(255, low))
        self.high_threshold = max(0, min(255, high))


class IlluminationNormalizer:
    def __init__(
        self,
        method: str = 'clahe',
        clip_limit: float = 2.0,
        grid_size: Tuple[int, int] = (8, 8)
    ):
        self.method = method
        self.clip_limit = clip_limit
        self.grid_size = grid_size
        
        if method == 'clahe':
            self.clahe = cv2.createCLAHE(
                clipLimit=clip_limit,
                tileGridSize=grid_size
            )
        else:
            self.clahe = None
    
    def normalize(self, image: np.ndarray) -> np.ndarray:
        if self.method == 'clahe':
            return self._normalize_clahe(image)
        elif self.method == 'retinex':
            return self._normalize_retinex(image)
        elif self.method == 'gamma':
            return self._normalize_gamma(image)
        elif self.method == 'histogram':
            return self._normalize_histogram(image)
        else:
            return image
    
    def _normalize_clahe(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            
            l_norm = self.clahe.apply(l)
            
            lab_norm = cv2.merge((l_norm, a, b))
            result = cv2.cvtColor(lab_norm, cv2.COLOR_LAB2RGB)
        else:
            result = self.clahe.apply(image)
        
        return result
    
    def _normalize_retinex(self, image: np.ndarray, sigma_list: List[int] = [15, 80, 250]) -> np.ndarray:
        image_float = image.astype(np.float32) / 255.0
        
        if len(image.shape) == 3:
            result = np.zeros_like(image_float)
            for channel in range(3):
                result[..., channel] = self._single_scale_retinex(image_float[..., channel], sigma_list)
        else:
            result = self._single_scale_retinex(image_float, sigma_list)
        
        result = np.clip(result * 255, 0, 255).astype(np.uint8)
        return result
    
    def _single_scale_retinex(self, img: np.ndarray, sigma_list: List[int]) -> np.ndarray:
        img_log = np.log(img + 1e-6)
        result = np.zeros_like(img)
        
        for sigma in sigma_list:
            img_blur = ndimage.gaussian_filter(img, sigma=sigma)
            img_blur_log = np.log(img_blur + 1e-6)
            result += img_log - img_blur_log
        
        result /= len(sigma_list)
        result = (result - result.min()) / (result.max() - result.min() + 1e-8)
        
        return result
    
    def _normalize_gamma(self, image: np.ndarray, gamma: float = 1.2) -> np.ndarray:
        inv_gamma = 1.0 / gamma
        table = np.array([
            ((i / 255.0) ** inv_gamma) * 255
            for i in np.arange(0, 256)
        ]).astype(np.uint8)
        
        return cv2.LUT(image, table)
    
    def _normalize_histogram(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            
            l_norm = cv2.equalizeHist(l)
            
            lab_norm = cv2.merge((l_norm, a, b))
            result = cv2.cvtColor(lab_norm, cv2.COLOR_LAB2RGB)
        else:
            result = cv2.equalizeHist(image)
        
        return result


class ROISelector:
    def __init__(self, margin_ratio: float = 0.1):
        self.margin_ratio = margin_ratio
    
    def select_from_edges(self, edge_map: np.ndarray) -> Tuple[int, int, int, int]:
        rows = np.any(edge_map, axis=1)
        cols = np.any(edge_map, axis=0)
        
        if not np.any(rows) or not np.any(cols):
            h, w = edge_map.shape
            return 0, 0, h, w
        
        top, bottom = np.where(rows)[0][[0, -1]]
        left, right = np.where(cols)[0][[0, -1]]
        
        h, w = edge_map.shape
        margin_h = int((bottom - top) * self.margin_ratio)
        margin_w = int((right - left) * self.margin_ratio)
        
        top = max(0, top - margin_h)
        bottom = min(h, bottom + margin_h + 1)
        left = max(0, left - margin_w)
        right = min(w, right + margin_w + 1)
        
        return top, bottom, left, right
    
    def crop_image(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        top, bottom, left, right = bbox
        return image[top:bottom, left:right]


class ImagePreprocessor:
    def __init__(
        self,
        enable_illumination: bool = True,
        enable_edge_detection: bool = True,
        enable_roi_crop: bool = True,
        illumination_method: str = 'clahe',
        edge_low_threshold: int = 50,
        edge_high_threshold: int = 150
    ):
        self.enable_illumination = enable_illumination
        self.enable_edge_detection = enable_edge_detection
        self.enable_roi_crop = enable_roi_crop
        
        self.normalizer = IlluminationNormalizer(method=illumination_method)
        self.edge_detector = EdgeDetector(
            low_threshold=edge_low_threshold,
            high_threshold=edge_high_threshold
        )
        self.roi_selector = ROISelector()
        
        self.stats = {
            'original_size': None,
            'roi_size': None,
            'reduction_ratio': 0.0,
            'processing_time': 0.0
        }
    
    def process(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        import time
        start_time = time.time()
        
        result = {
            'original': image.copy(),
            'normalized': None,
            'edges': None,
            'roi_bbox': None,
            'roi_image': None,
            'roi_edges': None
        }
        
        self.stats['original_size'] = image.shape[:2]
        
        if self.enable_illumination:
            normalized = self.normalizer.normalize(image)
            result['normalized'] = normalized
        else:
            normalized = image
        
        if self.enable_edge_detection:
            edges = self.edge_detector.detect(normalized)
            result['edges'] = edges
        else:
            edges = None
        
        if self.enable_roi_crop and edges is not None:
            bbox = self.roi_selector.select_from_edges(edges)
            result['roi_bbox'] = bbox
            
            top, bottom, left, right = bbox
            result['roi_image'] = normalized[top:bottom, left:right]
            result['roi_edges'] = edges[top:bottom, left:right]
            
            self.stats['roi_size'] = (bottom - top, right - left)
            orig_area = self.stats['original_size'][0] * self.stats['original_size'][1]
            roi_area = self.stats['roi_size'][0] * self.stats['roi_size'][1]
            self.stats['reduction_ratio'] = 1.0 - (roi_area / orig_area)
        
        self.stats['processing_time'] = (time.time() - start_time) * 1000
        
        return result
    
    def get_roi_mask(
        self,
        image_shape: Tuple[int, int],
        bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        mask = np.zeros(image_shape, dtype=np.uint8)
        top, bottom, left, right = bbox
        mask[top:bottom, left:right] = 1
        return mask
    
    def update_edge_thresholds(self, low: int, high: int):
        self.edge_detector.update_thresholds(low, high)
    
    def set_illumination_method(self, method: str):
        self.normalizer = IlluminationNormalizer(method=method)
    
    def get_stats(self) -> Dict:
        return self.stats.copy()


class DefectCandidateExtractor:
    def __init__(
        self,
        min_area: int = 10,
        max_area: int = 10000,
        gaussian_kernel: int = 5
    ):
        self.min_area = min_area
        self.max_area = max_area
        self.gaussian_kernel = gaussian_kernel
    
    def extract_candidates(
        self,
        image: np.ndarray,
        reference_image: Optional[np.ndarray] = None
    ) -> List[Tuple[int, int, int, int]]:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image
        
        if reference_image is not None:
            if len(reference_image.shape) == 3:
                ref_gray = cv2.cvtColor(reference_image, cv2.COLOR_RGB2GRAY)
            else:
                ref_gray = reference_image
            
            diff = cv2.absdiff(gray, ref_gray)
            _, binary = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
        else:
            binary = self._detect_anomalies(gray)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_area <= area <= self.max_area:
                x, y, w, h = cv2.boundingRect(contour)
                candidates.append((y, y + h, x, x + w))
        
        return candidates
    
    def _detect_anomalies(self, gray: np.ndarray) -> np.ndarray:
        blurred = cv2.GaussianBlur(gray, (self.gaussian_kernel, self.gaussian_kernel), 0)
        
        local_mean = cv2.boxFilter(blurred, -1, (15, 15))
        local_var = cv2.boxFilter(blurred ** 2, -1, (15, 15)) - local_mean ** 2
        local_std = np.sqrt(local_var + 1e-6)
        
        z_score = np.abs(blurred - local_mean) / (local_std + 1e-6)
        
        binary = (z_score > 2.0).astype(np.uint8) * 255
        
        return binary


class FastPipeline:
    def __init__(self, preprocessor: ImagePreprocessor, candidate_extractor: DefectCandidateExtractor):
        self.preprocessor = preprocessor
        self.candidate_extractor = candidate_extractor
    
    def run(self, image: np.ndarray, reference_image: Optional[np.ndarray] = None) -> Dict:
        preprocess_result = self.preprocessor.process(image)
        
        if preprocess_result['roi_image'] is not None:
            target_image = preprocess_result['roi_image']
            if reference_image is not None:
                bbox = preprocess_result['roi_bbox']
                top, bottom, left, right = bbox
                ref_roi = reference_image[top:bottom, left:right]
            else:
                ref_roi = None
        else:
            target_image = image
            ref_roi = reference_image
        
        candidates = self.candidate_extractor.extract_candidates(target_image, ref_roi)
        
        return {
            **preprocess_result,
            'candidates': candidates,
            'num_candidates': len(candidates)
        }
