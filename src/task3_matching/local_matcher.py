"""
GÖREV 3: Local Matcher - SuperPoint/LightGlue/SIFT
TEKNOFEST 2026 - Havacılıkta Yapay Zeka

Amaç: Global descriptor'dan gelen adayları doğrulama
Metod:
1. Local feature matching
2. Geometrik doğrulama (RANSAC)
3. False-positive filtreleme

Bu, iki aşamalı yaklaşımın 2. aşamasıdır.
"""

import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional


class LocalMatcher:
    """
    Local feature matching + geometrik doğrulama
    SuperPoint/SIFT + RANSAC
    """
    
    def __init__(
        self,
        feature_type: str = "SIFT",  # "SIFT", "ORB", "AKAZE"
        max_features: int = 1000,
        match_threshold: float = 0.75,  # Lowe's ratio
        ransac_threshold: float = 5.0,  # Piksel
        min_matches: int = 10           # Minimum eşleşme sayısı
    ):
        """
        Args:
            feature_type: Özellik tipi
            max_features: Maksimum özellik sayısı
            match_threshold: Lowe's ratio threshold
            ransac_threshold: RANSAC inlier eşiği
            min_matches: Minimum geçerli eşleşme
        """
        self.feature_type = feature_type
        self.max_features = max_features
        self.match_threshold = match_threshold
        self.ransac_threshold = ransac_threshold
        self.min_matches = min_matches
        
        # Feature detector
        self.detector = self._create_detector()
        
        # Matcher
        self.matcher = self._create_matcher()
        
        print(f"✓ Local Matcher oluşturuldu: {feature_type}")
    
    def _create_detector(self):
        """Feature detector oluştur"""
        if self.feature_type == "SIFT":
            return cv2.SIFT_create(nfeatures=self.max_features)
        elif self.feature_type == "ORB":
            return cv2.ORB_create(nfeatures=self.max_features)
        elif self.feature_type == "AKAZE":
            return cv2.AKAZE_create()
        else:
            raise ValueError(f"Desteklenmeyen feature tipi: {self.feature_type}")
    
    def _create_matcher(self):
        """Feature matcher oluştur"""
        if self.feature_type in ["ORB", "AKAZE"]:
            # Binary descriptor (Hamming distance)
            return cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            # Float descriptor (L2 distance)
            return cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)
    
    def match_and_verify(
        self,
        reference_image: np.ndarray,
        query_image: np.ndarray,
        return_visualization: bool = False
    ) -> Dict:
        """
        Referans ve query görüntüsü arasında eşleştir ve doğrula
        
        Args:
            reference_image: Referans görüntü (RGB)
            query_image: Query görüntü (RGB)
            return_visualization: Görselleştirme döndür
            
        Returns:
            Dict: {
                'is_match': bool,
                'confidence': float,
                'num_inliers': int,
                'homography': np.ndarray (opsiyonel),
                'bbox': List[float] (opsiyonel),
                'visualization': np.ndarray (opsiyonel)
            }
        """
        # Gri seviyeye çevir
        ref_gray = self._to_gray(reference_image)
        query_gray = self._to_gray(query_image)
        
        # Feature detection
        ref_kp, ref_desc = self.detector.detectAndCompute(ref_gray, None)
        query_kp, query_desc = self.detector.detectAndCompute(query_gray, None)
        
        if ref_desc is None or query_desc is None:
            return self._empty_result()
        
        if len(ref_kp) < self.min_matches or len(query_kp) < self.min_matches:
            return self._empty_result()
        
        # Feature matching
        good_matches = self._match_features(ref_desc, query_desc)
        
        if len(good_matches) < self.min_matches:
            return self._empty_result()
        
        # Geometrik doğrulama (RANSAC)
        result = self._geometric_verification(
            ref_kp, query_kp, good_matches,
            reference_image.shape, query_image.shape
        )
        
        # Görselleştirme
        if return_visualization and result['is_match']:
            vis = self._visualize_matches(
                reference_image, query_image,
                ref_kp, query_kp, good_matches,
                result.get('homography')
            )
            result['visualization'] = vis
        
        return result
    
    def _to_gray(self, image: np.ndarray) -> np.ndarray:
        """RGB'yi gri seviyeye çevir"""
        if len(image.shape) == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    
    def _match_features(
        self,
        desc1: np.ndarray,
        desc2: np.ndarray
    ) -> List:
        """
        Feature eşleştirme (Lowe's ratio test)
        
        Args:
            desc1, desc2: Descriptor dizileri
            
        Returns:
            List: İyi eşleşmeler
        """
        # KNN matching (k=2)
        matches = self.matcher.knnMatch(desc1, desc2, k=2)
        
        # Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < self.match_threshold * n.distance:
                    good_matches.append(m)
        
        return good_matches
    
    def _geometric_verification(
        self,
        ref_kp: List,
        query_kp: List,
        matches: List,
        ref_shape: Tuple,
        query_shape: Tuple
    ) -> Dict:
        """
        RANSAC ile geometrik doğrulama
        
        Args:
            ref_kp, query_kp: Keypoint'ler
            matches: Eşleşmeler
            ref_shape, query_shape: Görüntü boyutları
            
        Returns:
            Dict: Doğrulama sonucu
        """
        # Nokta koordinatları
        ref_pts = np.float32([ref_kp[m.queryIdx].pt for m in matches])
        query_pts = np.float32([query_kp[m.trainIdx].pt for m in matches])
        
        # RANSAC ile homography
        H, mask = cv2.findHomography(
            ref_pts, query_pts,
            cv2.RANSAC,
            self.ransac_threshold
        )
        
        if H is None:
            return self._empty_result()
        
        # Inlier sayısı
        num_inliers = int(mask.sum())
        
        # Güven skoru
        confidence = num_inliers / len(matches) if len(matches) > 0 else 0.0
        
        # Eşleşme kararı
        is_match = (
            num_inliers >= self.min_matches and
            confidence >= 0.3  # Minimum %30 inlier oranı
        )
        
        result = {
            'is_match': is_match,
            'confidence': confidence,
            'num_inliers': num_inliers,
            'num_matches': len(matches),
            'homography': H
        }
        
        # Eşleşme varsa bbox hesapla
        if is_match:
            bbox = self._compute_bbox(H, ref_shape, query_shape)
            result['bbox'] = bbox
        
        return result
    
    def _compute_bbox(
        self,
        homography: np.ndarray,
        ref_shape: Tuple,
        query_shape: Tuple
    ) -> Optional[List[float]]:
        """
        Homography kullanarak query görüntüsündeki bbox hesapla
        
        Args:
            homography: 3x3 homography matrix
            ref_shape: Referans görüntü boyutu
            query_shape: Query görüntü boyutu
            
        Returns:
            List[float]: [x1, y1, x2, y2] veya None
        """
        h, w = ref_shape[:2]
        
        # Referans görüntünün köşeleri
        corners = np.float32([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ]).reshape(-1, 1, 2)
        
        # Transform ile query'ye project et
        try:
            transformed_corners = cv2.perspectiveTransform(corners, homography)
            
            # Bbox hesapla (min/max)
            x_coords = transformed_corners[:, 0, 0]
            y_coords = transformed_corners[:, 0, 1]
            
            x1, x2 = float(x_coords.min()), float(x_coords.max())
            y1, y2 = float(y_coords.min()), float(y_coords.max())
            
            # Sınırları kontrol et
            query_h, query_w = query_shape[:2]
            x1 = max(0, min(x1, query_w))
            x2 = max(0, min(x2, query_w))
            y1 = max(0, min(y1, query_h))
            y2 = max(0, min(y2, query_h))
            
            # Geçerli bbox kontrolü
            if x2 > x1 and y2 > y1:
                return [x1, y1, x2, y2]
            
        except cv2.error:
            pass
        
        return None
    
    def _empty_result(self) -> Dict:
        """Boş sonuç döndür"""
        return {
            'is_match': False,
            'confidence': 0.0,
            'num_inliers': 0,
            'num_matches': 0
        }
    
    def _visualize_matches(
        self,
        ref_image: np.ndarray,
        query_image: np.ndarray,
        ref_kp: List,
        query_kp: List,
        matches: List,
        homography: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Eşleşmeleri görselleştir
        
        Args:
            ref_image, query_image: Görüntüler
            ref_kp, query_kp: Keypoint'ler
            matches: Eşleşmeler
            homography: Homography (opsiyonel)
            
        Returns:
            np.ndarray: Görselleştirilmiş görüntü
        """
        # Eşleşmeleri çiz
        vis = cv2.drawMatches(
            ref_image, ref_kp,
            query_image, query_kp,
            matches[:50],  # İlk 50 eşleşme
            None,
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )
        
        # Homography varsa bbox çiz
        if homography is not None:
            h, w = ref_image.shape[:2]
            corners = np.float32([
                [0, 0], [w, 0], [w, h], [0, h]
            ]).reshape(-1, 1, 2)
            
            try:
                transformed = cv2.perspectiveTransform(corners, homography)
                transformed = transformed.reshape(-1, 2).astype(np.int32)
                
                # Offset (query görüntüsü sağda)
                transformed[:, 0] += w
                
                # Polygon çiz
                cv2.polylines(
                    vis, [transformed], True, (0, 255, 0), 3
                )
            except cv2.error:
                pass
        
        return vis


# Kullanım örneği
if __name__ == "__main__":
    # Matcher oluştur
    matcher = LocalMatcher(
        feature_type="SIFT",
        max_features=1000,
        match_threshold=0.75,
        min_matches=10
    )
    
    # Test görüntüleri
    print("\n=== Eşleştirme Testi ===")
    
    # Aynı görüntüyü hafif dönüştürerek test et
    ref_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Query: Hafif rotasyon + gürültü
    M = cv2.getRotationMatrix2D((320, 240), 10, 1.0)
    query_image = cv2.warpAffine(ref_image, M, (640, 480))
    query_image = cv2.add(query_image, np.random.randint(-10, 10, query_image.shape, dtype=np.int16).astype(np.uint8))
    
    # Eşleştir
    result = matcher.match_and_verify(ref_image, query_image)
    
    print(f"Eşleşme: {result['is_match']}")
    print(f"Güven: {result['confidence']:.2%}")
    print(f"Inlier: {result['num_inliers']}/{result.get('num_matches', 0)}")
    
    if result.get('bbox'):
        print(f"Bbox: {result['bbox']}")
