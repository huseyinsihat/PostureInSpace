"""
Task-3 zero-shot tracker.

Pipeline:
1) region proposals from detections
2) global embedding top-k
3) local geometric verification
4) fallback full-frame tiling when detection-based regions fail
"""

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


class ZeroShotTracker:
    def __init__(
        self,
        global_descriptor,
        local_matcher,
        top_k_candidates: int = 5,
        confidence_threshold: float = 0.5,
        false_positive_suppression: bool = True,
        enable_fallback_scan: bool = True,
        fallback_tile_sizes: Tuple[int, ...] = (128, 192, 256),
        fallback_stride_ratio: float = 0.5,
        max_fallback_regions: int = 40,
    ):
        self.global_desc = global_descriptor
        self.local_matcher = local_matcher
        self.top_k = top_k_candidates
        self.conf_threshold = confidence_threshold
        self.fp_suppression = false_positive_suppression
        self.enable_fallback_scan = enable_fallback_scan
        self.fallback_tile_sizes = fallback_tile_sizes
        self.fallback_stride_ratio = fallback_stride_ratio
        self.max_fallback_regions = max_fallback_regions

        self.reference_library: Dict[str, Dict] = {}
        self.stats = {
            "total_queries": 0,
            "matches_found": 0,
            "false_positives_filtered": 0,
            "fallback_used": 0,
        }

    def add_reference(
        self,
        reference_id: str,
        reference_image: np.ndarray,
        metadata: Optional[Dict] = None,
    ) -> None:
        embedding = self.global_desc.extract_embedding(reference_image)
        self.reference_library[reference_id] = {
            "image": reference_image,
            "embedding": embedding,
            "metadata": metadata or {},
            "match_count": 0,
        }

    def track_references_in_frame(
        self,
        frame: np.ndarray,
        detections: Optional[List[Dict]] = None,
        return_visualization: bool = False,
    ) -> List[Dict]:
        self.stats["total_queries"] += 1
        if not self.reference_library:
            return []

        regions = []
        if detections:
            regions.extend(self._create_search_regions(frame, detections))

        all_matches = self._match_in_regions(regions)

        if self.enable_fallback_scan and (not all_matches):
            self.stats["fallback_used"] += 1
            fallback_regions = self._create_fallback_regions(frame)
            all_matches.extend(self._match_in_regions(fallback_regions))

        if self.fp_suppression:
            all_matches = self._suppress_false_positives(all_matches)

        if all_matches:
            self.stats["matches_found"] += 1
        return all_matches

    def _match_in_regions(self, regions: List[Dict]) -> List[Dict]:
        all_matches: List[Dict] = []
        for region in regions:
            crop = region["crop"]
            bbox = region["bbox"]
            if crop.size == 0:
                continue
            all_matches.extend(self._two_stage_matching(crop, bbox))
        return all_matches

    def _create_search_regions(self, frame: np.ndarray, detections: List[Dict]) -> List[Dict]:
        regions = []
        frame_h, frame_w = frame.shape[:2]
        for det in detections:
            bbox = det.get("bbox")
            if bbox is None:
                continue
            x1, y1, x2, y2 = map(int, bbox)
            x1 = max(0, min(x1, frame_w - 1))
            y1 = max(0, min(y1, frame_h - 1))
            x2 = max(x1 + 1, min(x2, frame_w))
            y2 = max(y1 + 1, min(y2, frame_h))
            crop = frame[y1:y2, x1:x2]
            regions.append({"bbox": [x1, y1, x2, y2], "crop": crop})
        return regions

    def _create_fallback_regions(self, frame: np.ndarray) -> List[Dict]:
        frame_h, frame_w = frame.shape[:2]
        regions = [{"bbox": [0, 0, frame_w, frame_h], "crop": frame}]

        for tile in self.fallback_tile_sizes:
            stride = max(1, int(tile * self.fallback_stride_ratio))
            for y in range(0, max(1, frame_h - tile + 1), stride):
                for x in range(0, max(1, frame_w - tile + 1), stride):
                    x2 = min(frame_w, x + tile)
                    y2 = min(frame_h, y + tile)
                    if x2 - x < 32 or y2 - y < 32:
                        continue
                    regions.append(
                        {"bbox": [x, y, x2, y2], "crop": frame[y:y2, x:x2]}
                    )
                    if len(regions) >= self.max_fallback_regions:
                        return regions
        return regions

    def _two_stage_matching(
        self, query_image: np.ndarray, query_bbox: Optional[List[float]] = None
    ) -> List[Dict]:
        query_embedding = self.global_desc.extract_embedding(query_image)

        ref_ids = list(self.reference_library.keys())
        ref_embeddings = np.array(
            [self.reference_library[ref_id]["embedding"] for ref_id in ref_ids]
        )
        top_k = self.global_desc.find_top_k_matches(
            query_embedding, ref_embeddings, k=min(self.top_k, len(ref_ids))
        )

        verified_matches: List[Dict] = []
        for idx, global_score in top_k:
            ref_id = ref_ids[idx]
            ref_data = self.reference_library[ref_id]
            local = self.local_matcher.match_and_verify(ref_data["image"], query_image)
            if not local.get("is_match"):
                continue

            combined = 0.5 * float(global_score) + 0.5 * float(local["confidence"])
            if combined < self.conf_threshold:
                continue

            self.reference_library[ref_id]["match_count"] += 1
            verified_matches.append(
                {
                    "reference_id": ref_id,
                    "confidence": combined,
                    "global_score": float(global_score),
                    "local_confidence": float(local["confidence"]),
                    "num_inliers": int(local.get("num_inliers", 0)),
                    "bbox": query_bbox,
                    "local_bbox": local.get("bbox"),
                }
            )

        return verified_matches

    def _suppress_false_positives(self, matches: List[Dict]) -> List[Dict]:
        if len(matches) <= 1:
            return matches

        grouped = defaultdict(list)
        for match in matches:
            grouped[match["reference_id"]].append(match)

        filtered = []
        for ref_id, group in grouped.items():
            if len(group) == 1:
                filtered.append(group[0])
            else:
                best = max(group, key=lambda item: item["confidence"])
                filtered.append(best)
                self.stats["false_positives_filtered"] += len(group) - 1
        return filtered

    def get_statistics(self) -> Dict:
        stats = self.stats.copy()
        stats["num_references"] = len(self.reference_library)
        stats["reference_statistics"] = {
            ref_id: {"match_count": ref_data["match_count"]}
            for ref_id, ref_data in self.reference_library.items()
        }
        stats["match_rate"] = (
            stats["matches_found"] / stats["total_queries"]
            if stats["total_queries"] > 0
            else 0.0
        )
        return stats

    def reset(self) -> None:
        self.reference_library.clear()
        self.stats = {
            "total_queries": 0,
            "matches_found": 0,
            "false_positives_filtered": 0,
            "fallback_used": 0,
        }
