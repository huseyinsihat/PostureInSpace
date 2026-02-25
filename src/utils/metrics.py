"""
Performance metrics used by Task-1/2/3 evaluation and local benchmarking.
"""

from typing import Dict, List, Tuple

import numpy as np


class Metrics:
    @staticmethod
    def calculate_iou(bbox1: List[float], bbox2: List[float]) -> float:
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2

        intersect_xmin = max(x1_min, x2_min)
        intersect_ymin = max(y1_min, y2_min)
        intersect_xmax = min(x1_max, x2_max)
        intersect_ymax = min(y1_max, y2_max)

        intersect_w = max(0.0, intersect_xmax - intersect_xmin)
        intersect_h = max(0.0, intersect_ymax - intersect_ymin)
        intersect_area = intersect_w * intersect_h

        bbox1_area = max(0.0, x1_max - x1_min) * max(0.0, y1_max - y1_min)
        bbox2_area = max(0.0, x2_max - x2_min) * max(0.0, y2_max - y2_min)
        union_area = bbox1_area + bbox2_area - intersect_area

        if union_area <= 0.0:
            return 0.0
        return float(intersect_area / union_area)

    @staticmethod
    def calculate_translation_error(
        predicted: Tuple[float, float, float],
        ground_truth: Tuple[float, float, float],
    ) -> float:
        pred = np.array(predicted, dtype=np.float64)
        gt = np.array(ground_truth, dtype=np.float64)
        return float(np.linalg.norm(pred - gt))

    @staticmethod
    def calculate_average_translation_error(
        predicted_series: List[Tuple[float, float, float]],
        ground_truth_series: List[Tuple[float, float, float]],
    ) -> float:
        if not predicted_series or not ground_truth_series:
            return 0.0
        n = min(len(predicted_series), len(ground_truth_series))
        errors = [
            Metrics.calculate_translation_error(predicted_series[i], ground_truth_series[i])
            for i in range(n)
        ]
        return float(np.mean(errors))

    @staticmethod
    def calculate_average_precision(
        detections: List[Dict],
        ground_truths: List[Dict],
        iou_threshold: float = 0.5,
    ) -> float:
        if not ground_truths or not detections:
            return 0.0

        detections = sorted(
            detections,
            key=lambda item: item.get("confidence", 0.0),
            reverse=True,
        )
        gt_matched = [False] * len(ground_truths)
        tp, fp = [], []

        for det in detections:
            det_bbox = det["bbox"]
            det_class = det["class"]
            best_iou = 0.0
            best_idx = -1

            for idx, gt in enumerate(ground_truths):
                if gt_matched[idx]:
                    continue
                if gt["class"] != det_class:
                    continue

                iou = Metrics.calculate_iou(det_bbox, gt["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_iou >= iou_threshold and best_idx >= 0:
                tp.append(1)
                fp.append(0)
                gt_matched[best_idx] = True
            else:
                tp.append(0)
                fp.append(1)

        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        recalls = tp_cumsum / len(ground_truths)
        precisions = tp_cumsum / np.maximum(tp_cumsum + fp_cumsum, 1e-9)

        ap = 0.0
        for threshold in np.linspace(0, 1, 11):
            indices = np.where(recalls >= threshold)[0]
            precision = np.max(precisions[indices]) if len(indices) > 0 else 0.0
            ap += precision / 11.0
        return float(ap)

    @staticmethod
    def calculate_map(
        all_detections: Dict[str, List[Dict]],
        all_ground_truths: Dict[str, List[Dict]],
        iou_threshold: float = 0.5,
    ) -> Dict[str, float]:
        class_scores: Dict[str, float] = {}
        for class_name, class_ground_truths in all_ground_truths.items():
            class_scores[class_name] = Metrics.calculate_average_precision(
                detections=all_detections.get(class_name, []),
                ground_truths=class_ground_truths,
                iou_threshold=iou_threshold,
            )
        class_scores["mAP"] = (
            float(np.mean(list(class_scores.values()))) if class_scores else 0.0
        )
        return class_scores

    @staticmethod
    def calculate_reference_matching_metrics(
        predicted_matches: List[Dict],
        ground_truth_matches: List[Dict],
        iou_threshold: float = 0.5,
    ) -> Dict[str, float]:
        if not ground_truth_matches and not predicted_matches:
            return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
        if not predicted_matches:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
        if not ground_truth_matches:
            return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

        matched_gt = set()
        tp = 0
        fp = 0

        for pred in predicted_matches:
            pred_id = pred.get("reference_id")
            pred_bbox = pred.get("bbox")
            best_idx = None
            best_iou = 0.0
            for idx, gt in enumerate(ground_truth_matches):
                if idx in matched_gt:
                    continue
                if gt.get("reference_id") != pred_id:
                    continue
                gt_bbox = gt.get("bbox")
                if pred_bbox is None or gt_bbox is None:
                    continue
                iou = Metrics.calculate_iou(pred_bbox, gt_bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = idx

            if best_idx is not None and best_iou >= iou_threshold:
                tp += 1
                matched_gt.add(best_idx)
            else:
                fp += 1

        fn = len(ground_truth_matches) - len(matched_gt)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = (2 * precision * recall) / max(precision + recall, 1e-9)

        return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}
