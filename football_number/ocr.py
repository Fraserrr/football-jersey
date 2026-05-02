from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .config import JerseyOcrConfig
from .team_color import crop_relative


@dataclass(frozen=True)
class OcrPrediction:
    text: str
    confidence: float
    digit_confidences: list[float]
    method: str = "template"


class TemplateDigitRecognizer:
    def __init__(self, config: JerseyOcrConfig) -> None:
        self.config = config
        self.template_size = (32, 48)
        self.templates = self._build_templates()
        self._template_labels, self._template_matrix, self._template_centered, self._template_norms = self._build_template_index()
        self._torch = None
        self._template_tensor = None
        self._template_centered_tensor = None
        self._template_norms_tensor = None
        self._device = "cpu"
        self._init_accelerator()

    def recognize_player_crop(self, frame: np.ndarray, bbox_xyxy: list[float]) -> OcrPrediction | None:
        candidates: list[OcrPrediction] = []
        seen_windows: set[tuple[float, float, float, float]] = set()
        for x1, y1, x2, y2 in self.config.crop_windows:
            seen_windows.add((x1, y1, x2, y2))
            crop = crop_relative(frame, bbox_xyxy, (x1, x2), (y1, y2))
            if crop is None:
                continue
            prediction = self.recognize_crop(crop)
            if prediction is not None:
                if prediction.confidence >= self.config.early_accept_confidence:
                    return prediction
                candidates.append(prediction)
        torso_window = (
            self.config.torso_x_range[0],
            self.config.torso_y_range[0],
            self.config.torso_x_range[1],
            self.config.torso_y_range[1],
        )
        if torso_window not in seen_windows:
            crop = crop_relative(frame, bbox_xyxy, self.config.torso_x_range, self.config.torso_y_range)
        else:
            crop = None
        if crop is not None:
            prediction = self.recognize_crop(crop)
            if prediction is not None:
                candidates.append(prediction)
        if not candidates:
            return None
        return max(candidates, key=lambda item: item.confidence)

    def recognize_crop(self, crop_bgr: np.ndarray) -> OcrPrediction | None:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        scale = max(2.0, float(self.config.resize_long_side) / max(gray.shape[:2]))
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        gray = clahe.apply(gray)
        crop_bgr = cv2.resize(crop_bgr, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_CUBIC)

        candidates: list[OcrPrediction] = []
        for method, binary in self._threshold_variants(gray, crop_bgr, fallback=False):
            prediction = self._recognize_binary(binary, method=method)
            if prediction is not None:
                if prediction.confidence >= self.config.early_accept_confidence:
                    return prediction
                candidates.append(prediction)
        if candidates:
            best = max(candidates, key=lambda item: item.confidence)
            if best.confidence >= self.config.min_digit_confidence:
                return best

        for method, binary in self._threshold_variants(gray, crop_bgr, fallback=True):
            prediction = self._recognize_binary(binary, method=method)
            if prediction is not None:
                candidates.append(prediction)
        if not candidates:
            return None
        best = max(candidates, key=lambda item: item.confidence)
        return best if best.confidence >= self.config.min_digit_confidence else None

    def _threshold_variants(self, gray: np.ndarray, crop_bgr: np.ndarray, *, fallback: bool) -> list[tuple[str, np.ndarray]]:
        variants: list[tuple[str, np.ndarray]] = []

        if not fallback:
            hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
            saturation = hsv[:, :, 1]
            value = hsv[:, :, 2]
            white_mask = ((saturation < 95) & (value > 105) & (gray > np.percentile(gray, 58))).astype(np.uint8) * 255
            variants.append(("white_hsv", self._clean_binary(white_mask)))

            top_hat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
            top_hat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, top_hat_kernel)
            _, top_hat_binary = cv2.threshold(top_hat, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            variants.append(("top_hat", self._clean_binary(top_hat_binary)))
            return variants

        for mode in (cv2.THRESH_BINARY, cv2.THRESH_BINARY_INV):
            _, otsu = cv2.threshold(gray, 0, 255, mode | cv2.THRESH_OTSU)
            variants.append(("otsu" if mode == cv2.THRESH_BINARY else "otsu_inv", self._clean_binary(otsu)))
        adaptive = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            21,
            5,
        )
        variants.append(("adaptive_inv", self._clean_binary(adaptive)))
        return variants

    def _clean_binary(self, binary: np.ndarray) -> np.ndarray:
        kernel = np.ones((2, 2), dtype=np.uint8)
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel, iterations=2)
        return cleaned

    def _recognize_binary(self, binary: np.ndarray, *, method: str) -> OcrPrediction | None:
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes: list[tuple[int, int, int, int]] = []
        image_area = binary.shape[0] * binary.shape[1]
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = w * h
            if area < image_area * 0.0012:
                continue
            if h < binary.shape[0] * 0.13 or h > binary.shape[0] * 0.92:
                continue
            if w < binary.shape[1] * 0.012 or w > binary.shape[1] * 0.78:
                continue
            aspect = w / max(h, 1)
            if aspect < 0.05 or aspect > 1.28:
                continue
            boxes.append((x, y, w, h))

        if not boxes:
            return None
        boxes = self._split_wide_boxes(binary, self._merge_boxes(boxes))
        boxes = sorted(boxes, key=lambda item: self._box_score(binary, item), reverse=True)
        max_digits = 2 if self.config.allow_two_digit_numbers else 1
        boxes = sorted(boxes[:max_digits], key=lambda item: item[0])
        boxes = self._filter_aligned_boxes(boxes)

        text_parts: list[str] = []
        confidences: list[float] = []
        for box in boxes:
            x, y, w, h = box
            pad_x = max(2, int(w * 0.18))
            pad_y = max(2, int(h * 0.12))
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(binary.shape[1], x + w + pad_x)
            y2 = min(binary.shape[0], y + h + pad_y)
            digit_image = binary[y1:y2, x1:x2]
            digit, confidence = self._classify_digit(digit_image)
            confidence *= self._box_score(binary, box)
            if confidence < self.config.min_digit_confidence:
                continue
            text_parts.append(digit)
            confidences.append(confidence)

        if not text_parts:
            return None
        text = "".join(text_parts)
        number_bonus = 1.06 if len(text) == 2 else 1.0
        confidence = min(1.0, float(np.mean(confidences)) * number_bonus)
        return OcrPrediction(text=text, confidence=confidence, digit_confidences=confidences, method=method)

    def _merge_boxes(self, boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        if len(boxes) < 2:
            return boxes
        boxes = sorted(boxes, key=lambda item: item[0])
        merged: list[tuple[int, int, int, int]] = []
        for box in boxes:
            if not merged:
                merged.append(box)
                continue
            px, py, pw, ph = merged[-1]
            x, y, w, h = box
            gap = x - (px + pw)
            vertical_overlap = min(py + ph, y + h) - max(py, y)
            if gap <= max(2, int(min(pw, w) * 0.12)) and vertical_overlap > min(ph, h) * 0.45:
                nx1 = min(px, x)
                ny1 = min(py, y)
                nx2 = max(px + pw, x + w)
                ny2 = max(py + ph, y + h)
                merged[-1] = (nx1, ny1, nx2 - nx1, ny2 - ny1)
            else:
                merged.append(box)
        return merged

    def _split_wide_boxes(self, binary: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        output: list[tuple[int, int, int, int]] = []
        for x, y, w, h in boxes:
            aspect = w / max(h, 1)
            if not self.config.allow_two_digit_numbers or aspect < 0.52:
                output.append((x, y, w, h))
                continue
            roi = binary[y : y + h, x : x + w]
            projection = np.sum(roi > 0, axis=0).astype(np.float32)
            if projection.size < 8:
                output.append((x, y, w, h))
                continue
            start = max(2, int(w * 0.35))
            end = min(w - 2, int(w * 0.65))
            if end <= start:
                output.append((x, y, w, h))
                continue
            split = int(start + np.argmin(projection[start:end]))
            if projection[split] > max(1.0, float(np.max(projection)) * 0.42):
                output.append((x, y, w, h))
                continue
            left_w = split
            right_w = w - split
            if left_w >= 3 and right_w >= 3:
                output.append((x, y, left_w, h))
                output.append((x + split, y, right_w, h))
            else:
                output.append((x, y, w, h))
        return output

    def _filter_aligned_boxes(self, boxes: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int]]:
        if len(boxes) <= 1:
            return boxes
        if len(boxes) > 2:
            boxes = boxes[:2]
        centers_y = [y + h / 2.0 for _, y, _, h in boxes]
        heights = [h for _, _, _, h in boxes]
        if max(centers_y) - min(centers_y) > max(heights) * 0.55:
            return [max(boxes, key=lambda item: item[2] * item[3])]
        return boxes

    def _box_score(self, binary: np.ndarray, box: tuple[int, int, int, int]) -> float:
        x, y, w, h = box
        image_h, image_w = binary.shape[:2]
        center_x = (x + w / 2.0) / max(image_w, 1)
        center_y = (y + h / 2.0) / max(image_h, 1)
        centrality = 1.0 - min(1.0, abs(center_x - 0.5) * 1.35 + abs(center_y - 0.45) * 0.75)
        height_score = min(1.0, h / max(image_h * 0.28, 1.0))
        aspect = w / max(h, 1)
        aspect_score = 1.0 - min(1.0, abs(aspect - 0.38) / 0.75)
        roi = binary[y : y + h, x : x + w]
        density = float(np.mean(roi > 0)) if roi.size else 0.0
        density_score = 1.0 - min(1.0, abs(density - 0.36) / 0.36)
        return max(0.35, 0.34 * centrality + 0.28 * height_score + 0.20 * aspect_score + 0.18 * density_score)

    def _classify_digit(self, digit_image: np.ndarray) -> tuple[str, float]:
        normalized = self._normalize_digit(digit_image)
        if self._template_tensor is not None:
            best_digit, best_score = self._classify_digit_torch(normalized)
        else:
            best_digit, best_score = self._classify_digit_numpy(normalized)
        confidence = max(0.0, min(1.0, (best_score + 1.0) / 2.0))
        return best_digit, confidence

    def _classify_digit_numpy(self, normalized: np.ndarray) -> tuple[str, float]:
        vector = normalized.reshape(1, -1).astype(np.float32) / 255.0
        centered = vector - np.mean(vector, axis=1, keepdims=True)
        norm = np.linalg.norm(centered, axis=1, keepdims=True)
        corr = (centered @ self._template_centered.T) / np.maximum(norm * self._template_norms.reshape(1, -1), 1e-6)
        diff = 1.0 - np.mean(np.abs(vector - self._template_matrix), axis=1, keepdims=True).T
        scores = (0.72 * corr.reshape(-1)) + (0.28 * diff.reshape(-1))
        scores = np.nan_to_num(scores, nan=-1.0, posinf=-1.0, neginf=-1.0)
        best_index = int(np.argmax(scores))
        return self._template_labels[best_index], float(scores[best_index])

    def _classify_digit_torch(self, normalized: np.ndarray) -> tuple[str, float]:
        torch = self._torch
        if torch is None:
            return self._classify_digit_numpy(normalized)
        with torch.inference_mode():
            vector = torch.from_numpy(normalized.reshape(1, -1).astype(np.float32) / 255.0).to(self._device)
            centered = vector - torch.mean(vector, dim=1, keepdim=True)
            norm = torch.linalg.vector_norm(centered, dim=1, keepdim=True).clamp_min(1e-6)
            corr = (centered @ self._template_centered_tensor.T) / (norm * self._template_norms_tensor.reshape(1, -1)).clamp_min(1e-6)
            diff = 1.0 - torch.mean(torch.abs(vector - self._template_tensor), dim=1)
            scores = (0.72 * corr.reshape(-1)) + (0.28 * diff.reshape(-1))
            best_index = int(torch.argmax(scores).item())
            best_score = float(scores[best_index].item())
        return self._template_labels[best_index], best_score

    def _normalize_digit(self, digit_image: np.ndarray) -> np.ndarray:
        if digit_image.ndim == 3:
            digit_image = cv2.cvtColor(digit_image, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(digit_image, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        ys, xs = np.where(binary > 0)
        if len(xs) == 0 or len(ys) == 0:
            return np.zeros((self.template_size[1], self.template_size[0]), dtype=np.uint8)
        cropped = binary[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        return self._fit_to_template(cropped)

    def _fit_to_template(self, image: np.ndarray) -> np.ndarray:
        target_w, target_h = self.template_size
        canvas = np.zeros((target_h, target_w), dtype=np.uint8)
        scale = min((target_w - 6) / max(image.shape[1], 1), (target_h - 6) / max(image.shape[0], 1))
        resized_w = max(1, int(round(image.shape[1] * scale)))
        resized_h = max(1, int(round(image.shape[0] * scale)))
        resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
        x = (target_w - resized_w) // 2
        y = (target_h - resized_h) // 2
        canvas[y : y + resized_h, x : x + resized_w] = resized
        return canvas

    def _build_templates(self) -> dict[str, list[np.ndarray]]:
        fonts = [
            cv2.FONT_HERSHEY_SIMPLEX,
            cv2.FONT_HERSHEY_DUPLEX,
            cv2.FONT_HERSHEY_COMPLEX,
            cv2.FONT_HERSHEY_TRIPLEX,
        ]
        templates: dict[str, list[np.ndarray]] = {str(digit): [] for digit in range(10)}
        for digit in range(10):
            text = str(digit)
            for font in fonts:
                for thickness in (1, 2, 3, 4):
                    canvas = np.zeros((80, 56), dtype=np.uint8)
                    (text_w, text_h), baseline = cv2.getTextSize(text, font, 1.8, thickness)
                    x = max(0, (canvas.shape[1] - text_w) // 2)
                    y = max(text_h + 1, (canvas.shape[0] + text_h) // 2 - baseline)
                    cv2.putText(canvas, text, (x, y), font, 1.8, 255, thickness, cv2.LINE_AA)
                    base = self._normalize_digit(canvas)
                    templates[text].append(base)
                    templates[text].append(cv2.erode(base, np.ones((2, 2), dtype=np.uint8), iterations=1))
                    templates[text].append(cv2.dilate(base, np.ones((2, 2), dtype=np.uint8), iterations=1))
        return templates

    def _build_template_index(self) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
        labels: list[str] = []
        vectors: list[np.ndarray] = []
        for digit, templates in self.templates.items():
            for template in templates:
                labels.append(digit)
                vectors.append(template.reshape(-1).astype(np.float32) / 255.0)
        matrix = np.stack(vectors, axis=0)
        centered = matrix - np.mean(matrix, axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1).astype(np.float32)
        return labels, matrix, centered.astype(np.float32), norms

    def _init_accelerator(self) -> None:
        requested = self.config.ocr_device.lower().strip()
        if requested == "cpu":
            return
        try:
            import torch
        except ImportError:
            return
        if requested == "cuda":
            use_cuda = torch.cuda.is_available()
        elif requested == "auto":
            use_cuda = torch.cuda.is_available()
        else:
            use_cuda = False
        if not use_cuda:
            return
        self._torch = torch
        self._device = "cuda"
        self._template_tensor = torch.from_numpy(self._template_matrix).to(self._device)
        self._template_centered_tensor = torch.from_numpy(self._template_centered).to(self._device)
        self._template_norms_tensor = torch.from_numpy(self._template_norms).to(self._device)
