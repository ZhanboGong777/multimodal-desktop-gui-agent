"""Opt-in current-frame contour ROI OCR for paired Week 7 retests.

Production recognition and guards remain unchanged. This context adds bounded,
pixel-derived single-line OCR proposals; it never uses tasks, DOM or a vocabulary.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from functools import wraps
from math import ceil, floor

import cv2
import numpy as np
from PIL import Image, ImageOps

from gui_agent.perception.ocr import (
    CJK_WORD_GAP,
    OcrOutput,
    TesseractOCREngine,
    WordRow,
    clean_text,
    make_element,
    merge_words_into_lines,
    tesseract_line_key,
    to_rgb_array,
    to_tesseract_languages,
)
from gui_agent.perception.tesseract_api import PersistentTesseract


def overlap(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, right - left) * max(0, bottom - top)
    union = (
        (first[2] - first[0]) * (first[3] - first[1])
        + (second[2] - second[0]) * (second[3] - second[1])
        - intersection
    )
    return intersection / union if union else 0.0


def pixel_regions(image, max_rois=24):
    gray = cv2.cvtColor(to_rgb_array(image), cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    contours, _ = cv2.findContours(cv2.Canny(gray, 50, 150), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (
            w < 48
            or h < 24
            or w > width * 0.8
            or h > height * 0.14
            or w / h < 1.2
            or w / h > 12
            or cv2.contourArea(contour) / (w * h) < 0.55
        ):
            continue
        candidates.append((x, y, x + w, y + h))
    # Smaller concentric contours avoid thick borders. Spatial ordering and a
    # fixed cap do not depend on task instructions or previously seen frames.
    regions = []
    for box in sorted(candidates, key=lambda box: ((box[2] - box[0]) * (box[3] - box[1]), box)):
        if not any(overlap(box, previous) >= 0.85 for previous in regions):
            regions.append(box)
    return sorted(regions, key=lambda box: (box[1], box[0], box[2], box[3]))[:max_rois]


def roi_elements(api, source, box, *, language, tessdata_dir, threshold):
    left, top, right, bottom = box
    left, top, right, bottom = left + 3, top + 3, right - 3, bottom - 3
    if right <= left or bottom <= top:
        return []
    crop = ImageOps.grayscale(source.crop((left, top, right, bottom)))
    if float(np.median(np.asarray(crop))) < 127:
        crop = ImageOps.invert(crop)
    crop = ImageOps.autocontrast(crop)
    crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)
    data = api.image_to_data(crop, language=language, tessdata_dir=tessdata_dir, psm=7, oem=1)
    words = []
    for index, value in enumerate(data.get("text", [])):
        text = clean_text(value)
        confidence = float(data["conf"][index]) / 100
        if text and confidence >= threshold:
            words.append(
                WordRow(
                    tesseract_line_key(data, index),
                    text,
                    int(data["left"][index]),
                    int(data["top"][index]),
                    int(data["width"][index]),
                    int(data["height"][index]),
                    confidence,
                )
            )
    result = []
    for line in merge_words_into_lines(words):
        x, y = left + floor(line.left / 2), top + floor(line.top / 2)
        r, b = left + ceil((line.left + line.width) / 2), top + ceil((line.top + line.height) / 2)
        x, y = max(left, x), max(top, y)
        r, b = min(right, r), min(bottom, b)
        item = make_element(CJK_WORD_GAP.sub("", line.text), x, y, r - x, b - y, line.confidence)
        if item is not None:
            result.append(item)
    return result


@contextmanager
def enhanced_screen_ocr(*, max_rois=24):
    """Temporarily add ROI candidates to screen-profile Tesseract recognition.

    Yields bounded counters/configuration for the experiment receipt. Per-instance
    persistent OCR state is cleared by the production C API on every call.
    """
    if type(max_rois) is not int or not 1 <= max_rois <= 48:
        raise ValueError("max_rois must be an integer from 1 through 48")
    original = TesseractOCREngine.recognize
    apis = {}
    stats = {
        "frames": 0,
        "roi_calls": 0,
        "added_candidates": 0,
        "errors": 0,
        "error_records": [],
        "configuration": {
            "max_rois": max_rois,
            "canny": [50, 150],
            "min_width": 48,
            "min_height": 24,
            "max_width_ratio": 0.8,
            "max_height_ratio": 0.14,
            "min_aspect": 1.2,
            "max_aspect": 12,
            "min_rectangularity": 0.55,
            "contour_iou_dedup": 0.85,
            "inset_pixels": 3,
            "local_polarity": True,
            "scale": 2,
            "psm": 7,
            "oem": 1,
            "candidate_iou_dedup": 0.5,
            "confidence": "unchanged engine threshold",
            "languages": "unchanged engine languages",
        },
    }

    def record_error(errors, stage, exc):
        stats["errors"] += 1
        message = f"supplemental ROI {stage}: {type(exc).__name__}: {exc}"[:320]
        if len(errors) < 8:
            errors.append(message)
        if len(stats["error_records"]) < 8:
            stats["error_records"].append(message)

    @wraps(original)
    def recognize(engine, image, *, languages=None, min_confidence=None):
        started = time.perf_counter()
        baseline = original(engine, image, languages=languages, min_confidence=min_confidence)
        if engine.profile != "screen":
            return baseline
        stats["frames"] += 1
        source = Image.fromarray(to_rgb_array(image))
        language = "+".join(to_tesseract_languages(engine._languages(languages)))
        threshold = engine._threshold(min_confidence)
        result = list(baseline.elements)
        errors = []
        try:
            regions = pixel_regions(source, max_rois=max_rois)
            # Share the serial, per-call-cleared C API across child engines;
            # retaining every child engine until campaign end would waste RAM.
            api_key = str(engine.library_path)
            if api_key not in apis:
                apis[api_key] = PersistentTesseract(engine.library_path)
            api = apis[api_key]
        except (
            OSError,
            RuntimeError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            cv2.error,
        ) as exc:
            record_error(errors, "initialization", exc)
            regions = []
        for box in regions:
            stats["roi_calls"] += 1
            try:
                candidates = roi_elements(
                    api,
                    source,
                    box,
                    language=language,
                    tessdata_dir=engine.tessdata_dir,
                    threshold=threshold,
                )
            except (
                OSError,
                RuntimeError,
                ValueError,
                TypeError,
                KeyError,
                IndexError,
                AttributeError,
                cv2.error,
            ) as exc:
                record_error(errors, "recognition", exc)
                continue
            for item in candidates:
                bounds = item.bounding_box
                current_box = (bounds.left, bounds.top, bounds.right, bounds.bottom)
                if not any(
                    clean_text(item.text).casefold() == clean_text(old.text).casefold()
                    and overlap(
                        current_box,
                        (
                            old.bounding_box.left,
                            old.bounding_box.top,
                            old.bounding_box.right,
                            old.bounding_box.bottom,
                        ),
                    )
                    >= 0.5
                    for old in result
                ):
                    result.append(item)
                    stats["added_candidates"] += 1
        return OcrOutput(
            elements=result,
            engine=baseline.engine + "+bounded-roi-psm7",
            elapsed_ms=(time.perf_counter() - started) * 1000,
            errors=[*baseline.errors, *errors],
        )

    TesseractOCREngine.recognize = recognize
    try:
        yield stats
    finally:
        TesseractOCREngine.recognize = original
        for api in apis.values():
            api.close()
