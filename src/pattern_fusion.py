"""Evaluate binary CAGE votes once per possible mask combination."""
import numpy as np
import torch
import cv2
from spear.spear.cage import Cage
from spear.spear.utils.utils_cage import probability


def build_pattern_scores(params_file, classes_file, quality_guide, lab_funcs):
    expected = [family + suffix for family in ('DOCTR', 'TESSERACT', 'CONTOUR', 'SEGMENTATION')
                for suffix in ('_LABEL', '_LABEL_REVERSE')]
    if list(lab_funcs) != expected:
        raise ValueError('Pattern fusion requires the eight reference labeling functions in order')
    model = Cage(str(classes_file), 8)
    model.load_params(str(params_file))
    bits = (np.arange(16)[:, None] >> np.arange(3, -1, -1)) & 1
    active = torch.tensor(np.stack([1-bits, bits], axis=-1).reshape(16, 8), device=model.device)
    classes = torch.tensor([0, 1] * 4, device=model.device)
    continuous = torch.zeros(8, dtype=torch.float64, device=model.device)
    if model.k is not None and not torch.equal(model.k, classes):
        raise ValueError('Checkpoint class order differs from the labeling functions')
    if model.n is not None and not torch.equal(model.n, continuous):
        raise ValueError('Continuous labeling functions are unsupported')
    with torch.no_grad():
        scores = probability(model.theta, model.pi, active, torch.full_like(active, .001, dtype=torch.float64),
                             classes, 2, continuous, torch.as_tensor(quality_guide, dtype=torch.float64),
                             model.device)
    return scores.cpu().numpy()


def build_pattern_table(params_file, classes_file, quality_guide, lab_funcs):
    scores = build_pattern_scores(params_file, classes_file, quality_guide, lab_funcs)
    return scores.argmax(axis=1).astype(np.uint8)


def encode_patterns(doctr, tesseract, contour, segmentation):
    codes = np.zeros(doctr.shape, dtype=np.uint8)
    for mask in (doctr, tesseract, contour, segmentation):
        if mask.shape != codes.shape:
            raise ValueError('Mask dimensions differ')
        codes <<= 1
        codes |= mask != 0
    return codes


def connected_agreement(text, agreement):
    """Select agreement pixels in 8-connected components touching CAGE text."""
    if text.shape != agreement.shape:
        raise ValueError('Text mask and agreement pattern dimensions differ')
    candidates = agreement & ~text
    count, labels = cv2.connectedComponents(candidates.astype(np.uint8), connectivity=8)
    nearby = cv2.dilate(text.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) != 0
    accepted = np.zeros(count, dtype=bool)
    accepted[labels[nearby & candidates]] = True
    return accepted[labels]


def fuse_patterns(table, doctr, tesseract, contour, segmentation):
    return table[encode_patterns(doctr, tesseract, contour, segmentation)] * np.uint8(255)
