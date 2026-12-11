"""Shared image-file selection; dependency-free so every entry point can use it."""
import os
from pathlib import Path

IMAGE_SUFFIXES = frozenset({'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp'})


def is_image_file(path):
    path = Path(path)
    return path.is_file() and not path.name.startswith('.') and path.suffix.lower() in IMAGE_SUFFIXES


def list_image_names(directory):
    """Sorted image file names in ``directory``; ignores hidden and non-image files."""
    return sorted(name for name in os.listdir(directory) if is_image_file(Path(directory) / name))
