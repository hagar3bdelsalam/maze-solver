import os


def validate_image(path):
    if not os.path.exists(path):
        raise FileNotFoundError("Image does not exist.")
    if not path.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
        raise ValueError("Unsupported file format.")
    return True
