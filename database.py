# =============================
# 文件2: database.py（数据层）
# =============================
import numpy as np


def generate_synthetic_data(n=16):
    n_pixels = n * n

    true_image = np.zeros((n, n))
    true_image[4:12, 4:12] = 1.0
    perm = true_image.flatten()

    S = np.random.randn(100, n_pixels)
    C = S @ perm

    return true_image, perm, S, C


def save_data(filename, data):
    np.save(filename, data)


def load_data(filename):
    return np.load(filename, allow_pickle=True)