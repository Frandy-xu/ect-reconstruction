# =============================
# 文件1: model.py（算法层）
# =============================
import numpy as np
from scipy.optimize import minimize


def forward_model(permittivity, sensitivity_matrix):
    return sensitivity_matrix @ permittivity


def objective_function(permittivity, measured_capacitance, sensitivity_matrix, alpha=1e-3):
    pred = forward_model(permittivity, sensitivity_matrix)
    return np.linalg.norm(pred - measured_capacitance)**2 + alpha * np.linalg.norm(permittivity)**2


def reconstruct(measured_C, S, alpha=1e-3, max_iter=30, callback=None):
    n_pixels = S.shape[1]
    initial = np.ones(n_pixels) * 0.5

    result = minimize(
        objective_function,
        initial,
        args=(measured_C, S, alpha),
        method='L-BFGS-B',
        callback=callback,
        options={'maxiter': max_iter}
    )

    return result