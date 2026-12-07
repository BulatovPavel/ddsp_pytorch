"""
Метрики распределений (FAD, KID) для эмбеддингов.
"""
import numpy as np
from typing import Optional

def compute_fad(emb_ref: np.ndarray, emb_gen: np.ndarray) -> float:
    """
    Fréchet Audio Distance между двумя наборами эмбеддингов.
    emb_ref: (N_ref, D) - эмбеддинги референса
    emb_gen: (N_gen, D) - эмбеддинги генерации
    Возвращает FAD (float)
    """
    mu_ref = np.mean(emb_ref, axis=0)
    sigma_ref = np.cov(emb_ref, rowvar=False)
    mu_gen = np.mean(emb_gen, axis=0)
    sigma_gen = np.cov(emb_gen, rowvar=False)

    # Регуляризация для устойчивости
    eps = 1e-6
    sigma_ref += eps * np.eye(sigma_ref.shape[0])
    sigma_gen += eps * np.eye(sigma_gen.shape[0])

    # Квадратный корень из произведения ковариаций (численно стабильный)
    covmean = _sqrtm(sigma_ref @ sigma_gen)
    if np.iscomplexobj(covmean):
        covmean = covmean.real

    diff = mu_ref - mu_gen
    fid = diff @ diff + np.trace(sigma_ref + sigma_gen - 2 * covmean)
    return float(fid)


def _sqrtm(matrix: np.ndarray) -> np.ndarray:
    """Вычисляет матричный квадратный корень через SVD."""
    u, s, vh = np.linalg.svd(matrix, full_matrices=False)
    sqrt_s = np.sqrt(np.clip(s, a_min=0, a_max=None))
    return (u * sqrt_s) @ vh


def compute_kid(
    emb_ref: np.ndarray,
    emb_gen: np.ndarray,
    kernel: str = "rbf",
    gamma: Optional[float] = None,
) -> float:
    """
    Kernel Inception Distance (несмещённая оценка MMD^2) с RBF-ядром.
    emb_ref: (N_ref, D)
    emb_gen: (N_gen, D)
    Возвращает KID (float)
    """
    n_ref = emb_ref.shape[0]
    n_gen = emb_gen.shape[0]

    if gamma is None:
        # Эвристика: медиана попарных расстояний
        all_emb = np.vstack([emb_ref, emb_gen])
        dists = np.sum((all_emb[:, None, :] - all_emb[None, :, :]) ** 2, axis=-1)
        gamma = 1.0 / np.median(dists)

    def rbf_kernel(x, y):
        # x: (N, D), y: (M, D)
        x_norm = np.sum(x**2, axis=1)[:, None]
        y_norm = np.sum(y**2, axis=1)[None, :]
        dists = x_norm + y_norm - 2 * x @ y.T
        return np.exp(-gamma * dists)

    K_xx = rbf_kernel(emb_ref, emb_ref)
    K_yy = rbf_kernel(emb_gen, emb_gen)
    K_xy = rbf_kernel(emb_ref, emb_gen)

    # Обнуляем диагонали для несмещённой оценки
    np.fill_diagonal(K_xx, 0)
    np.fill_diagonal(K_yy, 0)

    m = n_ref
    n = n_gen
    mmd2 = (
        np.sum(K_xx) / (m * (m - 1))
        + np.sum(K_yy) / (n * (n - 1))
        - 2 * np.sum(K_xy) / (m * n)
    )
    return float(mmd2)