# markov_model.py
import numpy as np

def validate_matrix(P: np.ndarray) -> bool:
    """Cada fila debe sumar 1 (dentro de tolerancia numérica)."""
    return np.allclose(P.sum(axis=1), 1.0)

def normalize_rows_if_needed(P: np.ndarray) -> np.ndarray:
    """Normaliza cada fila si no suma 1 (evita división por 0)."""
    P = P.astype(float)
    rowsum = P.sum(axis=1, keepdims=True)
    rowsum[rowsum == 0.0] = 1.0
    return P / rowsum

def compute_transition(P: np.ndarray, n: int) -> np.ndarray:
    return np.linalg.matrix_power(P, n)

def compute_final_distribution(pi0: np.ndarray, Pn: np.ndarray) -> np.ndarray:
    """pi0 es 1x3, Pn es 3x3 → retorna 1x3."""
    return np.dot(pi0, Pn)
