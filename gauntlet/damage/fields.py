from __future__ import annotations

import numpy as np


def normalize(values: np.ndarray, mode: str = "linear") -> np.ndarray:
    vals = np.asarray(values, dtype=float)
    if vals.size == 0:
        return vals
    if mode == "log":
        vals = np.log1p(np.clip(vals, 0.0, None))  # log so one huge hit doesnt wash out the rest
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo < 1e-15:  #flat field
        return np.zeros_like(vals)
    return (vals - lo) / (hi - lo)  # vals / hi


def vertex_scalars(faces: np.ndarray, n_vertices: int, face_values: np.ndarray) -> np.ndarray:
    faces = np.asarray(faces)
    fvals = np.asarray(face_values, dtype=float)
    tot = np.zeros(n_vertices)
    cnt = np.zeros(n_vertices)
    for c in range(faces.shape[1]):
        np.add.at(tot, faces[:, c], fvals)  # cant do tot[...] += here, dup idx get dropped
        np.add.at(cnt, faces[:, c], 1.0)
    return np.divide(tot, cnt, out=np.zeros_like(tot), where=cnt > 0)
