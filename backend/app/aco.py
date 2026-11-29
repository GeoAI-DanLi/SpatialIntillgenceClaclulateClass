"""蚁群算法（Ant Colony Optimization）解 TSP。

纯 NumPy 实现，不依赖 sklearn / 第三方优化库：
- 城市坐标由种子生成，可复现；
- 每只蚂蚁按信息素 × 距离启发式构造一条回路；
- 迭代后信息素挥发 + 按路径长度沉积，精英蚂蚁额外加强；
- 返回每代最优/平均路径、每代最优路线，供前端逐代回放。
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from .tsp_data import DATASETS


class ACOError(ValueError):
    pass


def _cities(n: int, seed: int, layout: str) -> np.ndarray:
    rng = np.random.RandomState(seed)
    if layout == "circle":
        angles = np.sort(rng.uniform(0, 2 * np.pi, n))
        radius = 0.38 + rng.normal(0, 0.015, n)
        pts = np.column_stack([0.5 + radius * np.cos(angles), 0.5 + radius * np.sin(angles)])
    elif layout == "clusters":
        centers = np.array([[0.25, 0.28], [0.72, 0.30], [0.50, 0.76]])
        idx = rng.randint(0, 3, n)
        pts = centers[idx] + rng.normal(0, 0.075, (n, 2))
    else:
        pts = rng.uniform(0.06, 0.94, (n, 2))
    return np.clip(pts, 0.02, 0.98)


def _distance_matrix(pts: np.ndarray) -> np.ndarray:
    diff = pts[:, None, :] - pts[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


def _display_points(pts: np.ndarray) -> np.ndarray:
    """任意坐标缩放到 0–1，只用于画图；路径长度仍按原始坐标计算。"""
    lo = pts.min(axis=0)
    span = pts.max(axis=0) - lo
    span = np.where(span < 1e-12, 1.0, span)
    return (pts - lo) / span * 0.92 + 0.04


def _tour_length(dist: np.ndarray, tour: list[int]) -> float:
    idx = np.asarray(tour)
    return float(dist[idx, np.roll(idx, -1)].sum())


def _nearest_neighbor(dist: np.ndarray) -> tuple[list[int], float]:
    n = len(dist)
    tour = [0]
    unseen = set(range(1, n))
    while unseen:
        cur = tour[-1]
        nxt = min(unseen, key=lambda j: dist[cur, j])
        tour.append(nxt)
        unseen.remove(nxt)
    return tour, _tour_length(dist, tour)


def _construct(rng: np.random.RandomState, tau: np.ndarray, eta: np.ndarray,
               alpha: float, beta: float) -> list[int]:
    n = len(tau)
    start = int(rng.randint(n))
    tour = [start]
    visited = np.zeros(n, dtype=bool)
    visited[start] = True
    for _ in range(n - 1):
        cur = tour[-1]
        weights = (tau[cur] ** alpha) * (eta[cur] ** beta)
        weights[visited] = 0.0
        total = float(weights.sum())
        if total <= 0:
            candidates = np.flatnonzero(~visited)
            nxt = int(rng.choice(candidates))
        else:
            nxt = int(rng.choice(n, p=weights / total))
        tour.append(nxt)
        visited[nxt] = True
    return tour


def solve(
    n_cities: int = 25,
    ants: int = 24,
    iterations: int = 120,
    alpha: float = 1.0,
    beta: float = 3.0,
    rho: float = 0.1,
    seed: int = 42,
    layout: str = "random",
    source: str = "synthetic",
    cities: list[dict] | None = None,
) -> dict[str, Any]:
    if source not in ("synthetic", "berlin52", "custom"):
        raise ACOError("未知的数据来源。")
    if ants < 2 or ants > 100:
        raise ACOError("蚂蚁数需在 2–100 之间。")
    if iterations < 3 or iterations > 300:
        raise ACOError("迭代次数需在 3–300 之间。")
    if not (0 <= alpha <= 5):
        raise ACOError("alpha 需在 0–5 之间。")
    if not (0 <= beta <= 10):
        raise ACOError("beta 需在 0–10 之间。")
    if not (0.01 <= rho <= 0.9):
        raise ACOError("rho 需在 0.01–0.9 之间。")
    if layout not in ("random", "circle", "clusters"):
        raise ACOError("未知的城市布局。")

    dataset_name = ""
    optimal: float | None = None
    if source == "berlin52":
        data = DATASETS["berlin52"]
        pts = np.asarray(data["points"], dtype=float)
        names = [f"{i + 1}" for i in range(len(pts))]
        dataset_name = data["name"]
        optimal = float(data["optimal"])
        layout = "berlin52"
    elif source == "custom":
        if not cities:
            raise ACOError("自定义数据为空：请粘贴或上传至少 4 个城市坐标。")
        if len(cities) < 4:
            raise ACOError("自定义数据至少需要 4 个城市。")
        if len(cities) > 60:
            raise ACOError("自定义数据最多 60 个城市。")
        pts = np.asarray([[float(c["x"]), float(c["y"])] for c in cities], dtype=float)
        if not np.all(np.isfinite(pts)):
            raise ACOError("坐标必须是有限数值。")
        names = [str(c.get("name") or f"P{i + 1}") for i, c in enumerate(cities)]
        dataset_name = "自定义坐标"
        layout = "custom"
    else:
        if n_cities < 4:
            raise ACOError("城市数至少 4 个。")
        if n_cities > 60:
            raise ACOError("城市数最多 60 个（课堂演示够用，再大就慢）。")
        pts = _cities(n_cities, seed, layout)
        names = [f"{i + 1}" for i in range(len(pts))]
        dataset_name = "模拟城市"

    n = len(pts)
    if n > 60:
        raise ACOError("城市数最多 60 个。")
    if n < 4:
        raise ACOError("城市数至少 4 个。")

    t0 = time.perf_counter()
    rng = np.random.RandomState(seed)
    dist = _distance_matrix(pts)
    eta = 1.0 / (dist + 1e-12)
    np.fill_diagonal(eta, 0.0)
    tau = np.ones((n, n), dtype=float)

    best_tour: list[int] | None = None
    best_len = float("inf")
    history: list[dict[str, Any]] = []
    best_tours: list[list[int]] = []

    for it in range(1, iterations + 1):
        tours: list[list[int]] = []
        lengths: list[float] = []
        for _ in range(ants):
            tour = _construct(rng, tau, eta, alpha, beta)
            length = _tour_length(dist, tour)
            tours.append(tour)
            lengths.append(length)
            if length < best_len:
                best_len = length
                best_tour = tour

        delta = np.zeros_like(tau)
        for tour, length in zip(tours, lengths):
            idx = np.asarray(tour)
            jdx = np.roll(idx, -1)
            np.add.at(delta, (idx, jdx), 1.0 / max(length, 1e-12))
        delta += delta.T  # 无向 TSP：两个方向共享同一条边的信息素

        tau *= 1.0 - rho
        tau += delta

        # 精英策略：当前最优路径再额外沉积一次，帮助收敛。
        if best_tour is not None:
            idx = np.asarray(best_tour)
            jdx = np.roll(idx, -1)
            weight = 1.0 / max(best_len, 1e-12)
            np.add.at(tau, (idx, jdx), weight)
            np.add.at(tau, (jdx, idx), weight)
        np.clip(tau, 1e-8, 10.0, out=tau)

        assert best_tour is not None
        history.append({
            "iteration": it,
            "best": round(best_len, 5),
            "mean": round(float(np.mean(lengths)), 5),
        })
        best_tours.append(list(best_tour))

    nn_tour, nn_len = _nearest_neighbor(dist)
    runtime_ms = int((time.perf_counter() - t0) * 1000)
    improvement = (nn_len - best_len) / nn_len * 100 if nn_len > 0 else 0.0
    optimal_gap = (best_len - optimal) / optimal * 100 if optimal else None
    display = _display_points(pts)

    return {
        "config": {
            "n_cities": n, "ants": ants, "iterations": iterations,
            "alpha": alpha, "beta": beta, "rho": rho, "seed": seed, "layout": layout,
            "source": source,
        },
        "source": source,
        "dataset_name": dataset_name,
        "optimal_length": optimal,
        "optimal_gap": round(optimal_gap, 2) if optimal_gap is not None else None,
        "cities": [
            {"id": i + 1, "name": names[i], "x": round(float(x), 4), "y": round(float(y), 4)}
            for i, (x, y) in enumerate(display)
        ],
        "best_tour": [int(i) for i in (best_tour or [])],
        "best_length": round(best_len, 5),
        "baseline_tour": [int(i) for i in nn_tour],
        "baseline_length": round(nn_len, 5),
        "improvement": round(improvement, 2),
        "history": history,
        "best_tours": best_tours,
        "pheromone": [[round(float(v), 5) for v in row] for row in tau],
        "runtime_ms": runtime_ms,
    }
