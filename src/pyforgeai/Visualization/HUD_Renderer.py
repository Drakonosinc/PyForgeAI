from __future__ import annotations

import math
from typing import Any
import numpy as np

from ..Models.Model_Builder import to_canonical_weights
from ..Trainers.Training_Stats import TrainingStats


def _extract_weight_matrices(model: Any) -> list[np.ndarray]:
    if model is None:
        return []
    try:
        canonical = to_canonical_weights(model)
    except Exception:
        return []
    return [w for w in canonical if w.ndim == 2]


def _extract_layer_activations(model: Any, weight_mats: list[np.ndarray]) -> list[np.ndarray]:
    if model is None:
        return []
    inner = model.get_internal_model() if hasattr(model, "get_internal_model") else model
    acts = getattr(inner, "layer_activations", None)
    if acts is not None and len(acts) >= 2:
        return [np.asarray(a, dtype=np.float32).flatten() for a in acts]
    if weight_mats:
        layers = [np.full(weight_mats[0].shape[1], 0.5, dtype=np.float32)]
        for mat in weight_mats:
            layers.append(np.full(mat.shape[0], 0.5, dtype=np.float32))
        return layers
    return []


def draw_training_overlay(
    surface: Any,
    model: Any,
    stats: TrainingStats,
    pos: tuple[int, int] = (10, 10),
    size: tuple[int, int] = (340, 220),
) -> None:
    """Render live neural network weights/activations, training stats, and score curve onto a Pygame surface."""
    try:
        import pygame
    except ImportError as exc:
        raise ImportError(
            "Pygame is required for `trainer.draw(...)`. Install it with `pip install pygame-ce`."
        ) from exc

    x0, y0 = int(pos[0]), int(pos[1])
    width, height = max(200, int(size[0])), max(140, int(size[1]))

    panel = pygame.Surface((width, height), pygame.SRCALPHA)
    panel.fill((16, 20, 28, 210))
    pygame.draw.rect(panel, (70, 95, 130, 230), (0, 0, width, height), width=1, border_radius=6)

    if not pygame.font.get_init():
        pygame.font.init()
    font_sm = pygame.font.SysFont("consolas,monospace", 12)
    font_xs = pygame.font.SysFont("consolas,monospace", 10)

    best_txt = f"{stats.best_score:.2f}" if math.isfinite(stats.best_score) else "--"
    mean_txt = f"{stats.mean_score:.2f}" if math.isfinite(stats.mean_score) else "--"
    metric_txt = (
        f"eps={stats.epsilon:.2f}"
        if stats.epsilon is not None
        else (f"mut={stats.mutation_rate:.3f}" if stats.mutation_rate is not None else "")
    )

    header1 = f"{stats.trainer_type} | It {stats.iteration} | Ind {stats.individual}/{stats.population_size}"
    header2 = f"Best {best_txt} | Mean {mean_txt} {metric_txt}".strip()
    panel.blit(font_sm.render(header1, True, (220, 235, 250)), (8, 6))
    panel.blit(font_sm.render(header2, True, (140, 225, 180)), (8, 22))

    # Reserve bottom strip for warnings if present
    warn_h = 18 if stats.warnings else 0
    body_top = 42
    body_h = height - body_top - warn_h - 8

    net_w = int(width * 0.54)
    chart_x = net_w + 10
    chart_w = width - chart_x - 8

    # 1) Neural network topology & activations
    weight_mats = _extract_weight_matrices(model)
    layer_acts = _extract_layer_activations(model, weight_mats)
    if layer_acts:
        max_nodes = 14
        num_layers = len(layer_acts)
        col_xs = [
            14 + int(i * (net_w - 28) / max(1, num_layers - 1))
            for i in range(num_layers)
        ]
        node_positions: list[list[tuple[int, int, float]]] = []
        for li, act_vec in enumerate(layer_acts):
            count = min(len(act_vec), max_nodes)
            layer_pts: list[tuple[int, int, float]] = []
            for ni in range(count):
                ny = body_top + int((ni + 0.5) * body_h / max(1, count))
                val = float(np.clip(act_vec[ni], 0.0, 1.0)) if math.isfinite(float(act_vec[ni])) else 0.0
                layer_pts.append((col_xs[li], ny, val))
            node_positions.append(layer_pts)

        # Draw edges
        for li in range(min(len(weight_mats), len(node_positions) - 1)):
            w_mat = weight_mats[li]
            src_pts = node_positions[li]
            dst_pts = node_positions[li + 1]
            max_w = float(np.max(np.abs(w_mat))) if w_mat.size else 1.0
            scale = max(max_w, 1e-6)
            for si, (sx, sy, _) in enumerate(src_pts):
                for di, (dx, dy, _) in enumerate(dst_pts):
                    if di < w_mat.shape[0] and si < w_mat.shape[1]:
                        w_val = float(w_mat[di, si])
                        alpha = min(220, int(40 + 180 * abs(w_val) / scale))
                        color = (80, 220, 130, alpha) if w_val >= 0 else (230, 85, 85, alpha)
                        pygame.draw.line(panel, color, (sx, sy), (dx, dy), 1)

        # Draw nodes
        for layer_pts in node_positions:
            for nx, ny, val in layer_pts:
                intensity = int(50 + 205 * val)
                pygame.draw.circle(panel, (40, intensity, 255), (nx, ny), 4)
                pygame.draw.circle(panel, (220, 230, 245), (nx, ny), 4, 1)

    # 2) Score history mini-chart
    chart_rect = pygame.Rect(chart_x, body_top, max(40, chart_w), max(40, body_h))
    pygame.draw.rect(panel, (25, 32, 44, 220), chart_rect, border_radius=4)
    pygame.draw.rect(panel, (60, 78, 105), chart_rect, 1, border_radius=4)

    series_iter = [v for v in stats.history_iteration[-60:] if math.isfinite(v)]
    series_best = [v for v in stats.history_best[-60:] if math.isfinite(v)]
    combined = series_iter + series_best
    if len(combined) >= 2:
        lo = min(combined)
        hi = max(combined)
        span = max(hi - lo, 1e-6)

        def _to_points(vals: list[float]) -> list[tuple[int, int]]:
            pts: list[tuple[int, int]] = []
            n = len(vals)
            for idx, v in enumerate(vals):
                px = chart_rect.left + 4 + int(idx * (chart_rect.width - 8) / max(1, n - 1))
                py = chart_rect.bottom - 4 - int(((v - lo) / span) * (chart_rect.height - 8))
                pts.append((px, py))
            return pts

        if len(series_iter) >= 2:
            pygame.draw.lines(panel, (90, 200, 245), False, _to_points(series_iter), 1)
        if len(series_best) >= 2:
            pygame.draw.lines(panel, (250, 205, 80), False, _to_points(series_best), 2)
    else:
        panel.blit(font_xs.render("Waiting for history...", True, (140, 155, 175)), (chart_rect.left + 6, chart_rect.top + 8))

    # 3) Warnings banner
    if stats.warnings:
        latest_warn = stats.warnings[-1][:46]
        panel.blit(font_xs.render(f"! {latest_warn}", True, (255, 195, 70)), (8, height - 16))

    surface.blit(panel, (x0, y0))
