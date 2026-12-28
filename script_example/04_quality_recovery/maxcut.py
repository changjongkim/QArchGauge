import math
import time

import numpy as np
from scipy.optimize import minimize_scalar


def adjacency_from_edges(n, edges):
    adjacency = [dict() for _ in range(n)]
    for u, v, weight in edges:
        coupling = -0.5 * weight
        adjacency[u][v] = coupling
        adjacency[v][u] = coupling
    return adjacency


def gamma_coefficients(n, edges, gamma):
    adjacency = adjacency_from_edges(n, edges)
    weighted_a_minus_b = 0.0
    weighted_sine_cd = 0.0
    for u, v, weight in edges:
        coupling = adjacency[u][v]
        neighbors = (set(adjacency[u]) | set(adjacency[v])) - {u, v}
        product_minus = 1.0
        product_plus = 1.0
        product_u = 1.0
        product_v = 1.0
        for node in neighbors:
            j_un = adjacency[u].get(node, 0.0)
            j_vn = adjacency[v].get(node, 0.0)
            product_minus *= math.cos(2.0 * gamma * (j_un - j_vn))
            product_plus *= math.cos(2.0 * gamma * (j_un + j_vn))
            product_u *= math.cos(2.0 * gamma * j_un)
            product_v *= math.cos(2.0 * gamma * j_vn)
        weighted_a_minus_b += weight * (product_minus - product_plus)
        weighted_sine_cd += weight * math.sin(2.0 * gamma * coupling) * (
            product_u + product_v
        )
    return weighted_a_minus_b, weighted_sine_cd


def expected_cut(n, edges, beta, gamma):
    a_minus_b, sine_cd = gamma_coefficients(n, edges, gamma)
    sine = -math.sin(2.0 * beta)
    cosine = math.cos(2.0 * beta)
    weighted_correlation = 0.5 * sine * sine * a_minus_b - sine * cosine * sine_cd
    return 0.5 * sum(weight for _, _, weight in edges) - 0.5 * weighted_correlation


def optimize_p1(n, edges, gamma_points=257, beta_points=129):
    beta_grid = np.linspace(-math.pi / 2.0, math.pi / 2.0, beta_points)
    gamma_scale = max(weight for _, _, weight in edges)
    gamma_limit = 2.0 * math.pi / gamma_scale
    gamma_grid = np.linspace(0.0, gamma_limit, gamma_points)
    best = (-math.inf, 0.0, 0.0)
    started = time.perf_counter()
    for gamma in gamma_grid:
        a_minus_b, sine_cd = gamma_coefficients(n, edges, float(gamma))
        sine = -np.sin(2.0 * beta_grid)
        cosine = np.cos(2.0 * beta_grid)
        correlation = 0.5 * sine * sine * a_minus_b - sine * cosine * sine_cd
        values = 0.5 * sum(weight for _, _, weight in edges) - 0.5 * correlation
        index = int(np.argmax(values))
        if values[index] > best[0]:
            best = (float(values[index]), float(beta_grid[index]), float(gamma))

    gamma_step = gamma_grid[1] - gamma_grid[0]
    beta_step = beta_grid[1] - beta_grid[0]

    def objective(pair):
        return -expected_cut(n, edges, float(pair[0]), float(pair[1]))

    beta, gamma = best[1], best[2]
    for _ in range(3):
        beta_result = minimize_scalar(
            lambda value: -expected_cut(n, edges, value, gamma),
            bounds=(beta - beta_step, beta + beta_step),
            method="bounded",
        )
        beta = float(beta_result.x)
        gamma_result = minimize_scalar(
            lambda value: -expected_cut(n, edges, beta, value),
            bounds=(max(0.0, gamma - gamma_step), min(gamma_limit, gamma + gamma_step)),
            method="bounded",
        )
        gamma = float(gamma_result.x)
    value = expected_cut(n, edges, beta, gamma)
    return value, beta, gamma, time.perf_counter() - started


def make_graph(n, density, seed):
    rng = np.random.default_rng(seed)
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < density:
                edges.append((i, j, float(rng.uniform(0.5, 1.5))))
    if not edges:
        raise RuntimeError("generated graph has no edges")
    return edges
