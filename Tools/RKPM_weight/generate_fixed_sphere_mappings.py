# SPDX-FileCopyrightText: 2026 IAMReX contributors
# SPDX-License-Identifier: BSD-3-Clause

"""Generate file-based RKPM mappings for fixed, equal-radius spheres."""

import argparse
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.grid_index import build_stencil_indices
from src.mapping import write_lag_stencil
from src.weight_solver import DEFAULT_BATCH_SIZE, GridSpec, RKPMSolver, parse_inputs


def sphere_offsets(radius, h, rd):
    # Use the marker count and spiral order of the delta-function DIBM.
    outer = radius - (rd - 0.5) * h
    inner = radius - (rd + 0.5) * h
    count = int((outer**3 - inner**3) / (3 * h**3 / (4 * math.pi)))
    if count < 2:
        raise ValueError("Sphere resolution gives fewer than two markers")

    offsets = np.empty((count, 3))
    phi = 0.0
    for marker in range(count):
        height = -1.0 + 2.0 * marker / (count - 1)
        theta = math.acos(height)
        if marker == 0 or marker == count - 1:
            phi = 0.0
        else:
            phi = math.fmod(
                phi + 3.809 / math.sqrt(count) / math.sqrt(1.0 - height**2),
                2 * math.pi,
            )
        offsets[marker] = (
            radius * math.sin(theta) * math.cos(phi),
            radius * math.sin(theta) * math.sin(phi),
            radius * math.cos(theta),
        )
    return offsets


def write_positions(directory, points_by_sphere):
    np.savetxt(directory / "lagrangian_points.txt", points_by_sphere.reshape(-1, 3),
               fmt="%.17g")
    with (directory / "rkpm_mappings.id").open("w") as file:
        marker_id = 0
        for group in points_by_sphere:
            file.write("{\n")
            for x, y, z in group:
                file.write(f"    {marker_id}: ({x:.17g}, {y:.17g}, {z:.17g}),\n")
                marker_id += 1
            file.write("}\n")


def write_weights(path, points, grid, eps):
    solver = RKPMSolver(grid)
    max_residuals = np.zeros(3)
    with path.open("w") as file:
        file.write("{\n")
        for offset in range(0, len(points), DEFAULT_BATCH_SIZE):
            batch = points[offset:offset + DEFAULT_BATCH_SIZE]
            indices = build_stencil_indices(batch, grid.prob_lo, grid.dx)
            if np.any(indices < 0) or np.any(indices >= grid.n_cell):
                raise ValueError(f"A stencil extends outside the grid in batch {offset}")

            lag_map = {
                marker_id: [
                    dict(i=int(i), j=int(j), k=int(k), w=0.0, Vcell=1.0, eps=eps)
                    for i, j, k in stencil
                ]
                for marker_id, stencil in enumerate(indices)
            }
            _, weights = solver.solve_array(batch, lag_map)
            relative = (grid.prob_lo + (indices + 0.5) * grid.dx - batch[:, None]) / grid.dx
            residuals = (
                np.max(np.abs(weights.sum(axis=1) - 1.0)),
                np.max(np.abs(np.einsum("ls,lsa->la", weights, relative))),
                np.max(np.abs(np.einsum("ls,lsa,lsb->lab", weights, relative, relative))),
            )
            if not np.all(np.isfinite(weights)) or np.max(residuals) >= 1e-10:
                raise ValueError(f"RKPM moment check failed in batch {offset}: {residuals}")
            max_residuals = np.maximum(max_residuals, residuals)
            for marker_id, rows in lag_map.items():
                for row, weight in zip(rows, weights[marker_id]):
                    row["w"] = float(weight)
                write_lag_stencil(file, offset + marker_id, rows)
        file.write("}\n")
    return max_residuals


def generate(case):
    inputs = case / "inputs.random_particle"
    params = parse_inputs(inputs)
    grid = GridSpec.from_inputs(inputs)
    if grid.max_level != 0 or not np.allclose(grid.dx, grid.dx[0], rtol=1e-12, atol=0):
        raise ValueError(f"{case} needs a single-level, isotropic grid")
    particle = params["particle.input"]
    centers = np.loadtxt(case / params[f"{particle}.init"], ndmin=2)
    if not len(centers) or centers.shape[1] != 3 or not np.all(np.isfinite(centers)):
        raise ValueError(f"Expected one finite x y z sphere center per line in {case}")

    radius = float(params[f"{particle}.radius"])
    if not math.isfinite(radius) or radius <= 0.0:
        raise ValueError(f"Expected a positive sphere radius in {case}")
    h = float(grid.dx[0])
    rd = float(params.get(f"{particle}.RD", 0.0))
    offsets = sphere_offsets(radius, h, rd)
    points = centers[:, None, :] + offsets[None, :, :]
    np.testing.assert_allclose(
        np.linalg.norm(points - centers[:, None, :], axis=-1),
        radius, rtol=0, atol=1e-12,
    )
    eps = 4 * math.pi * radius**2 * h / (len(offsets) * float(np.prod(grid.dx)))
    with TemporaryDirectory(dir=case) as staging_dir:
        staged = Path(staging_dir)
        write_positions(staged, points)
        residuals = write_weights(staged / "rkpm_mappings.lag", points.reshape(-1, 3), grid, eps)
        for path in staged.iterdir():
            path.replace(case / path.name)
    errors = ", ".join(f"{value:.3e}" for value in residuals)
    print(f"{case}: {len(centers)} spheres × {len(offsets)} markers, h={h}, "
          f"radius={radius}, RD={rd}, eps={eps}, moment residuals {errors}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+", help="Case directories with inputs.random_particle")
    for case in parser.parse_args().cases:
        generate(case)
