#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 IAMReX contributors
# SPDX-License-Identifier: BSD-3-Clause
"""Generate approximately area-uniform markers on an axis-aligned ellipsoid.

The output matches Tutorials/RKPM/test_cylinder_centers.txt: '# X Y Z',
then exactly N rows of Cartesian coordinates, with no point-count column.
Default placement minimizes E3=sum(1/r_ij**3) on the ellipsoid.
The command line and Python API interpret axes as x/y/z semi-axis lengths
in the supplied order.
Requires NumPy and SciPy. Coordinates use the same units as the supplied axes.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.special import elliprg
from scipy.stats import qmc


MIRROR_CHOICES = ("x", "y", "z", "xy", "xz", "yz", "xyz", "octant", "d4h")
_SINGLE_MIRROR_OPS = (
    ((0, 1, 2), (1.0, 1.0, 1.0)),
    ((0, 1, 2), (1.0, 1.0, -1.0)),
)


def _resolve_symmetry(mirror_axis, axes, num_points):
    """Return coordinate permutation, group operations and fundamental-domain flags."""
    if mirror_axis is None:
        order = np.arange(3)
        return None, order, order, (((0, 1, 2), (1.0, 1.0, 1.0)),), False, 2.0 * np.pi
    if mirror_axis not in MIRROR_CHOICES:
        raise ValueError(
            "mirror_axis must be one of 'x', 'y', 'z', 'xy', 'xz', 'yz', "
            "'xyz' ('octant'), 'd4h', or None"
        )
    mode = "xyz" if mirror_axis == "octant" else mirror_axis

    if mode in ("x", "y", "z"):
        if num_points % 2:
            raise ValueError("mirror symmetry requires an even number of points")
        normal_axis = "xyz".index(mode)
        order = np.arange(3)
        order[[normal_axis, 2]] = order[[2, normal_axis]]
        return mode, order, np.argsort(order), _SINGLE_MIRROR_OPS, True, 2.0 * np.pi

    if mode in ("xy", "xz", "yz"):
        if num_points % 4:
            raise ValueError("two-plane mirror symmetry requires num_points divisible by 4")
        mirrored = ["xyz".index(ch) for ch in mode]
        free = next(i for i in range(3) if i not in mirrored)
        order = np.asarray((mirrored[0], mirrored[1], free))
        ops = tuple(
            ((0, 1, 2), (float(sx), float(sy), 1.0))
            for sx in (1, -1) for sy in (1, -1)
        )
        return mode, order, np.argsort(order), ops, False, 0.5 * np.pi

    if mode == "xyz":
        if num_points % 8:
            raise ValueError("octant mirror symmetry requires num_points divisible by 8")
        order = np.arange(3)
        ops = tuple(
            ((0, 1, 2), (float(sx), float(sy), float(sz)))
            for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)
        )
        return mode, order, order, ops, True, 0.5 * np.pi

    # mode == "d4h": 8 octant reflections plus swap of two equal equatorial axes.
    tol = 1e-12 * float(axes.max())
    equal_pair = next(
        ((i, j) for i, j in ((0, 1), (1, 2), (0, 2)) if abs(axes[i] - axes[j]) <= tol),
        None,
    )
    if equal_pair is None:
        raise ValueError("d4h symmetry requires at least two equal semi-axes")
    if num_points % 16:
        raise ValueError("d4h symmetry requires num_points divisible by 16")
    polar = next(i for i in range(3) if i not in equal_pair)
    order = np.asarray((equal_pair[0], equal_pair[1], polar))
    octants = [
        ((0, 1, 2), (float(sx), float(sy), float(sz)))
        for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)
    ]
    swapped = [
        ((1, 0, 2), (float(sx), float(sy), float(sz)))
        for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)
    ]
    return "d4h", order, np.argsort(order), tuple(octants + swapped), True, 0.25 * np.pi


def _in_fundamental_domain(points, *, mode, positive_z, phi_max):
    """Return True if all seed points remain strictly inside the symmetry wedge."""
    if positive_z and np.any(points[:, 2] <= 0.0):
        return False
    if phi_max <= 0.5 * np.pi and (np.any(points[:, 0] <= 0.0) or np.any(points[:, 1] <= 0.0)):
        return False
    if mode == "d4h" and np.any(points[:, 0] <= points[:, 1]):
        return False
    return True


def _project_tangent(points, vectors, axes):
    """Project Cartesian vectors onto the ellipsoid tangent plane at each point."""
    normals = points / axes**2
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return vectors - np.sum(vectors * normals, axis=1, keepdims=True) * normals


def _surface_samples(count, axes, seed, *, positive_z=False, phi_max=2.0 * np.pi):
    """Map sphere samples using the ellipsoid surface-area Jacobian.

    Under x=diag(a,b,c) u, dS=abc*||u/axes|| dOmega. Accepting a
    uniform sphere direction with probability min(axes)*||u/axes||
    therefore samples ellipsoid area, rather than solid angle.
    Scrambled Sobol samples reduce quadrature noise and are reproducible.
    With positive_z, sample only the half above the z=0 plane.
    With phi_max < 2*pi, restrict azimuth to (0, phi_max).
    """
    engine = qmc.Sobol(d=3, scramble=True, seed=seed)
    batch = 1 << max(10, (2 * count - 1).bit_length())
    accepted = []
    remaining = count
    wedge_restricted = phi_max < 2.0 * np.pi
    while remaining:
        draws = engine.random(batch)
        if wedge_restricted:
            interior = ((draws[:, 0] > 1e-12) & (draws[:, 0] < 1.0 - 1e-12)
                        & (draws[:, 1] > 1e-12) & (draws[:, 1] < 1.0 - 1e-12))
            draws = draws[interior]
        z = 1.0 - draws[:, 0] if positive_z else 2.0 * draws[:, 0] - 1.0
        phi = phi_max * draws[:, 1]
        radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        directions = np.column_stack((radius * np.cos(phi), radius * np.sin(phi), z))
        probability = np.linalg.norm(directions * (axes.min() / axes), axis=1)
        selected = directions[draws[:, 2] < probability][:remaining]
        accepted.append(selected * axes)
        remaining -= len(selected)
        # Doubling the total Sobol draw count preserves its balance property.
        batch = engine.num_generated
    return np.concatenate(accepted)


def _riesz3_energy_gradient(seed_points, block_size=256, *, mirror=False, symmetry_ops=None):
    """Mean pair E3 energy and analytic Cartesian gradient for the seed points.

    Blocking bounds temporary storage to O(block_size*N). Because symmetry_ops
    forms an orthogonal group, every symmetry copy contributes the same energy
    and rotated gradient as the seed block.
    """
    if symmetry_ops is None:
        symmetry_ops = _SINGLE_MIRROR_OPS if mirror else (((0, 1, 2), (1.0, 1.0, 1.0)),)
    seed_points = np.asarray(seed_points, dtype=float)
    group_order = len(symmetry_ops)
    if group_order == 1:
        points = seed_points
    else:
        points = np.concatenate(
            [seed_points[:, list(perm)] * signs for perm, signs in symmetry_ops],
            axis=0,
        )
    seed_count = len(seed_points)
    count = len(points)
    pair_count = count * (count - 1) / 2
    seed_gradient = np.empty_like(seed_points)
    energy = 0.0
    for start in range(0, seed_count, block_size):
        stop = min(start + block_size, seed_count)
        squared = cdist(seed_points[start:stop], points, "sqeuclidean")
        squared[np.arange(stop - start), np.arange(start, stop)] = np.inf
        if np.any(squared == 0):
            return np.inf, np.zeros_like(seed_points)
        inverse = squared**-1.5
        energy += float(inverse.sum())
        weights = inverse / squared
        # optimize=False avoids threaded BLAS overhead for this three-column sum.
        weighted_points = np.einsum("ij,jk->ik", weights, points, optimize=False)
        seed_gradient[start:stop] = -3 * group_order * (
            weights.sum(axis=1)[:, None] * seed_points[start:stop] - weighted_points
        ) / pair_count
    return 0.5 * group_order * energy / pair_count, seed_gradient


def _relax_riesz3(points, axes, iterations, *, mirror=False, symmetry_ops=None,
                  mode=None, positive_z=False, phi_max=2.0 * np.pi, grad_tol=1e-5):
    """Minimize E3 by step-capped tangential repulsion directly on the ellipsoid."""
    if symmetry_ops is None:
        symmetry_ops = _SINGLE_MIRROR_OPS if mirror else (((0, 1, 2), (1.0, 1.0, 1.0)),)
        if mirror:
            positive_z = True
    group_order = len(symmetry_ops)
    num_points = len(points) * group_order
    pair_count = num_points * (num_points - 1) / 2
    surface_area = float(4.0 * np.pi * np.prod(axes) * elliprg(*(1.0 / axes**2)))
    spacing = float(np.sqrt(surface_area / num_points))
    max_move = 0.2 * spacing
    force_scale = 3.0 * group_order / (pair_count * spacing**4)

    points = np.array(points, dtype=float, copy=True)
    energy, grad = _riesz3_energy_gradient(points, symmetry_ops=symmetry_ops)
    grad_t = _project_tangent(points, grad, axes)
    initial_energy = energy
    evaluations = 1
    max_grad = float(np.max(np.linalg.norm(grad_t, axis=1)))
    step = max_move / max_grad if max_grad > 0.0 else 0.0
    converged = False
    completed = 0
    message = "Iteration limit reached"

    for iteration in range(iterations):
        if max_grad <= grad_tol * force_scale:
            converged = True
            message = "Tangential gradient tolerance reached"
            break
        max_alpha = max_move / max_grad
        alpha = step if 1e-10 * spacing <= step * max_grad <= max_move else max_alpha
        for _ in range(40):
            candidate = points - alpha * grad_t
            candidate /= np.linalg.norm(candidate / axes, axis=1, keepdims=True)
            if _in_fundamental_domain(candidate, mode=mode, positive_z=positive_z, phi_max=phi_max):
                cand_energy, cand_grad = _riesz3_energy_gradient(
                    candidate, symmetry_ops=symmetry_ops
                )
                evaluations += 1
                if cand_energy < energy:
                    break
            alpha *= 0.5
        else:
            message = "Backtracking reached precision limit"
            break

        cand_grad_t = _project_tangent(candidate, cand_grad, axes)
        disp = candidate - points
        dgrad = cand_grad_t - grad_t
        sy = float(np.sum(disp * dgrad))
        if sy > 0.0:
            if iteration % 2 == 0:
                step = float(np.sum(disp * disp)) / sy
            else:
                yy = float(np.sum(dgrad * dgrad))
                step = sy / yy if yy > 0.0 else alpha * 1.25
        else:
            step = alpha * 1.25

        points = candidate
        energy = cand_energy
        grad_t = cand_grad_t
        max_grad = float(np.max(np.linalg.norm(grad_t, axis=1)))
        completed = iteration + 1

    if max_grad <= grad_tol * force_scale:
        converged = True
        message = "Tangential gradient tolerance reached"
    if iterations > 0 and not converged and completed == 0:
        raise ValueError("E3 relaxation could not find a valid energy-decreasing step")

    diagnostics = {
        "converged": bool(converged),
        "message": message,
        "iterations": int(completed),
        "evaluations": int(evaluations),
        "initial_normalized_mean_pair_energy": float(initial_energy),
        "final_normalized_mean_pair_energy": float(energy),
        "max_tangential_gradient": float(max_grad),
        "relative_tangential_gradient": float(max_grad / force_scale),
    }
    return points, diagnostics


def generate_ellipsoid_points(
    num_points, axes, center=(0.0, 0.0, 0.0), *, iterations=None,
    samples_per_point=64, seed=0, method="riesz3", mirror_axis=None,
    return_diagnostics=False,
):
    """Return an (N,3) array using E3 repulsion by default.

    E3=sum(1/r_ij**3) has repulsive force magnitude proportional to 1/r**4.
    Tangential repulsion with ellipsoid retraction keeps every iterate on the
    surface. The old sampled-centroid method remains available with
    method='centroid'. Neither method certifies equal-area cells or a global
    energy minimum.
    Set mirror_axis to:
      - 'x', 'y', or 'z' for 1-plane reflection (N divisible by 2),
      - 'xy', 'xz', or 'yz' for 2-plane reflection (N divisible by 4),
      - 'xyz' (or 'octant') for 3-plane octant reflection (N divisible by 8),
      - 'd4h' for 16-fold spheroidal symmetry when two semi-axes are equal
        (N divisible by 16).
    The fundamental-domain seed markers come first, followed by their symmetry
    images in deterministic group order.
    With return_diagnostics=True, return (points, optimization_diagnostics).
    """
    axes = np.asarray(axes, dtype=float)
    center = np.asarray(center, dtype=float)
    if (not isinstance(num_points, (int, np.integer)) or num_points <= 0):
        raise ValueError("num_points must be a positive integer")
    if axes.shape != (3,) or not np.all(np.isfinite(axes)) or np.any(axes <= 0):
        raise ValueError("axes must contain three finite positive semi-axis lengths")
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("center must contain three finite coordinates")
    if method not in ("riesz3", "centroid"):
        raise ValueError("method must be 'riesz3' or 'centroid'")
    (mode, coordinate_order, inv_order, symmetry_ops,
     positive_z, phi_max) = _resolve_symmetry(mirror_axis, axes, num_points)
    group_order = len(symmetry_ops)
    if iterations is None:
        iterations = 3000 if method == "riesz3" else 80
    if not isinstance(iterations, (int, np.integer)) or iterations < 0:
        raise ValueError("iterations must be a nonnegative integer")
    if (not isinstance(samples_per_point, (int, np.integer)) or samples_per_point < 8):
        raise ValueError("samples_per_point must be an integer >= 8")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")

    # Work in units of the largest semi-axis, independent of coordinate units.
    scale = axes.max()
    unit_axes = axes[coordinate_order] / scale
    if mode == "d4h":
        eq_axis = 0.5 * (unit_axes[0] + unit_axes[1])
        unit_axes[0] = eq_axis
        unit_axes[1] = eq_axis
    independent_count = num_points // group_order
    points = _surface_samples(
        independent_count, unit_axes, seed, positive_z=positive_z, phi_max=phi_max
    )
    diagnostics = {
        "method": method, "seed": int(seed), "requested_max_iterations": int(iterations),
        "iterations": 0, "converged": num_points == 1,
        "message": "Single marker; no pair interaction" if num_points == 1 else "Relaxation disabled",
        "global_minimum_certified": False,
    }
    if method == "riesz3":
        diagnostics.update(energy_exponent=3, force_magnitude_power=4,
                           energy_coordinate_scale=float(scale))
    if mode is not None:
        diagnostics["mirror_axis"] = mode
        diagnostics["symmetry_group_order"] = group_order
    if iterations and num_points > 1 and method == "riesz3":
        points, optimization = _relax_riesz3(
            points, unit_axes, iterations, symmetry_ops=symmetry_ops,
            mode=mode, positive_z=positive_z, phi_max=phi_max,
        )
        diagnostics.update(optimization)
    elif iterations and num_points > 1:
        # Each sample in the fundamental cone is at least as close to a seed
        # as to any symmetry image, so nearest-marker queries need only seeds.
        samples = _surface_samples(
            max(4096, samples_per_point * independent_count),
            unit_axes, seed + 1, positive_z=positive_z, phi_max=phi_max,
        )
        for iteration in range(iterations):
            _, labels = cKDTree(points).query(samples)
            counts = np.bincount(labels, minlength=independent_count)
            centroids = points.copy()
            occupied = counts > 0
            for axis in range(3):
                sums = np.bincount(labels, weights=samples[:, axis], minlength=independent_count)
                centroids[occupied, axis] = sums[occupied] / counts[occupied]
            movement = _project_tangent(points, centroids - points, unit_axes)
            # Limit the step in ellipsoid coordinates before radial retraction.
            lengths = np.linalg.norm(movement / unit_axes, axis=1)
            movement *= np.minimum(0.8, 0.15 / np.maximum(lengths, 1e-30))[:, None]
            updated = points + movement
            updated /= np.linalg.norm(updated / unit_axes, axis=1)[:, None]
            if positive_z:
                updated[:, 2] = np.abs(updated[:, 2])
            if phi_max <= 0.5 * np.pi:
                updated[:, 0] = np.abs(updated[:, 0])
                updated[:, 1] = np.abs(updated[:, 1])
            if mode == "d4h":
                swap = updated[:, 0] < updated[:, 1]
                updated[swap, :2] = updated[swap, 1::-1]
            change = np.max(np.linalg.norm(updated - points, axis=1))
            points = updated
            if change < 1e-6 / np.sqrt(num_points):
                break
        diagnostics.update(iterations=iteration+1, converged=bool(change < 1e-6 / np.sqrt(num_points)),
                           message="Centroid displacement tolerance reached" if change < 1e-6 / np.sqrt(num_points)
                           else "Centroid iteration limit reached",
                           max_displacement_normalized=float(change))
    if group_order > 1:
        if not _in_fundamental_domain(points, mode=mode, positive_z=positive_z, phi_max=phi_max):
            raise ValueError("a mirror pair collapsed onto the symmetry plane")
        points = np.concatenate(
            [points[:, list(perm)] * signs for perm, signs in symmetry_ops],
            axis=0,
        )
    points = points[:, inv_order] * scale + center
    return (points, diagnostics) if return_diagnostics else points


def estimate_marker_areas(points, axes, center=(0.0, 0.0, 0.0), *,
                          samples_per_point=1024, replicates=4, seed=0):
    """Estimate physical surface Voronoi areas with independent area samples.

    A cell contains the surface locations nearest to its marker in Euclidean
    distance (not geodesic distance). New scrambled Sobol samples, distinct from
    relaxation samples, measure each cell's area fraction. Replicate variation
    estimates quadrature error; it is not an exact confidence bound.

    Returns (areas, area_standard_errors, report), ordered like input points.
    """
    points = np.asarray(points, dtype=float)
    axes = np.asarray(axes, dtype=float)
    center = np.asarray(center, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.all(np.isfinite(points)):
        raise ValueError("points must be a nonempty finite (N,3) array")
    if axes.shape != (3,) or not np.all(np.isfinite(axes)) or np.any(axes <= 0):
        raise ValueError("axes must contain three finite positive semi-axis lengths")
    if center.shape != (3,) or not np.all(np.isfinite(center)):
        raise ValueError("center must contain three finite coordinates")
    if not isinstance(samples_per_point, (int, np.integer)) or samples_per_point < 8:
        raise ValueError("area samples_per_point must be an integer >= 8")
    if not isinstance(replicates, (int, np.integer)) or replicates < 2:
        raise ValueError("area replicates must be an integer >= 2")
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError("area estimation requires distinct marker positions")

    scale = axes.max()
    unit_axes = axes / scale
    local_points = (points - center) / scale
    if np.max(np.abs(np.sum((local_points / unit_axes)**2, axis=1) - 1)) > 1e-8:
        raise ValueError("points must lie on the specified ellipsoid")
    # Carlson's symmetric elliptic integral gives the full smooth surface area:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.elliprg.html
    total_area = float(4 * np.pi * np.prod(unit_axes)
                       * elliprg(*(1 / unit_axes**2)) * scale**2)
    tree = cKDTree(local_points)
    count = len(points)
    sample_count = max(65536, samples_per_point * count)
    per_replicate = (sample_count + replicates - 1) // replicates
    replicate_areas = []
    for replicate in range(replicates):
        hits = np.zeros(count, dtype=np.int64)
        for chunk, start in enumerate(range(0, per_replicate, 262144)):
            chunk_seed = int(np.random.SeedSequence([seed, 10000, replicate, chunk])
                             .generate_state(1)[0])
            samples = _surface_samples(min(262144, per_replicate - start), unit_axes,
                                       chunk_seed)
            _, labels = tree.query(samples)
            hits += np.bincount(labels, minlength=count)
        replicate_areas.append(total_area * (hits / per_replicate))
    replicate_areas = np.asarray(replicate_areas)
    areas = replicate_areas.mean(axis=0)
    standard_errors = replicate_areas.std(axis=0, ddof=1) / np.sqrt(replicates)
    uniform = total_area / count
    relative = areas / uniform - 1
    histogram_counts, histogram_edges = np.histogram(areas / uniform, bins="auto")
    report = {
        "definition": "Surface Voronoi cells defined by nearest Euclidean marker; area estimated by independent area-uniform Sobol samples.",
        "area_units": "coordinate_units_squared",
        "axes": axes.tolist(), "center": center.tolist(), "marker_count": count,
        "total_surface_area": total_area, "total_area_method": "Carlson elliprg",
        "uniform_area": uniform, "estimated_area_sum": float(areas.sum()),
        "area_min": float(areas.min()), "area_mean": float(areas.mean()),
        "area_max": float(areas.max()), "area_rms": float(np.sqrt(np.mean(areas**2))),
        "area_std": float(areas.std()), "area_cv": float(areas.std() / uniform),
        "relative_rms_deviation": float(np.sqrt(np.mean(relative**2))),
        "mean_absolute_relative_deviation": float(np.mean(np.abs(relative))),
        "max_absolute_relative_deviation": float(np.max(np.abs(relative))),
        "area_ratio_percentiles": {str(q): float(np.percentile(areas / uniform, q))
                                   for q in (0, 5, 25, 50, 75, 95, 100)},
        "fraction_within_relative_tolerance": {
            str(tolerance): float(np.mean(np.abs(relative) <= tolerance))
            for tolerance in (0.05, 0.1, 0.2)},
        "histogram": {"area_ratio_edges": histogram_edges.tolist(),
                      "marker_counts": histogram_counts.tolist()},
        "zero_sample_area_count": int(np.count_nonzero(areas == 0)),
        "quadrature": {
            "total_samples": int(per_replicate * replicates),
            "samples_per_replicate": int(per_replicate), "replicates": int(replicates),
            "seed": int(seed), "independent_of_relaxation_samples": True,
            "relative_standard_error_rms": float(np.sqrt(np.mean(standard_errors**2)) / uniform),
            "relative_standard_error_max": float(standard_errors.max() / uniform),
            "note": "Replicate-based estimates of quadrature error, not exact confidence bounds. Increase samples to check convergence.",
        },
    }
    return areas, standard_errors, report


def write_area_reports(output, points, areas, standard_errors, report, *, plot=False):
    """Write a marker-indexed CSV, summary JSON and optional distribution plot."""
    csv_path = output.with_suffix(".areas.csv")
    json_path = output.with_suffix(".areas.json")
    uniform = report["uniform_area"]
    with csv_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("id", "x", "y", "z", "area", "uniform_area", "area_ratio",
                         "relative_deviation_percent", "area_standard_error"))
        for mid, (point, area, error) in enumerate(zip(points, areas, standard_errors)):
            writer.writerow((mid, *point, area, uniform, area / uniform,
                             100 * (area / uniform - 1), error))
    report = dict(report, coordinate_file=str(output), area_file=str(csv_path))
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote marker areas to {csv_path}; summary to {json_path}")
    print(f"Area: total={report['total_surface_area']:.8g}, uniform S/N={uniform:.8g}, "
          f"min={areas.min():.8g}, max={areas.max():.8g}")
    print(f"Area uniformity: relative RMS (=CV)={report['relative_rms_deviation']:.2%}, "
          f"max deviation={report['max_absolute_relative_deviation']:.2%}; "
          f"quadrature standard-error RMS={report['quadrature']['relative_standard_error_rms']:.2%}")
    if report["zero_sample_area_count"]:
        print("WARNING: some cells received no area samples; increase --area-samples-per-point.")
    if plot:
        _plot_areas(output.with_suffix(".areas.png"), points, areas, report)


def _plot_areas(path, points, areas, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ratios = areas / report["uniform_area"]
    deviations = 100 * (ratios - 1)
    fig = plt.figure(figsize=(10.5, 4.5), constrained_layout=True)
    histogram = fig.add_subplot(121)
    histogram.hist(ratios, bins=report["histogram"]["area_ratio_edges"], edgecolor="white")
    histogram.axvline(1, color="black", linestyle="--", label="Uniform area S/N")
    histogram.set(xlabel="Marker area / uniform area", ylabel="Number of markers",
                  title=f"Area CV = {report['area_cv']:.2%}")
    histogram.legend()
    spatial = fig.add_subplot(122, projection="3d")
    limit = max(1.0, float(np.max(np.abs(deviations))))
    scatter = spatial.scatter(*points.T, c=deviations, cmap="coolwarm", vmin=-limit,
                              vmax=limit, s=12, depthshade=False)
    spatial.set(xlabel="X", ylabel="Y", zlabel="Z", title="Local area deviation")
    spatial.set_box_aspect(report["axes"])
    for axis in (spatial.xaxis, spatial.yaxis, spatial.zaxis):
        axis.set_major_locator(MaxNLocator(nbins=3))
    fig.colorbar(scatter, ax=spatial, shrink=0.65, label="Deviation from S/N (%)")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    print(f"Wrote area distribution plot to {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-n", "--num-points", type=int, required=True,
                        help="exact number of Lagrangian markers")
    parser.add_argument("--axes", type=float, nargs=3, required=True,
                        metavar=("A", "B", "C"),
                        help="x/y/z semi-axis lengths in the supplied order, not diameters")
    parser.add_argument("--center", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                        metavar=("X", "Y", "Z"), help="default: 0 0 0 (body coordinates)")
    parser.add_argument("-o", "--output", type=Path, required=True,
                        help="destination coordinate text file")
    parser.add_argument("--method", choices=("riesz3", "centroid"), default="riesz3",
                        help="placement method (default: riesz3, energy sum(1/r**3))")
    parser.add_argument("--iterations", type=int, default=None,
                        help="iteration limit (default: E3 3000, centroid 80; 0 disables)")
    parser.add_argument("--mirror-axis", choices=MIRROR_CHOICES,
                        help="symmetry mode across coordinate planes through the center: "
                             "x/y/z (even N), xy/xz/yz (N%%4==0), xyz/octant (N%%8==0), "
                             "or d4h for spheroids (N%%16==0)")
    parser.add_argument("--samples-per-point", type=int, default=64,
                        help="centroid-method quadrature samples per marker (default: 64; minimum: 8)")
    parser.add_argument("--seed", type=int, default=0, help="reproducible sampling seed (default: 0)")
    parser.add_argument("--area-samples-per-point", type=int, default=1024,
                        help="independent area samples per marker, total across replicates (default: 1024)")
    parser.add_argument("--area-replicates", type=int, default=4,
                        help="independent area sampling replicates, minimum 2 (default: 4)")
    parser.add_argument("--plot-areas", action="store_true",
                        help="also save an area histogram and spatial deviation plot (requires Matplotlib)")
    args = parser.parse_args(argv)
    axes = np.asarray(args.axes, dtype=float)
    try:
        points, optimization = generate_ellipsoid_points(
            args.num_points, axes, args.center, iterations=args.iterations,
            samples_per_point=args.samples_per_point, seed=args.seed, method=args.method,
            mirror_axis=args.mirror_axis, return_diagnostics=True,
        )
        areas, standard_errors, report = estimate_marker_areas(
            points, axes, args.center, samples_per_point=args.area_samples_per_point,
            replicates=args.area_replicates, seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # 17 significant digits retain double precision, including small geometries.
    np.savetxt(args.output, points, fmt="%.17g", header="X Y Z", comments="# ")
    print(f"Wrote {len(points)} points to {args.output}")
    print(f"Semi-axes (x, y, z): {axes.tolist()}")
    print(f"Placement: {args.method}, iterations={optimization['iterations']}, "
          f"converged={optimization['converged']}; {optimization['message']}")
    if not optimization["converged"]:
        print("WARNING: placement has not met its stopping criterion; inspect diagnostics or increase --iterations.")
    report["optimization"] = optimization
    if len(points) > 1:
        distances = cKDTree(points).query(points, k=2)[0][:, 1]
        print(f"Nearest-neighbor distance: min={distances.min():.8g}, "
              f"mean={distances.mean():.8g}, max={distances.max():.8g}, "
              f"CV={distances.std()/distances.mean():.2%}")
    write_area_reports(args.output, points, areas, standard_errors, report, plot=args.plot_areas)


if __name__ == "__main__":
    main()
