"""Tests for amspaint.optimize.swap_planner (Z-layer swap counting and island cleanup)."""

from __future__ import annotations

import numpy as np
import trimesh

from amspaint.optimize.swap_planner import SwapPlanner, compute_swap_stats, merge_small_islands


def test_z_layer_swap_counting_banded_vs_interleaved() -> None:
    # Build two separate vertical columns side by side: Z from 0 to 10 mm (50 layers at 0.20mm)
    left = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    left.apply_translation((-10.0, 0.0, 5.0))
    right = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
    right.apply_translation((10.0, 0.0, 5.0))
    mesh = trimesh.util.concatenate([left, right])

    n_left = len(left.faces)
    n_total = len(mesh.faces)

    # Case 1: Both columns same slot -> 0 swaps
    same_slots = np.zeros(n_total, dtype=np.int32)
    stats_same = compute_swap_stats(mesh.vertices, mesh.faces, same_slots, layer_height_mm=0.20)
    assert stats_same.total_layers == 50
    assert stats_same.total_swaps == 0
    assert stats_same.swap_affected_layers == 0
    assert stats_same.estimated_purge_grams == 0.0

    # Case 2: Left column slot 0, right column slot 1 -> every layer has 2 spools -> 50 swaps
    split_slots = np.zeros(n_total, dtype=np.int32)
    split_slots[n_left:] = 1
    stats_split = compute_swap_stats(mesh.vertices, mesh.faces, split_slots, layer_height_mm=0.20)
    assert stats_split.total_layers == 50
    assert stats_split.swap_affected_layers == 50
    assert stats_split.total_swaps == 50
    assert stats_split.unique_spools_used == [0, 1]
    assert abs(stats_split.estimated_purge_grams - 50 * 0.45) < 1e-6


def test_z_band_transition_only_counts_one_swap() -> None:
    # Bottom box Z in [0, 4], top box Z in [4, 8] -> 40 layers at 0.20mm, only 1 transition swap
    bottom = trimesh.creation.box(extents=(10.0, 10.0, 4.0))
    bottom.apply_translation((0.0, 0.0, 2.0))
    top = trimesh.creation.box(extents=(10.0, 10.0, 4.0))
    top.apply_translation((0.0, 0.0, 6.0))
    mesh = trimesh.util.concatenate([bottom, top])

    slots = np.zeros(len(mesh.faces), dtype=np.int32)
    slots[len(bottom.faces):] = 1
    stats = compute_swap_stats(mesh.vertices, mesh.faces, slots, layer_height_mm=0.20)
    assert stats.total_layers == 40
    assert stats.total_swaps == 1


def test_island_cleanup_reduces_swaps_and_preserves_major_regions() -> None:
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=20.0)
    centroids_z = sphere.triangles_center[:, 2]

    # Major split: top hemisphere slot 1, bottom hemisphere slot 0
    face_slots = (centroids_z >= 0.0).astype(np.int32)

    # Inject 24 isolated 1-2 face noisy islands of slot 2 & slot 3 scattered across different Z heights
    rng = np.random.default_rng(42)
    planner = SwapPlanner(sphere.vertices, sphere.faces, face_slots, layer_height_mm=0.20)
    # Pick well-separated faces so they remain isolated islands
    candidates = np.linspace(10, len(sphere.faces) - 10, 40, dtype=int)
    for idx in candidates:
        # Ensure neighbors aren't also flipped
        face_slots[idx] = int(rng.choice([2, 3]))

    res_before = planner.analyze(face_slots)
    result = planner.merge_small_islands(
        min_faces=8,
        min_area_mm2=25.0,
        target_swaps_slider=0.6,
        face_slots=face_slots,
    )

    assert result.before_swaps == res_before.total_swaps
    assert result.after_swaps < result.before_swaps
    assert result.swaps_saved > 0
    assert result.pct_saved > 0.0
    assert result.purge_grams_saved > 0.0
    assert result.merged_island_count > 0
    assert result.remaining_island_count < result.initial_island_count
    # Major slots 0 and 1 must both survive
    assert set(result.after_stats.unique_spools_used) == {0, 1}


def test_swap_planner_100k_faces_performance() -> None:
    sphere = trimesh.creation.uv_sphere(radius=25.0, count=[230, 220])
    assert len(sphere.faces) > 100_000
    face_slots = (sphere.triangles_center[:, 2] >= 0.0).astype(np.int32)
    # Add some scattered single-face speckles
    face_slots[::2500] = 2

    result = merge_small_islands(
        sphere.vertices,
        sphere.faces,
        face_slots,
        min_faces=8,
        min_area_mm2=2.0,
        target_swaps_slider=0.5,
    )
    assert result.after_swaps < result.before_swaps
    assert result.elapsed_ms < 2000.0
    profile = result.after_stats.to_dict()["layer_swap_profile"]
    assert 0 < len(profile) <= 160


def test_disconnected_multi_shell_merging_and_progressive_slider() -> None:
    # Build a major column (slot 0) surrounded by 10 small disconnected spheres/boxes (slots 1..3)
    body = trimesh.creation.box(extents=(24.0, 24.0, 30.0))
    body.apply_translation((0.0, 0.0, 15.0))
    parts = [body]
    part_slots = [0]

    for i in range(10):
        tiny = trimesh.creation.icosphere(subdivisions=1, radius=1.8)
        z_c = 2.0 + i * 2.7
        tiny.apply_translation((15.0 + (i % 3) * 0.5, 0.0, z_c))
        parts.append(tiny)
        part_slots.append(1 + (i % 3))

    mesh = trimesh.util.concatenate(parts)
    face_slots = np.concatenate(
        [np.full(len(p.faces), s, dtype=np.int32) for p, s in zip(parts, part_slots)]
    )

    planner = SwapPlanner(mesh.vertices, mesh.faces, face_slots, layer_height_mm=0.20)
    res_zero = planner.merge_small_islands(min_faces=0, min_area_mm2=0.0, target_swaps_slider=0.0)
    res_mid = planner.merge_small_islands(min_faces=25, min_area_mm2=60.0, target_swaps_slider=0.5)
    res_high = planner.merge_small_islands(min_faces=25, min_area_mm2=60.0, target_swaps_slider=1.0)

    assert res_zero.after_swaps == res_zero.before_swaps
    assert res_zero.merged_island_count == 0
    assert res_mid.merged_island_count > 0
    assert res_mid.after_swaps < res_zero.before_swaps
    assert res_high.after_swaps <= res_mid.after_swaps
    assert len(res_high.after_stats.to_dict()["layer_swap_profile"]) <= 160
