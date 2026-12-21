"""Tests for amspaint.optimize.swap_planner (Z-layer swap counting and island cleanup)."""

from __future__ import annotations

import itertools
import time

import numpy as np
import pytest
import trimesh

from amspaint.optimize.swap_planner import (
    FlushVolumeConfig,
    SwapPlanner,
    compute_flush_volumes_matrix,
    compute_rack_flush_volumes,
    compute_swap_stats,
    merge_small_islands,
    optimize_layer_swap_order,
    plan_mesh_swap_order,
)
from amspaint.presets.spools import SpoolRack, SpoolSlot, default_rack, parse_spools_spec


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


def test_asymmetric_cielab_flush_matrix_physics_and_metrics() -> None:
    colors = ["#000000", "#FFFFFF", "#C12E1F", "#F4EE2A"]
    for metric in ("ciede2000", "cie76"):
        res = compute_flush_volumes_matrix(colors, config=FlushVolumeConfig(metric=metric))
        mat = res.matrix_mm3
        vec = res.vector_mm3
        assert mat.shape == (4, 4)
        assert vec.shape == (8,)
        np.testing.assert_array_equal(np.diag(mat), np.zeros(4))
        off_diag = mat[~np.eye(4, dtype=bool)]
        assert np.all(off_diag >= 107.0)
        assert np.all(off_diag <= 800.0)

        # Dark -> Light must require substantially higher purge than Light -> Dark
        assert mat[0, 1] > 2.5 * mat[1, 0], f"{metric}: Black->White={mat[0, 1]} vs White->Black={mat[1, 0]}"
        # High-chroma Red -> White must exceed White -> Red
        assert mat[2, 1] > 2.0 * mat[1, 2], f"{metric}: Red->White={mat[2, 1]} vs White->Red={mat[1, 2]}"
        # Unload of black > unload of white; load of white > load of black
        assert vec[0] > vec[2]
        assert vec[3] > vec[1]

    # Cross-polymer transition (PLA <-> PETG) adds material_change_bonus_mm3
    same_mat = compute_flush_volumes_matrix(
        ["#808080", "#909090"],
        filament_types=["PLA", "PLA"],
    ).matrix_mm3
    diff_mat = compute_flush_volumes_matrix(
        ["#808080", "#909090"],
        filament_types=["PLA", "PETG"],
    ).matrix_mm3
    assert diff_mat[0, 1] > same_mat[0, 1] + 80.0

    # SpoolRack integration and Bambu project_settings formatting
    rack = default_rack(8)
    rack_res = compute_rack_flush_volumes(rack)
    ps = rack_res.to_project_settings_dict()
    assert len(ps["flush_volumes_matrix"]) == 64
    assert len(ps["flush_volumes_vector"]) == 16
    assert ps["flush_volumes_matrix"][0] == "0"
    assert all(isinstance(v, str) for v in ps["flush_volumes_matrix"])


def test_held_karp_tsp_matches_bruteforce_global_optimum() -> None:
    colors = ["#000000", "#FFFFFF", "#C12E1F", "#F4EE2A"]
    flush_mat = compute_flush_volumes_matrix(colors).matrix_mm3

    # 4 layers with varying active slot subsets across 4 colors
    layer_active = np.array(
        [
            [True, True, True, False],
            [True, True, True, True],
            [True, False, True, True],
            [True, True, True, True],
        ],
        dtype=bool,
    )

    plan = optimize_layer_swap_order(layer_active, flush_mat)
    assert plan.used_exact_dp is True

    # Brute-force enumerate EVERY valid multi-layer permutation sequence
    per_layer_perms = [
        list(itertools.permutations(np.flatnonzero(layer_active[row]).tolist()))
        for row in range(layer_active.shape[0])
    ]
    best_bf = float("inf")
    for seq in itertools.product(*per_layer_perms):
        cost = 0.0
        prev: int | None = None
        for layer_ord in seq:
            for s in layer_ord:
                if prev is not None and prev != s:
                    cost += float(flush_mat[prev, s])
                prev = s
        best_bf = min(best_bf, cost)

    assert abs(plan.total_flush_mm3 - best_bf) < 1e-6
    assert plan.total_flush_mm3 < plan.naive_flush_mm3
    assert plan.flush_saved_mm3 > 0.0
    assert plan.flush_pct_saved > 0.0
    assert abs(plan.layer_flush_mm3.sum() - plan.total_flush_mm3) < 1e-6

    # Re-evaluate reconstructed layer_orders directly to verify exact consistency
    recomputed = 0.0
    swaps = 0
    prev_slot: int | None = None
    for row_idx, order in enumerate(plan.layer_orders):
        expected_set = set(np.flatnonzero(layer_active[row_idx]).tolist())
        assert set(order) == expected_set
        assert len(order) == len(expected_set)
        for s in order:
            if prev_slot is not None and prev_slot != s:
                recomputed += float(flush_mat[prev_slot, s])
                swaps += 1
            prev_slot = s
    assert abs(recomputed - plan.total_flush_mm3) < 1e-6
    assert swaps == plan.total_swaps


def test_held_karp_tsp_full_16_ams_slots_exact_and_fast() -> None:
    rack = default_rack(16)
    flush_mat = compute_rack_flush_volumes(rack).matrix_mm3

    # 30 layers: 10 layers with 6 slots, 10 layers with ALL 16 slots, 10 layers with 8 slots
    layer_active = np.zeros((30, 16), dtype=bool)
    layer_active[0:10, :6] = True
    layer_active[10:20, :] = True
    layer_active[20:30, 8:] = True

    t0 = time.perf_counter()
    plan = optimize_layer_swap_order(layer_active, flush_mat)
    elapsed_s = time.perf_counter() - t0

    assert plan.used_exact_dp is True
    assert plan.total_flush_mm3 < plan.naive_flush_mm3
    assert plan.flush_pct_saved > 10.0
    assert elapsed_s < 5.0
    for idx in range(30):
        expected = set(np.flatnonzero(layer_active[idx]).tolist())
        assert set(plan.layer_orders[idx]) == expected
        assert len(plan.layer_orders[idx]) == len(expected)


def test_swap_planner_and_plan_mesh_swap_order_integration() -> None:
    # Build 3 side-by-side vertical columns: slot 0 (Black), slot 1 (White), slot 2 (Red)
    cols = []
    for i in range(3):
        b = trimesh.creation.box(extents=(6.0, 6.0, 4.0))
        b.apply_translation((i * 10.0, 0.0, 2.0))
        cols.append(b)
    mesh = trimesh.util.concatenate(cols)
    face_slots = np.concatenate(
        [np.full(len(c.faces), idx, dtype=np.int32) for idx, c in enumerate(cols)]
    )
    rack = parse_spools_spec("#000000:black;#FFFFFF:white;#C12E1F:red")
    flush_res = compute_rack_flush_volumes(rack)

    planner = SwapPlanner(
        mesh.vertices,
        mesh.faces,
        face_slots,
        layer_height_mm=0.20,
        rack=rack,
    )
    plan_a = planner.plan_swap_order()
    plan_b = plan_mesh_swap_order(
        mesh.vertices,
        mesh.faces,
        face_slots,
        flush_res.matrix_mm3,
        layer_height_mm=0.20,
    )
    assert abs(plan_a.total_flush_mm3 - plan_b.total_flush_mm3) < 1e-6
    assert plan_a.layer_orders == plan_b.layer_orders
    assert plan_a.total_flush_mm3 < plan_a.naive_flush_mm3
    assert plan_a.total_swaps < plan_a.naive_swaps

    # Planner without rack or flush_matrix raises ValueError
    bare_planner = SwapPlanner(mesh.vertices, mesh.faces, face_slots)
    with pytest.raises(ValueError, match="flush_matrix_mm3"):
        bare_planner.plan_swap_order()

    # Single-slot rack produces valid (1,1) matrix and (2,) vector
    single_rack = SpoolRack(name="Single", slots=[SpoolSlot(0, "White", "#FFFFFF")])
    single_res = compute_rack_flush_volumes(single_rack)
    assert single_res.matrix_mm3.shape == (1, 1)
    assert single_res.matrix_mm3[0, 0] == 0.0
    assert single_res.vector_mm3.shape == (2,)
    assert np.all(single_res.vector_mm3 == 140.0)


def test_flush_matrix_and_tsp_edge_cases_single_slot_duplicates_unknown_polymers() -> None:
    # 1-slot Held-Karp TSP produces zero swaps and zero flush across active & empty layers
    single_mat = compute_flush_volumes_matrix(["#FFFFFF"]).matrix_mm3
    plan_one = optimize_layer_swap_order(
        np.array([[True], [True], [False], [True]], dtype=bool),
        single_mat,
    )
    assert plan_one.used_exact_dp is True
    assert plan_one.total_swaps == 0
    assert plan_one.total_flush_mm3 == 0.0
    assert plan_one.layer_orders == [(0,), (0,), (), (0,)]

    # Duplicate filament colors & unknown polymer types remain finite, bounded, with zero diagonal
    dup_res = compute_flush_volumes_matrix(
        ["#FFFFFF", "#FFFFFF", "#000000"],
        filament_types=["PLA", "PA6-CF", "UNKNOWN_POLYMER"],
    )
    assert dup_res.matrix_mm3.shape == (3, 3)
    np.testing.assert_array_equal(np.diag(dup_res.matrix_mm3), np.zeros(3))
    assert dup_res.matrix_mm3[0, 1] > 107.0  # cross-polymer bonus even for identical colors
    assert dup_res.matrix_mm3[2, 0] > 2.0 * dup_res.matrix_mm3[0, 2]

    # Non-zero diagonal in a custom flush matrix must never penalize carryover transitions
    custom_nonzero_diag = np.array([[500.0, 100.0], [100.0, 500.0]], dtype=np.float64)
    plan_diag = optimize_layer_swap_order(
        np.array([[True, True], [True, True]], dtype=bool),
        custom_nonzero_diag,
    )
    assert plan_diag.total_swaps == 2
    assert plan_diag.total_flush_mm3 == pytest.approx(200.0)
