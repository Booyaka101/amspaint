"""Tests for amspaint.mesh.loader (cleanup, normalization, >100k decimation, KD-tree projection)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from amspaint.mesh.loader import MeshLoadError, load_and_prepare_mesh, project_face_labels

EXAMPLES_DIR = Path(__file__).resolve().parents[1] / "examples"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


@pytest.mark.parametrize(
    ("base_dir", "filename", "min_faces"),
    [
        (FIXTURES_DIR, "cube_sphere.stl", 5000),
        (EXAMPLES_DIR, "3dbenchy.stl", 20000),
        (EXAMPLES_DIR, "spot_cow.stl", 15000),
        (EXAMPLES_DIR, "bob_duck.stl", 20000),
        (EXAMPLES_DIR, "blub_goldfish.stl", 20000),
    ],
)
def test_load_example_stl_fixtures(base_dir: Path, filename: str, min_faces: int) -> None:
    path = base_dir / filename
    assert path.exists(), f"Missing example fixture: {path}"
    bundle = load_and_prepare_mesh(path)
    assert bundle.stats.cleaned_faces >= min_faces
    assert bundle.stats.proxy_faces == bundle.stats.cleaned_faces
    assert not bundle.is_decimated
    # Proxy vertices must lie within [-1, 1]^3
    assert np.all(bundle.proxy_mesh.vertices >= -1.0001)
    assert np.all(bundle.proxy_mesh.vertices <= 1.0001)
    # Round-trip normalization
    restored = bundle.denormalize_points(bundle.normalize_points(bundle.full_mesh.vertices))
    np.testing.assert_allclose(restored, bundle.full_mesh.vertices, atol=1e-6)


def test_clean_mesh_removes_degenerate_and_duplicate_faces(tmp_path: Path) -> None:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [10.0, 0.0, 0.0],
            [0.0, 10.0, 0.0],
            [0.0, 0.0, 10.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2],
            [0, 1, 2],  # exact duplicate
            [0, 0, 1],  # degenerate (repeated index)
            [0, 1, 3],
            [1, 2, 3],
            [0, 2, 3],
        ],
        dtype=np.int64,
    )
    raw = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    obj_path = tmp_path / "dirty.obj"
    raw.export(obj_path)

    bundle = load_and_prepare_mesh(obj_path)
    assert bundle.stats.raw_faces == 6
    assert bundle.stats.cleaned_faces == 4
    assert bundle.stats.degenerate_faces_removed == 1
    assert bundle.stats.duplicate_faces_removed == 1


def test_decimation_and_kdtree_label_projection_over_100k_faces(tmp_path: Path) -> None:
    # UV sphere with 240 rings x 240 sectors -> ~114,720 triangles (> 100k threshold)
    sphere = trimesh.creation.uv_sphere(radius=25.0, count=[240, 240])
    assert len(sphere.faces) > 100_000
    stl_path = tmp_path / "highres_sphere.stl"
    sphere.export(stl_path)

    stages: list[str] = []
    bundle = load_and_prepare_mesh(
        stl_path,
        decimate_threshold=100_000,
        proxy_target_faces=60_000,
        progress_cb=lambda stage, _frac, _msg: stages.append(stage),
    )

    assert "mesh_decimate" in stages
    assert bundle.is_decimated
    assert bundle.stats.cleaned_faces > 100_000
    assert bundle.stats.proxy_faces < bundle.stats.cleaned_faces
    assert bundle.stats.proxy_faces <= 65_000

    # Assign hemisphere labels on proxy (z >= 0 -> 1, z < 0 -> 0) and project back to full mesh
    proxy_z = bundle.proxy_mesh.triangles_center[:, 2]
    proxy_labels = (proxy_z >= 0.0).astype(np.int32)
    projected = bundle.project_labels_to_full(proxy_labels)

    assert projected.shape == (len(bundle.full_mesh.faces),)
    assert projected.dtype == np.int32
    assert set(np.unique(projected)).issubset({0, 1})

    full_z_norm = bundle.normalize_points(bundle.full_mesh.triangles_center)[:, 2]
    expected = (full_z_norm >= 0.0).astype(np.int32)
    # Exclude tiny band right at equator z=0 where decimated edges straddle z=0
    away_from_equator = np.abs(full_z_norm) > 0.03
    accuracy = float(np.mean(projected[away_from_equator] == expected[away_from_equator]))
    assert accuracy > 0.995


def test_normal_weighted_projection_prevents_thin_wall_bleed() -> None:
    # Two parallel plates separated by 0.02 in Z with opposite normals:
    # proxy has front (+Z normal, label 1) at z=0.01 and back (-Z normal, label 2) at z=-0.01.
    # Full centroid at z=0.0 (equidistant) with +Z normal must pick label 1, not label 2.
    proxy_centroids = np.array([[0.0, 0.0, 0.01], [0.0, 0.0, -0.01]], dtype=np.float64)
    proxy_normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    proxy_labels = np.array([1, 2], dtype=np.int32)

    full_centroids = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    full_normals = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]], dtype=np.float64)

    out = project_face_labels(
        proxy_centroids=proxy_centroids,
        proxy_normals=proxy_normals,
        proxy_labels=proxy_labels,
        full_centroids=full_centroids,
        full_normals=full_normals,
        normal_weight=0.25,
        k_neighbors=2,
    )
    assert out.tolist() == [1, 2]


def test_load_missing_or_unsupported_mesh_raises(tmp_path: Path) -> None:
    with pytest.raises(MeshLoadError):
        load_and_prepare_mesh(tmp_path / "does_not_exist.stl")

    bad_ext = tmp_path / "bad.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(MeshLoadError):
        load_and_prepare_mesh(bad_ext)
