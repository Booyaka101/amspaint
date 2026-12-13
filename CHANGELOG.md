# Changelog

All notable changes to AMSPaint are documented in this file.

## [1.0.0] - 2026-12-13

### Added
- **Mesh Preparation & High-Poly Proxy Projection** (`src/amspaint/mesh/loader.py`): STL, OBJ, 3MF, PLY, OFF, and GLB/GLTF loading with degenerate/duplicate face cleanup, optional PyMeshLab manifold repair, bounding-box normalization, automatic quadric decimation above 100k triangles, and normal-weighted KD-tree label projection back to full resolution.
- **Windows-Safe Multi-View Offscreen Renderer** (`src/amspaint/render/moderngl_views.py`): Standalone ModernGL 3.30 renderer generating Fibonacci sphere viewpoints with unantialiased 24-bit face-ID maps (`0xFFFFFF` clear sentinel, zero MSAA/edge bleed), view-space normal maps, and three-point clay shaded renders.
- **SAM 2.1 3D Lifting & SigLIP Region Matching** (`src/amspaint/segment/sam_lifter.py`, `src/amspaint/segment/siglip_matcher.py`): Native `transformers` `Sam2Model` + `Sam2Processor` (`facebook/sam2.1-hiera-large`) multi-view mask generation, cross-view mutual best-buddy Leiden clustering via `python-igraph`, vectorized alpha-expansion min-cut boundary snapping, and `google/siglip-base-patch16-384` zero-shot prompt + reference-image scoring with per-prompt calibration and geometric/dominant fallback.
- **AMS Spool Presets & Z-Layer Swap Optimizer** (`src/amspaint/presets/spools.py`, `src/amspaint/optimize/swap_planner.py`): 62 bundled Bambu Lab (PLA Basic, PLA Matte, PLA Silk, PETG HF/Basic) and Generic presets, 4-to-16 spool racks, exact minimum-swap Z-layer DP counting, and deterministic region-adjacency island cleanup.
- **Native Bambu Studio & OrcaSlicer `.3mf` Export** (`src/amspaint/export/bambu_3mf.py`, `src/amspaint/export/project_io.py`): Production-extension OPC `.3mf` writer and strict round-trip validator emitting uppercase `CONST_FILAMENTS` `paint_color` codes, `BambuStudio-01.10.01.50` metadata, `Metadata/model_settings.config`, `Metadata/project_settings.config`, and `.amspaint` project snapshots.
- **FastAPI Studio, Three.js Viewport & Typer CLI** (`src/amspaint/server.py`, `src/amspaint/cli.py`, `src/amspaint/static/`): Interactive 100vh dark-mode 3D workbench with vendored Three.js `OrbitControls`, sharp non-indexed triangle colors, live Purge vs Detail slider, region inspector and brush overrides, SSE job streaming, and `amspaint doctor|ui|paint|inspect-3mf` commands.
- **Procedural Examples, Test Suite & CI** (`examples/`, `tests/`, `.github/workflows/ci.yml`): Procedural multi-part STL fixtures (`dragon_stylized.stl`, `mech_bust.stl`, `cube_sphere.stl`), 29 unit and RTX 4090 end-to-end tests, and GitHub Actions CPU test + wheel packaging workflow.
