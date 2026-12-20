"""AMSPaint CLI: offline GPU multi-color 3D mesh auto-painting and .3mf export."""

from __future__ import annotations

import sys
import threading
import time
import webbrowser
from pathlib import Path

import numpy as np
import typer

from amspaint import __version__

app = typer.Typer(
    name="amspaint",
    help="Offline RTX 4090 multi-color 3D mesh auto-painter for Bambu Studio and OrcaSlicer (.3mf).",
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"amspaint {__version__}")
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show AMSPaint version and exit.",
    ),
) -> None:
    """AMSPaint multi-color 3D auto-painting CLI."""


@app.command()
def doctor(
    download: bool = typer.Option(
        False,
        "--download",
        help="Download any missing ungated HuggingFace models immediately without prompting.",
    ),
) -> None:
    """Check Python, PyTorch/CUDA VRAM, ModernGL context, HF_HOME model caches, and slicers."""
    from amspaint.server import _hf_model_cache_status, inspect_environment

    info = inspect_environment()
    typer.echo(f"AMSPaint: {info['version']}")
    typer.echo(f"Python:   {info['python_version']} ({info['python_executable']})")
    typer.echo(
        f"PyTorch:  {info['torch_version']} | CUDA: {info['cuda_available']} | "
        f"GPU: {info['gpu_name']} | VRAM: {info['vram_free_gb']}/{info['vram_total_gb']} GB | "
        f"bf16: {info['bf16_supported']}"
    )
    mgl_state = "OK" if info["moderngl_ok"] else "FAILED"
    typer.echo(
        f"ModernGL: {info['moderngl_version']} | Standalone Context: {mgl_state} "
        f"({info['opengl_renderer']})"
    )
    typer.echo(f"HF_HOME:  {info['hf_home']}")

    hf_home = Path(info["hf_home"])
    for mod in info["models"]:
        repo_id = mod["repo_id"]
        if mod["cached"]:
            typer.echo(
                f"  [cached]  {repo_id} ({mod['disk_human']}, ungated)"
            )
        else:
            typer.echo(
                f"  [missing] {repo_id} (ungated, not yet downloaded)"
            )
            should_dl = download
            if not should_dl and sys.stdin.isatty():
                should_dl = typer.confirm(
                    f"Download ungated model {repo_id} to {hf_home} now?",
                    default=False,
                )
            if should_dl:
                from huggingface_hub import snapshot_download

                typer.echo(f"Downloading {repo_id}...")
                snapshot_download(repo_id=repo_id)
                updated = _hf_model_cache_status(repo_id, hf_home)
                typer.echo(
                    f"  [cached]  {repo_id} ({updated['disk_human']}, ungated)"
                )

    typer.echo("Slicers & Companion Tools:")
    slicers = info["slicers"]
    if not slicers:
        typer.echo("  None detected in PATH or standard Windows locations.")
    else:
        for item in slicers:
            typer.echo(f"  [found]   {item['name']}: {item['path']}")


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", "--host", help="Host interface to bind."),
    port: int = typer.Option(8422, "--port", help="TCP port for the FastAPI studio."),
    no_browser: bool = typer.Option(
        False, "--no-browser", help="Do not open a browser tab automatically."
    ),
) -> None:
    """Launch the interactive Three.js AMSPaint web studio on 127.0.0.1:8422."""
    import uvicorn

    from amspaint.server import create_app

    url = f"http://{host}:{port}"
    typer.echo(f"Starting AMSPaint v{__version__} studio at {url}")
    if not no_browser:
        def _open() -> None:
            time.sleep(0.8)
            webbrowser.open(url)

        threading.Thread(target=_open, daemon=True).start()

    try:
        uvicorn.run(create_app(), host=host, port=port, log_level="info")
    except OSError as exc:
        typer.secho(f"Failed to start server on {url}: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)


@app.command()
def paint(
    input_mesh: Path = typer.Argument(
        ..., help="Input 3D mesh (.stl, .obj, .3mf, .ply, .off, .glb, or .gltf)."
    ),
    spools: str | None = typer.Option(
        None,
        "--spools",
        "-s",
        help="Semicolon-separated spool specs, e.g. '#1A1A1A:eyes,belt;#C12E1F:scales'.",
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        help="Output Bambu/Orca .3mf path (defaults to <stem>_painted.3mf).",
    ),
    mode: str = typer.Option(
        "auto",
        "--mode",
        help="Painting engine: 'auto' (texture when mesh has colors and no text prompts), 'ai', or 'texture'.",
    ),
    auto_spools: int | None = typer.Option(
        None,
        "--auto-spools",
        min=4,
        max=16,
        help="Auto-pick N (4..16) Bambu filament presets from surface colors in texture mode.",
    ),
    subdivide_edges: bool = typer.Option(
        True,
        "--subdivide-edges/--no-subdivide-edges",
        help="Adaptively subdivide triangles across high-contrast texture edges (manifold).",
    ),
    layer_height: float = typer.Option(
        0.20, "--layer-height", min=0.04, max=1.0, help="Slice layer height in mm."
    ),
    min_island_faces: int = typer.Option(
        12, "--min-island-faces", min=0, help="Minimum triangle count per color island."
    ),
    min_island_area: float = typer.Option(
        4.0, "--min-island-area", min=0.0, help="Minimum surface area (mm^2) per color island."
    ),
    slider: float = typer.Option(
        0.15, "--slider", min=0.0, max=1.0, help="Purge vs detail cleanup aggressiveness (0..1)."
    ),
    views: int = typer.Option(
        16, "--views", min=4, max=32, help="Number of Fibonacci sphere viewpoints (AI mode)."
    ),
    engine: str = typer.Option(
        "auto", "--engine", help="Semantic painter engine: auto, qwen_vl, or siglip."
    ),
    style: str = typer.Option(
        "", "--style", help="Optional overall painting style hint for Qwen3-VL."
    ),
    symmetry: bool = typer.Option(
        True, "--symmetry/--no-symmetry", help="Enforce bilateral mirror symmetry on segmented parts."
    ),
    preview: bool = typer.Option(
        False, "--preview", help="Save a shaded PNG preview next to the output .3mf."
    ),
) -> None:
    """Paint a 3D mesh (CPU Texture Quantizer or GPU SAM 2.1 + Qwen3-VL / SigLIP) and export a native .3mf."""
    if not input_mesh.exists():
        typer.secho(f"Input mesh not found: {input_mesh}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    mode_norm = mode.strip().lower()
    if mode_norm not in ("auto", "ai", "texture"):
        typer.secho(
            f"Invalid --mode {mode!r}; expected one of: auto, ai, texture.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)

    engine_norm = engine.strip().lower()
    if engine_norm not in ("auto", "qwen_vl", "siglip"):
        typer.secho(
            f"Invalid --engine {engine!r}; expected one of: auto, qwen_vl, siglip.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(1)

    from amspaint.export.bambu_3mf import export_bambu_3mf
    from amspaint.mesh.loader import MeshLoadError, load_and_prepare_mesh
    from amspaint.presets.spools import default_rack, parse_spools_spec
    from amspaint.server import (
        execute_paint_pipeline,
        execute_texture_paint_pipeline,
        render_preview_png,
        resolve_paint_mode,
    )

    try:
        rack = parse_spools_spec(spools) if spools else default_rack(auto_spools or 4)
    except ValueError as exc:
        typer.secho(f"Invalid --spools spec: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    has_explicit_prompts = bool(spools and any(slot.prompt.strip() for slot in rack.slots))
    out_path = out or input_mesh.with_name(f"{input_mesh.stem}_painted.3mf")
    last_stage = {"stage": ""}

    def _on_progress(stage: str, frac: float, msg: str) -> None:
        if stage != last_stage["stage"] or frac >= 1.0:
            last_stage["stage"] = stage
            typer.echo(f"[{stage}] {msg}")

    try:
        bundle = load_and_prepare_mesh(input_mesh, progress_cb=_on_progress)
        resolved_mode = resolve_paint_mode(
            mode_norm,
            bundle,
            rack,
            has_explicit_prompts=has_explicit_prompts,
        )
        if auto_spools is not None and resolved_mode != "texture":
            raise ValueError("--auto-spools requires texture mode on a textured or vertex-colored mesh.")

        if resolved_mode == "texture":
            res = execute_texture_paint_pipeline(
                bundle,
                rack,
                subdivide_edges=subdivide_edges,
                auto_spools=auto_spools,
                layer_height_mm=layer_height,
                min_faces=min_island_faces,
                min_area_mm2=min_island_area,
                slider=slider,
                progress_cb=_on_progress,
            )
        else:
            res = execute_paint_pipeline(
                bundle,
                rack,
                num_views=views,
                layer_height_mm=layer_height,
                min_faces=min_island_faces,
                min_area_mm2=min_island_area,
                slider=slider,
                matcher_backend=engine_norm,  # type: ignore[arg-type]
                style_prompt=style,
                auto_symmetry=symmetry,
                progress_cb=_on_progress,
            )

        out_bundle = res.bundle
        out_rack = res.rack or rack
        export_bambu_3mf(
            out_path,
            vertices=np.asarray(out_bundle.full_mesh.vertices, dtype=np.float64),
            faces=np.asarray(out_bundle.full_mesh.faces, dtype=np.int64),
            face_slots=res.optimization.updated_face_slots,
            rack=out_rack,
            model_name=input_mesh.stem,
        )
    except (MeshLoadError, ValueError, RuntimeError) as exc:
        typer.secho(f"Auto-paint failed: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    opt = res.optimization
    face_note = (
        f"faces {bundle.stats.cleaned_faces:,}->{out_bundle.stats.cleaned_faces:,} | "
        if out_bundle.stats.cleaned_faces != bundle.stats.cleaned_faces
        else ""
    )
    obj_name = getattr(res.match_result, "object_name", "")
    obj_label = f" | object={obj_name}" if obj_name else ""
    backend_used = getattr(res.match_result, "backend_used", resolved_mode)
    typer.echo(
        f"Summary: [{resolved_mode}] {face_note}{opt.before_swaps} -> {opt.after_swaps} swaps "
        f"(-{opt.pct_saved:.1f}% purge waste) | "
        f"purge saved {opt.purge_grams_saved:.2f} g | "
        f"merged {opt.merged_island_count} islands | "
        f"{len(res.match_result.active_slots)}/{len(out_rack.slots)} spools active | "
        f"engine={backend_used}{obj_label} | {res.elapsed_s:.2f}s"
    )
    typer.echo(f"Saved 3MF: {out_path}")

    if preview:
        preview_path = out_path.with_name(f"{out_path.stem}_preview.png")
        render_preview_png(
            out_bundle.full_mesh,
            res.optimization.updated_face_slots,
            out_rack,
            preview_path,
        )
        typer.echo(f"Saved Preview: {preview_path}")


@app.command("inspect-3mf")
def inspect_3mf(
    file_3mf: Path = typer.Argument(..., help="Bambu Studio / OrcaSlicer .3mf file to inspect."),
    layer_height: float = typer.Option(
        0.20, "--layer-height", min=0.04, max=1.0, help="Layer height (mm) for swap estimate."
    ),
) -> None:
    """Decode and summarize spools, painted triangle counts, and Z-layer swap estimates."""
    if not file_3mf.exists():
        typer.secho(f"3MF file not found: {file_3mf}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    from amspaint.export.bambu_3mf import read_bambu_3mf
    from amspaint.optimize.swap_planner import SwapPlanner

    try:
        data = read_bambu_3mf(file_3mf, strict=True)
    except Exception as exc:
        typer.secho(f"Failed to read 3MF: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(1)

    total_faces = len(data.faces)
    planner = SwapPlanner(
        vertices=data.vertices,
        faces=data.faces,
        face_slots=data.face_slots,
        layer_height_mm=layer_height,
    )
    stats = planner.analyze()

    typer.echo(
        f"3MF: {file_3mf.name} | Model: {data.model_name} | "
        f"App: {data.application or 'unknown'} | Bambu schema: {data.is_bambu_3mf}"
    )
    typer.echo(
        f"Triangles: {total_faces:,} total | {data.painted_face_count:,} explicitly painted | "
        f"Default extruder: {data.default_extruder}"
    )
    typer.echo(f"Spools ({len(data.rack.slots)}):")
    counts = np.bincount(
        np.clip(data.face_slots, 0, max(len(data.rack.slots) - 1, 0)),
        minlength=len(data.rack.slots),
    )
    for slot in data.rack.slots:
        tri_count = int(counts[slot.slot_index]) if slot.slot_index < len(counts) else 0
        pct = (100.0 * tri_count / total_faces) if total_faces > 0 else 0.0
        typer.echo(
            f"  [{slot.ams_label}] {slot.name:<18} {slot.color_hex}  "
            f"{slot.filament_type:<5}  {tri_count:>8,} tris ({pct:5.1f}%)"
        )
    typer.echo(
        f"Swap Estimate ({layer_height:.2f} mm): {stats.total_swaps} swaps across "
        f"{stats.swap_affected_layers}/{stats.total_layers} layers | "
        f"~{stats.estimated_purge_grams:.2f} g flush"
    )


def main() -> None:
    """Console script entrypoint."""
    app()
