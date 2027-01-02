<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/banner-light.svg" />
  <img alt="AMSPaint: offline multi-color 3D mesh auto-painter for Bambu Studio and OrcaSlicer" src=".github/assets/banner-dark.svg" width="100%" />
</picture>

<p align="center">
  <a href="#quick-start"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-1-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-1-light.svg" /><img alt="Quick Start" src=".github/assets/btn-1-dark.svg" height="34" /></picture></a>&nbsp;
  <a href="#studio-ui"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-2-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-2-light.svg" /><img alt="Studio UI" src=".github/assets/btn-2-dark.svg" height="34" /></picture></a>&nbsp;
  <a href="https://github.com/Booyaka101/amspaint/releases/tag/v1.6.0"><picture><source media="(prefers-color-scheme: dark)" srcset=".github/assets/btn-3-dark.svg" /><source media="(prefers-color-scheme: light)" srcset=".github/assets/btn-3-light.svg" /><img alt="Release v1.6.0" src=".github/assets/btn-3-dark.svg" height="34" /></picture></a>
</p>

<p align="center">
  <a href="https://github.com/Booyaka101/amspaint/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/Booyaka101/amspaint?style=flat-square&label=release&labelColor=181816&color=c24d2c" /></a>
  <a href="https://github.com/Booyaka101/amspaint/actions/workflows/ci.yml"><img alt="CI status" src="https://img.shields.io/github/actions/workflow/status/Booyaka101/amspaint/ci.yml?branch=main&style=flat-square&label=ci&labelColor=181816&color=1f6f4a" /></a>
  <a href="https://pypi.org/project/amspaint/"><img alt="PyPI version" src="https://img.shields.io/pypi/v/amspaint?style=flat-square&label=pypi&labelColor=181816&color=5c5a54" /></a>
  <img alt="Python 3.12+" src="https://img.shields.io/badge/python-3.12%2B-5c5a54?style=flat-square&labelColor=181816" />
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-5c5a54?style=flat-square&labelColor=181816" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a>&nbsp;&middot;&nbsp;
  <a href="#pipeline">Pipeline</a>&nbsp;&middot;&nbsp;
  <a href="#studio-ui">Studio UI</a>&nbsp;&middot;&nbsp;
  <a href="#telemetry">Telemetry</a>&nbsp;&middot;&nbsp;
  <a href="#reference">Reference</a>
</p>

Offline Windows 11 + RTX 4090 multi-color 3D mesh auto-painting studio and CLI for Bambu Studio and OrcaSlicer. Converts untextured `.stl`/`.obj`/`.3mf` meshes via Meta's `facebook/sam2.1-hiera-large` + Alibaba's `Qwen/Qwen3-VL-4B-Instruct` Set-of-Mark reasoning (with `google/siglip-base-patch16-384` fallback in GPU AI Clay mode) and quantizes textured `.glb`/`.gltf`, multi-material `.obj`+`.mtl`, and vertex-colored `.ply` meshes directly onto 4-to-16 Bambu Lab AMS spools on CPU (Texture Quantize mode, no PyTorch/CUDA/HF weights required).

Multi-color FDM printing on Bambu Lab AMS units normally forces makers to hand-paint thousands of triangles with a brush inside Bambu Studio or OrcaSlicer. Automated tools like `samesh` rely on `pyrender` (which breaks on headless Windows WGL/ctypes and suffers from MSAA face-ID edge bleeding) and emit raw region IDs with no filament matching, no Z-layer purge optimization, and no `.3mf` exporter. AMSPaint runs the full path from raw mesh to validated Bambu/Orca `.3mf`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/demo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/demo-light.svg" />
  <img alt="AMSPaint CLI terminal replay" src=".github/assets/demo-dark.svg" width="100%" />
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-dark.svg" width="100%" />
</picture>

## Quick Start

On Windows, install `torch==2.6.0` and `torchvision==0.21.0` from the PyTorch CUDA 12.6 index before installing AMSPaint:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install .
```

Verify your GPU, OpenGL context, Hugging Face cache, and detected slicers:

```powershell
amspaint doctor
```

Auto-paint an untextured mesh headlessly and export a native `.3mf`, or quantize a textured `.glb`/`.obj`/`.ply` on CPU:

```powershell
# GPU AI Clay mode (SAM 2.1 + Qwen3-VL Set-of-Mark, SigLIP fallback)
amspaint paint examples\3dbenchy.stl `
  --engine auto `
  --style "classic red tugboat" `
  --symmetry `
  --spools "#C12E1F:lower boat hull, curved ship bow;#FFFFFF:cabin walls, wheelhouse;#1E1E1E:cabin roof, round smokestack chimney;#F4EE2A:small stern crate, hawsehole ring" `
  --out 3dbenchy_painted.3mf `
  --preview

# CPU Texture Quantize mode (no PyTorch/CUDA/HF weights required)
amspaint paint figurine.glb --mode texture --auto-spools 4 --subdivide-edges --out figurine_ams.3mf

# Optimize an already-painted Bambu Studio / OrcaSlicer .3mf and tune flush volumes
amspaint optimize-3mf painted_benchy.3mf --slider 0.25 --flush-multiplier 0.70 --out benchy_opt.3mf

# Inspect and validate an exported .3mf (prints embedded flush matrix and Held-Karp purge)
amspaint inspect-3mf 3dbenchy_painted.3mf
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-dark.svg" width="100%" />
</picture>

## Pipeline

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pipeline-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/pipeline-light.svg" />
  <img alt="AMSPaint 5-stage pipeline" src=".github/assets/pipeline-dark.svg" width="100%" />
</picture>

1. **Windows-safe ModernGL 3.30 FBO rendering**: Renders 16 Fibonacci sphere views in an unantialiased single-sample RGBA8 framebuffer (`NEAREST` filtering, `BLEND` off, `0xFFFFFF` background sentinel) so 24-bit face IDs never bleed across edges.
2. **SAM 2.1 multi-view 3D lifting & native 3D lifters**: Runs `transformers` native `Sam2Model` (`facebook/sam2.1-hiera-large`) across clay-shaded and view-space normal renders, lifts masks via cross-view mutual best-buddy Leiden clustering (`python-igraph`), fills holes, and snaps boundaries onto geometric creases with vectorized alpha-expansion min-cut. Pluggable `PartField` and `P3-SAM` lifters share the same post-processing contract and fall back to SAM 2.1 when optional packages or weights are absent. Meshes over 100k triangles are auto-decimated to a 60k-70k proxy and projected back via normal-weighted KD-tree lookup.
3. **Holistic Qwen3-VL Set-of-Mark & SigLIP spool matching**: Renders a 2x2 color-coded Set-of-Mark sheet of the segmented 3D parts with `Qwen/Qwen3-VL-4B-Instruct` to identify the object, name each part, enforce bilateral symmetry, and assign filaments holistically (falling back to `google/siglip-base-patch16-384` prompt/reference-image crop scoring when Qwen3-VL is unavailable or disabled). Both engines support fast re-colorization over cached 3D segmentation.
4. **CPU UV-texture & vertex-color AMS quantization**: Preserves UV textures, PBR `baseColorFactor`, multi-material OBJ/glTF scenes, and PLY vertex colors across mesh cleanup; samples 7 barycentric interior points per triangle in CIE Lab; matches spools by exact CIEDE2000 (or auto-picks 4-to-16 Bambu presets via deterministic area-weighted Lab k-means++); and runs conformal Red-Green (`1-to-4` / `1-to-2` / `1-to-3`) edge subdivision across sharp color transitions (`>18 Delta-E`) so eyes, stripes, and logos stay crisp and manifold with zero GPU or model downloads.
5. **Asymmetric CIELAB flush matrix & Z-layer swap optimization**: Computes directional purge volumes (`mm^3`) from CIEDE2000/CIE76 distance, lightness polarity (dark-to-light vs light-to-dark), chroma carryover, and cross-polymer transitions. Solves exact per-layer swap ordering via vectorized Held-Karp TSP DP (`<= 16` AMS slots), bins triangles across `layer_height_mm` slice layers, computes purge waste (`0.45 g` default per swap), and deterministically merges noisy or underside micro-islands into dominant neighbors.
6. **Native Bambu Studio and OrcaSlicer `.3mf` export**: Writes production-extension OPC `.3mf` archives (`3D/3dmodel.model` with `BambuStudio-01.10.01.50` metadata, `3D/Objects/object_1.model`, `Metadata/model_settings.config`, and `Metadata/project_settings.config` including `flush_volumes_matrix` and `flush_volumes_vector`) using uppercase `CONST_FILAMENTS` `paint_color` codes.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-dark.svg" width="100%" />
</picture>

## Studio UI

Launch the FastAPI + Three.js studio on `http://127.0.0.1:8422`:

```powershell
amspaint ui
```

- Curated CC0 1.0 printable models in `examples/` (`3dbenchy.stl`, `spot_cow.stl`, `bob_duck.stl`, `blub_goldfish.stl`, documented in [examples/ATTRIBUTION.md](examples/ATTRIBUTION.md); shipped as binary STLs) with pre-matched AMS racks, plus drag-and-drop `.stl`/`.obj`/`.3mf`/`.ply`/`.glb`/`.gltf`/`.amspaint` loading
- Neutral dark graphite CAD workspace with a Z-up `256 x 256 mm` Bambu textured PEI build plate, studio softbox IBL, and crease-aware smooth PLA shading
- 4-to-16 AMS spool rack editor with 62 bundled Bambu Lab (PLA Basic, PLA Matte, PLA Silk, PETG HF/Basic) and Generic presets, **Auto-Pick Spools from Texture**, target prompts, per-bay reference image upload (`+Img`), and inline named Rack Presets
- **AI Clay / Texture Quantize** mode pill with **Painter Engine** toggle (`Qwen3-VL` / `SigLIP`), **3D Lifter** selector (`Auto`, `SAM 2.1`, `PartField`, `P3-SAM` with fallback status), **Symmetry Lock (Auto Mirror)**, optional style prompt, **Re-Colorize** (reuses cached 3D parts), conformal edge-subdivision toggle, real-time SSE progress streaming, and a live Z-layer swap density histogram
- Painted Bambu/Orca `.3mf` drag-and-drop import preserving `paint_color` face slots, imported filament colors, and embedded `flush_volumes_matrix` overrides
- Three viewport shading modes (`Filaments`, `AI Regions`, `Swap Heat`), live **Purge vs Detail** and **Flush / Swap** sliders, a collapsible **Flush Matrix** panel (multiplier slider, `CIEDE2000` / `CIE76` metric toggle, color-coded `N x N` grid, and Held-Karp purge readout), per-bay **Filament Usage** breakdown with 1-click Bay Merge, and direct `.3mf` / `.amspaint` export

### Keyboard Shortcuts

| Key | Action | Key | Action |
| :--- | :--- | :--- | :--- |
| <kbd>V</kbd> | Region Select | <kbd>Ctrl+Z</kbd> | Undo Paint (25 steps) |
| <kbd>F</kbd> | Smart Fill (dihedral crease) | <kbd>Ctrl+Y</kbd> | Redo Paint (25 steps) |
| <kbd>B</kbd> | Sphere Brush | <kbd>W</kbd> | Wireframe Overlay |
| <kbd>H</kbd> | Height Range | <kbd>T</kbd> | Turntable Spin |
| <kbd>I</kbd> | Eyedropper Bay | <kbd>G</kbd> | Build Plate |
| <kbd>1</kbd> - <kbd>9</kbd> | Active Filament Bay | <kbd>R</kbd> | Reset Camera |
| <kbd>[</kbd> / <kbd>]</kbd> | Brush Radius -/+ | | |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-dark.svg" width="100%" />
</picture>

## Telemetry

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/metrics-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/metrics-light.svg" />
  <img alt="AMSPaint measured telemetry" src=".github/assets/metrics-dark.svg" width="100%" />
</picture>

Observed on `examples\3dbenchy.stl` (44,999 triangles, Z-up): Auto-Paint (`Std 16` views) assigns Bambu Red (`#C12E1F`) to the hull/bow, Matte Charcoal (`#1E1E1E`) to the cabin roof/chimney, Jade White (`#FFFFFF`) to cabin walls, and Yellow (`#F4EE2A`) to the stern deck/crate, reducing swaps from `462` to `233` (`-50%` swaps, `104.8 g` flush at `0.45 g/swap`, saving `2h 25m`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/divider-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset=".github/assets/divider-light.svg" />
  <img alt="" src=".github/assets/divider-dark.svg" width="100%" />
</picture>

## Reference

<details>
<summary><strong>Requirements & Model Weights</strong></summary>

- Windows 11 (x64) with Python 3.12+ (or Linux with OpenGL/EGL for CPU/GPU headless runs)
- NVIDIA GPU with `bfloat16` support (tested on NVIDIA GeForce RTX 4090 24 GB)
- Ungated Hugging Face models downloaded automatically on first run (respects `HF_HOME`, defaulting to `D:\hf-cache` if present):
  - `facebook/sam2.1-hiera-large` (~856.3 MB, Apache 2.0)
  - `Qwen/Qwen3-VL-4B-Instruct` (ungated, Apache 2.0; optional when using `--engine siglip` or CPU texture mode)
  - `google/siglip-base-patch16-384` (~779.2 MB, Apache 2.0)

Observed `amspaint doctor` output on workstation (v1.1.0 baseline):

```text
AMSPaint: 1.1.0
Python:   3.12.10 (D:\Repos\ideas\amspaint\.venv\Scripts\python.exe)
PyTorch:  2.6.0+cu126 | CUDA: True | GPU: NVIDIA GeForce RTX 4090 | VRAM: 22.5/23.99 GB | bf16: True
ModernGL: 5.13.0 | Standalone Context: OK (NVIDIA GeForce RTX 4090/PCIe/SSE2)
HF_HOME:  D:\hf-cache
  [cached]  facebook/sam2.1-hiera-large (856.3 MB, ungated)
  [cached]  google/siglip-base-patch16-384 (779.2 MB, ungated)
Slicers & Companion Tools:
  [found]   Bambu Studio: D:\tmp\slicers\bambu\bambu-studio.exe
  [found]   OrcaSlicer: D:\tmp\slicers\orca\orca-slicer.exe
  [found]   PrusaSlicer: D:\tmp\slicers\PrusaSlicer-2.9.6\prusa-slicer-console.exe
  [found]   vaseweld (local script): D:\Repos\ideas\vaseweld\vaseweld.py
```

</details>

<details>
<summary><strong>CLI Commands & Flags</strong></summary>

| Command | Flag | Default | Description |
| :--- | :--- | :--- | :--- |
| `amspaint` | `--version`, `-V` | `False` | Show AMSPaint version and exit. |
| `doctor` | `--download` | `False` | Download any missing ungated Hugging Face models without prompting. |
| `ui` | `--host` | `127.0.0.1` | Host interface to bind. |
| `ui` | `--port` | `8422` | TCP port for the FastAPI studio. |
| `ui` | `--no-browser` | `False` | Do not open a browser tab automatically. |
| `paint` | `--spools`, `-s` | `None` | Semicolon-separated specs, e.g. `#1A1A1A:eyes,belt;#C12E1F:scales`. |
| `paint` | `--out`, `-o` | `<stem>_painted.3mf` | Output Bambu/Orca `.3mf` path. |
| `paint` | `--mode` | `auto` | Painting mode: `auto` (texture when mesh has colors and no prompts), `ai`, or `texture`. |
| `paint` | `--auto-spools` | `None` | Auto-pick N (`4..16`) Bambu presets from surface colors in texture mode. |
| `paint` | `--subdivide-edges` / `--no-subdivide-edges` | `True` | Adaptively subdivide triangles across high-contrast texture edges (manifold). |
| `paint` | `--layer-height` | `0.20` | Slice layer height in mm (`0.04..1.0`). |
| `paint` | `--min-island-faces` | `12` | Minimum triangle count per color island. |
| `paint` | `--min-island-area` | `4.0` | Minimum surface area (mm^2) per color island. |
| `paint` | `--slider` | `0.15` | Purge vs detail cleanup aggressiveness (`0..1`). |
| `paint` | `--views` | `16` | Fibonacci sphere viewpoints (`4..32`, AI mode). |
| `paint` | `--engine` | `auto` | Semantic painter engine: `auto`, `qwen_vl`, or `siglip`. |
| `paint` | `--lifter` | `auto` | 3D segmentation lifter backend: `auto`, `sam2`, `partfield`, or `p3sam`. |
| `paint` | `--flush-multiplier` | `1.0` | Global asymmetric flush matrix multiplier. |
| `paint` | `--flush-metric` | `ciede2000` | Flush matrix color distance metric: `ciede2000` or `cie76`. |
| `paint` | `--style` | `""` | Optional overall painting style hint for Qwen3-VL. |
| `paint` | `--symmetry` / `--no-symmetry` | `True` | Enforce bilateral mirror symmetry on segmented parts. |
| `paint` | `--preview` | `False` | Save a shaded PNG preview next to the output `.3mf`. |
| `optimize-3mf` | `--out`, `-o` | `<stem>_optimized.3mf` | Import a painted `.3mf`, merge islands, tune flush matrix, and write an optimized `.3mf`. |
| `optimize-3mf` | `--slider` | `0.15` | Purge vs detail cleanup aggressiveness (`0..1`). |
| `optimize-3mf` | `--min-island-faces` | `12` | Minimum triangle count per color island. |
| `optimize-3mf` | `--min-island-area` | `4.0` | Minimum surface area (mm^2) per color island. |
| `optimize-3mf` | `--layer-height` | `0.20` | Slice layer height in mm (`0.04..1.0`). |
| `optimize-3mf` | `--flush-multiplier` | `1.0` | Global asymmetric flush matrix multiplier. |
| `optimize-3mf` | `--flush-metric` | `ciede2000` | Flush matrix color distance metric: `ciede2000` or `cie76`. |
| `inspect-3mf` | `--layer-height` | `0.20` | Layer height (mm) for swap estimate. |
| `inspect-3mf` | `--flush-multiplier` | `None` | Override global flush matrix multiplier instead of embedded matrix. |
| `inspect-3mf` | `--flush-metric` | `None` | Override flush matrix metric (`ciede2000` or `cie76`). |

Use `--engine qwen_vl` to require Qwen3-VL Set-of-Mark reasoning, `--engine siglip` for the faster SigLIP crop-scoring path, or `--engine auto` to use Qwen3-VL when cached on CUDA and fall back to SigLIP otherwise. `--mode auto` automatically selects CPU Texture Quantize whenever the input mesh carries UV textures, multi-material colors, or vertex/face colors and no `--spools` text prompts force GPU AI Clay mode.

</details>

<details>
<summary><strong>Recommended Bambu Lab AMS Workflow & Sample Attribution</strong></summary>

1. **Set up your physical AMS slots first**: Match your 4-16 rack slots in AMSPaint to the actual filaments loaded in AMS A1..D4 (colors, PLA/PETG types, and Bambu presets), then enter short anatomical prompts like `scales, body` or `eyes, horns, claws`.
2. **Tune Purge vs Detail before slicing**: Use the island cleanup slider (`--slider` / `--min-island-faces`) to eliminate tiny hidden underside speckles and reduce filament swaps before touching Bambu Studio.
3. **Open `.3mf` in Bambu Studio or OrcaSlicer**: Verify the mapped AMS slots on the plate, enable **Flush into objects' infill** (and optionally a flush object), then slice and check the filament change count in the Preview tab.
4. **Companion tool for spiral-vase prints**: If you want to combine a solid painted or multi-layer base with a seamless spiral-vase upper section in G-code, see [vaseweld](https://github.com/Booyaka101/vaseweld).

All built-in sample meshes in `examples/` (`3dbenchy.stl`, `spot_cow.stl`, `bob_duck.stl`, `blub_goldfish.stl`) are CC0 1.0 Public Domain. See [examples/ATTRIBUTION.md](examples/ATTRIBUTION.md) for creators and upstream URLs.

</details>

<details>
<summary><strong>Running Tests & Limitations</strong></summary>

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

Previously observed on Windows 11 + RTX 4090 (`HF_HOME=D:\hf-cache`): 72/72 tests passed (v1.5.0, including deterministic CPU coverage for painted `.3mf` upload/override/export round-trip, `optimize-3mf`, `inspect-3mf` flush matrix output, HTTP 400 matrix validation, OrcaSlicer headers, and `lifter_backend` forwarding).

Limitations:

- Qwen3-VL and SigLIP inspect clay-rendered views without surface textures, so very small or ambiguous parts can still benefit from a click-to-reassign override in the Studio UI.
- Bambu Studio and OrcaSlicer ignore standard 3MF `<basematerials>` for MMU painting and require `paint_color` attributes plus `Application=BambuStudio-...` metadata; non-Bambu 3MF viewers will display uncolored geometry.
- GPU auto-painting loads `sam2.1-hiera-large` (`bfloat16`) and either `Qwen3-VL-4B-Instruct` or `siglip-base-patch16-384` sequentially so peak VRAM stays low (with automatic `float16` fallback on CUDA GPUs without `bfloat16`).

</details>

## Support

If amspaint saves you time, you can support ongoing maintenance on [GitHub Sponsors](https://github.com/sponsors/Booyaka101).

## License

MIT License. See [LICENSE](LICENSE).
