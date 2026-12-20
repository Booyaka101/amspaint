# AMSPaint

Offline Windows 11 + RTX 4090 multi-color 3D mesh auto-painting studio and CLI for Bambu Studio and OrcaSlicer. Converts untextured `.stl`/`.obj`/`.3mf` meshes via Meta's `facebook/sam2.1-hiera-large` + Alibaba's `Qwen/Qwen3-VL-4B-Instruct` Set-of-Mark reasoning (with `google/siglip-base-patch16-384` fallback in GPU AI Clay mode) and quantizes textured `.glb`/`.gltf`, multi-material `.obj`+`.mtl`, and vertex-colored `.ply` meshes directly onto 4-to-16 Bambu Lab AMS spools on CPU (Texture Quantize mode, no PyTorch/CUDA/HF weights required).

## What problem it solves

Multi-color FDM printing on Bambu Lab AMS units (4 to 16 spools) normally forces makers to hand-paint thousands of triangles with a brush inside Bambu Studio or OrcaSlicer. Automated multi-view 3D segmentation tools like `samesh` rely on `pyrender` (which breaks on headless Windows WGL/ctypes and suffers from MSAA face-ID edge bleeding) and output raw 3D region IDs with no filament matching, no Z-layer purge optimization, and no `.3mf` exporter.

AMSPaint fixes the full pipeline end to end:

1. **Windows-safe ModernGL 3.30 FBO rendering**: Renders 16 Fibonacci sphere views in an unantialiased single-sample RGBA8 framebuffer (`NEAREST` filtering, `BLEND` off, `0xFFFFFF` background sentinel) so 24-bit face IDs never bleed across edges.
2. **SAM 2.1 multi-view 3D lifting**: Runs `transformers` native `Sam2Model` (`facebook/sam2.1-hiera-large`) across clay-shaded and view-space normal renders, lifts masks via cross-view mutual best-buddy Leiden clustering (`python-igraph`), fills holes, and snaps boundaries onto geometric creases with vectorized alpha-expansion min-cut. Meshes over 100k triangles are auto-decimated to a 60k-70k proxy and projected back to full resolution via normal-weighted KD-tree lookup.
3. **Holistic Qwen3-VL Set-of-Mark & SigLIP spool matching**: Renders a 2x2 color-coded Set-of-Mark sheet of the segmented 3D parts with `Qwen/Qwen3-VL-4B-Instruct` to identify the object, name each part, enforce bilateral symmetry, and assign filaments holistically (falling back to `google/siglip-base-patch16-384` prompt/reference-image crop scoring when Qwen3-VL is unavailable or disabled). Both VLM and SigLIP support fast re-colorization over cached 3D segmentation.
4. **CPU UV-texture & vertex-color AMS quantization**: Preserves UV textures, PBR `baseColorFactor`, multi-material OBJ/glTF scenes, and PLY vertex colors across mesh cleanup; samples 7 barycentric interior points per triangle in CIE Lab; matches spools by exact CIEDE2000 (or auto-picks 4-to-16 Bambu presets via deterministic area-weighted Lab k-means++); and runs conformal Red-Green (`1-to-4` / `1-to-2` / `1-to-3`) edge subdivision across sharp color transitions (>18 Delta-E) so eyes, stripes, and logos stay crisp and manifold with zero GPU or model downloads.
5. **Z-layer AMS swap optimization**: Bins every triangle across `layer_height_mm` slice layers, computes exact minimum-swap DP counts and purge waste (`0.45 g` default per swap), and deterministically merges noisy or underside micro-islands into dominant neighbors.
6. **Native Bambu Studio and OrcaSlicer `.3mf` export**: Writes production-extension OPC `.3mf` archives (`3D/3dmodel.model` with `BambuStudio-01.10.01.50` metadata, `3D/Objects/object_1.model`, `Metadata/model_settings.config`, `Metadata/project_settings.config`) using uppercase `CONST_FILAMENTS` `paint_color` codes.

## Requirements

- Windows 11 (x64) with Python 3.12+ (or Linux with OpenGL/EGL for CPU/GPU headless runs)
- NVIDIA GPU with `bfloat16` support (tested on NVIDIA GeForce RTX 4090 24 GB)
- Ungated Hugging Face models downloaded automatically on first run (respects `HF_HOME`, defaulting to `D:\hf-cache` if present):
  - `facebook/sam2.1-hiera-large` (~856.3 MB, Apache 2.0)
  - `Qwen/Qwen3-VL-4B-Instruct` (ungated, Apache 2.0; optional when using `--engine siglip` or CPU texture mode)
  - `google/siglip-base-patch16-384` (~779.2 MB, Apache 2.0)

## Installation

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

Observed output on this workstation:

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

## Interactive Web Studio

Launch the FastAPI + Three.js studio on `http://127.0.0.1:8422`:

```powershell
amspaint ui
```

Studio capabilities:
- Curated CC0 1.0 printable models in `examples/` (`3dbenchy.stl`, `spot_cow.stl`, `bob_duck.stl`, `blub_goldfish.stl`, documented in `examples/ATTRIBUTION.md`) with pre-matched AMS racks, plus drag-and-drop `.stl`/`.obj`/`.3mf`/`.ply`/`.glb`/`.gltf` loading
- Neutral dark graphite CAD workspace with a Z-up `256 x 256 mm` Bambu textured PEI build plate, studio softbox IBL, and crease-aware smooth PLA shading
- 4-to-16 AMS spool rack editor with 62 bundled Bambu Lab (PLA Basic, PLA Matte, PLA Silk, PETG HF/Basic) and Generic presets, **Auto-Pick Spools from Texture**, target prompts, per-bay reference image upload (`+Img`), and inline named Rack Presets
- **AI Clay / Texture Quantize** mode pill with **Painter Engine** toggle (`Qwen3-VL` / `SigLIP`), **Symmetry Lock (Auto Mirror)**, optional style prompt, **Re-Colorize** (reuses cached 3D parts), conformal edge-subdivision toggle, real-time SSE progress streaming, and a live Z-layer swap density histogram
- Interactive painting and slicing tools: **Parts & Inspector** list with named regions, hover highlight, and per-part bay dropdowns, **Region Select (`V`)** with 3D highlight and score bars, **Smart Fill (`F`)** by dihedral crease angle, **Sphere Brush (`B`)** with normal-aligned 3D ring cursor, **Height Range (`H`)** with band preview, **Eyedropper (`I`)**, **25-step Undo/Redo (`Ctrl+Z` / `Ctrl+Y`)**, and a vertical Z-layer cross-section clip scrubber
- Three viewport shading modes (`Filaments`, `AI Regions`, `Swap Heat`), live **Purge vs Detail** and **Flush / Swap** sliders, per-bay **Filament Usage** breakdown with 1-click Bay Merge, and direct `.3mf` / `.amspaint` export

## CLI Usage

### 1. Auto-paint a mesh headlessly and export `.3mf`

```powershell
amspaint paint examples\3dbenchy.stl `
  --engine auto `
  --style "classic red tugboat" `
  --symmetry `
  --spools "#C12E1F:lower boat hull, curved ship bow;#FFFFFF:cabin walls, wheelhouse;#1E1E1E:cabin roof, round smokestack chimney;#F4EE2A:small stern crate, hawsehole ring" `
  --out 3dbenchy_painted.3mf `
  --preview
```

Use `--engine qwen_vl` to require Qwen3-VL Set-of-Mark reasoning, `--engine siglip` for the faster SigLIP crop-scoring path, or `--engine auto` (default) to use Qwen3-VL when cached on CUDA and fall back to SigLIP otherwise. Pass `--no-symmetry` to disable bilateral mirror symmetry enforcement.

Observed on `examples\3dbenchy.stl` (44,999 triangles, Z-up): Auto-Paint (`Std 16` views) assigns Bambu Red (`#C12E1F`) to the hull/bow, Matte Charcoal (`#1E1E1E`) to the cabin roof/chimney, Jade White (`#FFFFFF`) to cabin walls, and Yellow (`#F4EE2A`) to the stern deck/crate, reducing swaps from `462` to `233` (`-50%` swaps, `104.8 g` flush at `0.45 g/swap`, saving `2h 25m`).

### 2. Quantize a textured `.glb` / `.obj` / vertex-colored `.ply` on CPU

```powershell
amspaint paint figurine.glb --mode texture --auto-spools 4 --subdivide-edges --out figurine_ams.3mf
```

`--mode auto` (the default) automatically selects CPU Texture Quantize whenever the input mesh carries UV textures, multi-material colors, or vertex/face colors and no `--spools` text prompts force GPU AI Clay mode. Use `--no-subdivide-edges` to keep the original triangulation without conformal boundary refinement.

### 3. Inspect and validate an exported `.3mf`

```powershell
amspaint inspect-3mf 3dbenchy_painted.3mf
```

## Recommended Bambu Lab AMS Workflow (`r/BambuLab`)

1. **Set up your physical AMS slots first**: Match your 4-16 rack slots in AMSPaint to the actual filaments loaded in AMS A1..D4 (colors, PLA/PETG types, and Bambu presets), then enter short anatomical prompts like `scales, body` or `eyes, horns, claws`.
2. **Tune Purge vs Detail before slicing**: Use the island cleanup slider (`--slider` / `--min-island-faces`) to eliminate tiny hidden underside speckles and reduce filament swaps before touching Bambu Studio.
3. **Open `.3mf` in Bambu Studio or OrcaSlicer**: Verify the mapped AMS slots on the plate, enable **Flush into objects' infill** (and optionally a flush object), then slice and check the filament change count in the Preview tab.
4. **Companion tool for spiral-vase prints**: If you want to combine a solid painted or multi-layer base with a seamless spiral-vase upper section in G-code, see [vaseweld](https://github.com/Booyaka101/vaseweld).

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest tests -v
```

Observed on Windows 11 + RTX 4090 (`HF_HOME=D:\hf-cache`): 59 tests passed (including Qwen3-VL Set-of-Mark unit tests, bilateral symmetry and region consolidation tests, CPU UV-texture/OBJ+MTL/PLY quantization, glTF wrap/clamp/alpha-cutout edge cases, conformal manifold edge subdivision, Lab k-means++ `--auto-spools`, ModernGL Z-up FBO exactness, >100k-face decimation + KD-tree projection, 16-slot `.3mf` round-trip, Z-layer swap optimizer, FastAPI `TestClient` suite, PrusaSlicer CLI `--info` check, and end-to-end GPU CLI `amspaint paint` on `3dbenchy.stl`).

## Limitations

- Qwen3-VL and SigLIP inspect clay-rendered views without surface textures, so very small or ambiguous parts can still benefit from a click-to-reassign override in the Studio UI.
- Bambu Studio and OrcaSlicer ignore standard 3MF `<basematerials>` for MMU painting and require `paint_color` attributes plus `Application=BambuStudio-...` metadata; non-Bambu 3MF viewers will display uncolored geometry.
- GPU auto-painting loads `sam2.1-hiera-large` (`bfloat16`) and either `Qwen3-VL-4B-Instruct` or `siglip-base-patch16-384` sequentially so peak VRAM stays low (with automatic `float16` fallback on CUDA GPUs without `bfloat16`).

## License

MIT License. See [LICENSE](LICENSE).
