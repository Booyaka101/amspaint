# AMSPaint

Offline Windows 11 + RTX 4090 multi-color 3D mesh auto-painting studio and CLI for Bambu Studio and OrcaSlicer. Converts single-color `.stl`, `.obj`, `.3mf`, `.ply`, `.off`, and `.glb`/`.gltf` meshes into region-segmented, AMS-swap-optimized multi-color `.3mf` project files using Meta's `facebook/sam2.1-hiera-large`, Google's `google/siglip-base-patch16-384`, and a standalone ModernGL 3.30 offscreen renderer.

## What problem it solves

Multi-color FDM printing on Bambu Lab AMS units (4 to 16 spools) normally forces makers to hand-paint thousands of triangles with a brush inside Bambu Studio or OrcaSlicer. Automated multi-view 3D segmentation tools like `samesh` rely on `pyrender` (which breaks on headless Windows WGL/ctypes and suffers from MSAA face-ID edge bleeding) and output raw 3D region IDs with no filament matching, no Z-layer purge optimization, and no `.3mf` exporter.

AMSPaint fixes the full pipeline end to end:

1. **Windows-safe ModernGL 3.30 FBO rendering**: Renders 16 Fibonacci sphere views in an unantialiased single-sample RGBA8 framebuffer (`NEAREST` filtering, `BLEND` off, `0xFFFFFF` background sentinel) so 24-bit face IDs never bleed across edges.
2. **SAM 2.1 multi-view 3D lifting**: Runs `transformers` native `Sam2Model` (`facebook/sam2.1-hiera-large`) across clay-shaded and view-space normal renders, lifts masks via cross-view mutual best-buddy Leiden clustering (`python-igraph`), fills holes, and snaps boundaries onto geometric creases with vectorized alpha-expansion min-cut. Meshes over 100k triangles are auto-decimated to a 60k-70k proxy and projected back to full resolution via normal-weighted KD-tree lookup.
3. **Zero-shot SigLIP spool matching**: Crops top views of each 3D region, scores them against your AMS spool text prompts or reference images with `google/siglip-base-patch16-384` (`padding="max_length"`, sigmoid logits, per-prompt column calibration), and falls back cleanly to adjacent/dominant regions when prompts leave parts unassigned.
4. **Z-layer AMS swap optimization**: Bins every triangle across `layer_height_mm` slice layers, computes exact minimum-swap DP counts and purge waste (`0.45 g` default per swap), and deterministically merges noisy or underside micro-islands into dominant neighbors.
5. **Native Bambu Studio and OrcaSlicer `.3mf` export**: Writes production-extension OPC `.3mf` archives (`3D/3dmodel.model` with `BambuStudio-01.10.01.50` metadata, `3D/Objects/object_1.model`, `Metadata/model_settings.config`, `Metadata/project_settings.config`) using uppercase `CONST_FILAMENTS` `paint_color` codes.

## Requirements

- Windows 11 (x64) with Python 3.12+ (or Linux with OpenGL/EGL for CPU/GPU headless runs)
- NVIDIA GPU with `bfloat16` support (tested on NVIDIA GeForce RTX 4090 24 GB)
- Ungated Hugging Face models downloaded automatically on first run (respects `HF_HOME`, defaulting to `D:\hf-cache` if present):
  - `facebook/sam2.1-hiera-large` (~856.3 MB, Apache 2.0)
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
AMSPaint: 1.0.0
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
  [found]   PrusaSlicer: D:\tmp\cwdtest\Programs\PrusaSlicer-2.9.9\prusa-slicer-console.exe
  [found]   vaseweld (local script): D:\Repos\ideas\vaseweld\vaseweld.py
```

## Interactive Web Studio

Launch the FastAPI + Three.js studio on `http://127.0.0.1:8422`:

```powershell
amspaint ui
```

Studio capabilities:
- Drag-and-drop `.stl`/`.obj`/`.3mf` upload plus one-click sample models from `examples/` (`dragon_stylized.stl`, `mech_bust.stl`, `cube_sphere.stl`)
- 4-to-16 AMS spool rack editor with 62 bundled Bambu Lab (PLA Basic, PLA Matte, PLA Silk, PETG HF/Basic) and Generic presets, semantic prompts, reference image upload, and saved rack presets
- One-click **Auto-Paint** with real-time SSE progress streaming
- Non-indexed Three.js per-triangle rendering with razor-sharp region borders, click-to-inspect SigLIP scores, manual region override and brush painting, wireframe overlay, and a live **Purge vs Detail** slider
- Direct `.3mf` export and `.amspaint` project save/reload

## CLI Usage

### 1. Auto-paint a mesh headlessly and export `.3mf`

```powershell
amspaint paint examples\dragon_stylized.stl `
  --spools "#C12E1F:scales,body,tail;#F4A925:horns,belly plates,spikes;#1E1E1E:wings,eyes,claws" `
  --out dragon_painted.3mf `
  --preview
```

Observed output on `examples\dragon_stylized.stl` (7,728 raw / 7,360 cleaned triangles):

```text
[mesh_load] Loading dragon_stylized.stl...
[mesh_clean] Cleaning 7,728 triangles...
[mesh_ready] Ready: 7,360 full faces, 7,360 proxy faces.
[render] Rendering 16 Fibonacci sphere views...
[sam] Running SAM 2.1 multi-view segmentation...
[siglip] Matching 3D regions to AMS spools with SigLIP...
[optimize] Optimizing AMS Z-layer swaps...
[optimize] Painted in 16.31s
Summary: 377 -> 377 swaps (-0.0% purge waste) | purge saved 0.00 g | merged 1 islands | 3/3 spools active | 16.31s
Saved 3MF: dragon_painted.3mf
Saved Preview: dragon_painted_preview.png
```

### 2. Inspect and validate an exported `.3mf`

```powershell
amspaint inspect-3mf dragon_painted.3mf
```

Observed output:

```text
3MF: dragon_painted.3mf | Model: dragon_stylized | App: BambuStudio-01.10.01.50 | Bambu schema: True
Triangles: 7,360 total | 3,068 explicitly painted | Default extruder: 3
Spools (3):
  [A1] Red                #C12E1F  PLA       2,360 tris ( 32.1%)
  [A2] Silk Gold          #F4A925  PLA         708 tris (  9.6%)
  [A3] Matte Charcoal     #1E1E1E  PLA       4,292 tris ( 58.3%)
Swap Estimate (0.20 mm): 377 swaps across 228/276 layers | ~169.65 g flush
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

Observed on Windows 11 + RTX 4090 (`HF_HOME=D:\hf-cache`): 29 tests passed in 26.33s (including ModernGL FBO exactness, >100k-face decimation + KD-tree projection, 16-slot `.3mf` round-trip, Z-layer swap optimizer, FastAPI `TestClient` suite, PrusaSlicer CLI `--info` check, and end-to-end GPU CLI `amspaint paint`).

## Limitations

- SigLIP scores clay-rendered crops without surface textures, so very small or visually similar parts (such as symmetrical mechanical fins or recessed eyes) can require a click-to-reassign override in the Studio UI.
- Bambu Studio and OrcaSlicer ignore standard 3MF `<basematerials>` for MMU painting and require `paint_color` attributes plus `Application=BambuStudio-...` metadata; non-Bambu 3MF viewers will display uncolored geometry.
- GPU auto-painting loads `sam2.1-hiera-large` (`bfloat16`) and `siglip-base-patch16-384` (`float16`) sequentially so peak VRAM stays low, taking ~10-20s on an RTX 4090 for 16 views.

## License

MIT License. See [LICENSE](LICENSE).
