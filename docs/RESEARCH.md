# AMSPaint Technical Research & Engineering Specification

This document records verified upstream implementation details, schemas, APIs, and local environment checks for **AMSPaint** (`D:\Repos\ideas\amspaint`). Every claim below was verified directly against upstream source files, Hugging Face model metadata, local PyPI/Python inspections, and local filesystem checks.

---

## 1. Upstream Reference: `gtangg12/samesh`

Repository inspected: `https://github.com/gtangg12/samesh` (`main` branch).

### 1.1 Multi-View Camera Setup & Shading Modalities

Verified in:
- `src/samesh/renderer/renderer.py`
- `src/samesh/utils/cameras.py`
- `src/samesh/utils/polyhedra.py`
- `src/samesh/renderer/shaders/normal.vert`, `normal.frag`
- `src/samesh/models/shape_diameter_function.py`
- `configs/mesh_segmentation.yaml`

Key details:
- **Camera projection & defaults**: `DEFAULT_CAMERA_PARAMS = {'fov': 60, 'znear': 0.01, 'zfar': 16}` using `pyrender.PerspectiveCamera` (`renderer.py:60,112`). `target_dim` is `[1024, 1024]` (`configs/mesh_segmentation.yaml:33`).
- **Viewpoint sampling**:
  - `configs/mesh_segmentation.yaml:34,37` uses `camera_generation_method: icosahedron` (`polyhedra.py:42-57`, 12 normalized vertices) at `radius: 2`.
  - `cameras.py:50-65` provides random spherical sampling `sample_view_matrices(n, radius)`, and `polyhedra.py:72-103` provides `standard(n=8, elevation=15)` and `swirl(n=120)`.
  - `cameras.py:21-47` builds OpenGL cam2world `[right, up, -lookat, eye]` with `up = [0, 1, 0]` and a degeneracy guard `camera_position[crossp < 1e-6] += 1e-6`.
  - **AMSPaint improvement**: Fibonacci sphere midpoint sampling (`y = 1 - 2*(i + 0.5)/N`, golden angle `pi*(3 - sqrt(5))`) avoids exact pole degeneracies and scales smoothly to `12-16` views with either perspective (`fov=42 deg`, `camera_distance=3.1`) or orthographic (`ortho_half_extent=1.25`) projection (`src/amspaint/render/moderngl_views.py`).
- **Mesh normalization**: `samesh/utils/mesh.py:78-88` centers the bounding-box midpoint at the origin and scales by `max(|v|) * (1 - 1e-3)` so the mesh fits strictly inside `[-1, 1]^3`.
- **Rendering modalities (`use_modes`)**:
  - `norms`: World-space (or view-space) surface normals mapped `n * 0.5 + 0.5` into `[0, 255]` (`normal.frag:10-12`, `renderer.py:139-142`).
  - `sdf`: Per-face Shape Diameter Function via `pymeshlab.MeshSet.compute_scalar_by_shape_diameter_function_per_vertex(rays=64, cone_amplitude=120)`, reading `face_scalar_array()`, replacing `NaN` with `0`, min-max normalizing, log-compressing `log(s * 4 + 1) / log(5)`, and color-mapping with `jet` (`shape_diameter_function.py:181-197, 162-168`).
  - `matte`: Diffuse Lambertian clay shading (`diffuse = clip(dot(norms, lightdir), -1, 1)`, `255 * (diffuse * 0.5 + 0.25)`, white background where `depth == 0`) with optional barycentric normal interpolation (`renderer.py:163-188`).
  - `configs/mesh_segmentation.yaml:21` defaults to `use_modes: ['sdf', 'norms']`, while `README.md:37` notes low-poly meshes (PartNet) perform better with `matte`.

### 1.2 Face-ID RGB Encoding, `pyrender` Pitfalls, and `moderngl` Invariants

Verified in:
- `src/samesh/renderer/shaders/faceid.vert`, `faceid.frag`
- `src/samesh/renderer/renderer.py:7-19, 100-104, 149-156`
- `src/samesh/utils/mesh.py:8-26`

How `samesh` renders face IDs and why `pyrender` breaks:
1. **Vertex duplication is mandatory**: OpenGL interpolates vertex attributes across triangles. `samesh` calls `duplicate_verts(mesh)` (`mesh.py:19-26`) to create `3 * F` unshared vertices (`faces = arange(3 * F).reshape(-1, 3)`), and `faceid.vert:13,20` emits `flat out int faceid; faceid = int(gl_VertexID / 3);`.
2. **Face-ID RGB encoding endianness (IMPORTANT)**:
   - `samesh` (`faceid.frag:9-15`, `renderer.py:153`) uses **big-endian** channel packing:
     `R = faceid / 65536`, `G = (faceid % 65536) / 256`, `B = faceid % 256`, decoded as `R * 65536 + G * 256 + B`.
   - `AMSPaint` (`src/amspaint/render/moderngl_views.py:79-83`) uses **little-endian** channel packing (`R = fid & 0xFF`, `G = (fid >> 8) & 0xFF`, `B = (fid >> 16) & 0xFF`) and clears the FBO to `(1.0, 1.0, 1.0, 1.0)` = `0xFFFFFF` sentinel (`MAX_ENCODABLE_FACES = 0xFFFFFE = 16,777,214`). Both are lossless 24-bit encodings, but encoder and decoder MUST match endianness.
3. **Why `pyrender` fails on Windows and anti-aliased edges**:
   - **Windows `ctypes` / OpenGL failures**: `samesh/README.md:23` and `renderer.py:241-243` explicitly warn about `ctypes.ArgumentError` (`mmatl/pyrender#284`, requiring `PyOpenGL==3.1.7`), and `pyrender` defaults to EGL on Linux (`PYOPENGL_PLATFORM=egl`) while struggling with headless WGL/context creation on Windows.
   - **Anti-aliasing / MSAA face-ID corruption**: `renderer.py:8-18` resorts to monkey-patching `OpenGL.GL.glEnable` to intercept `GL_MULTISAMPLE` ("VOODOO"). When MSAA or linear filtering is active, silhouette edges blend with the `(255, 255, 255)` (`0xFFFFFF`) clear color and interior edges blend adjacent face IDs `A` and `B` into a false intermediate face ID `C`. `samesh` clamps `faces[faces >= num_faces] = -1` (`renderer.py:155`), which catches out-of-range background blends but CANNOT catch interior edge blends where `(A+B)/2 < num_faces`!
   - **Required `moderngl` invariants**:
     - `moderngl.create_standalone_context(require=330)` (verified working on Windows 11 + RTX 4090).
     - Single-sample RGBA8 FBO (`samples=0`, `dtype="f1"`), `filter = (moderngl.NEAREST, moderngl.NEAREST)`, `ctx.disable(moderngl.BLEND)`, `ctx.enable(moderngl.DEPTH_TEST)`.
     - Clear color `(1.0, 1.0, 1.0, 1.0)` (`0xFFFFFF` sentinel), and decode `fid = R + (G << 8) + (B << 16)` with `face_id = np.where((fid == 0xFFFFFF) | (fid >= num_faces), -1, fid)`.
     - Disable backface culling (`double_sided=True`, `ctx.disable(moderngl.CULL_FACE)`) and flip view-space normals via `if (!gl_FrontFacing) n = -n;` so open/non-manifold user STLs still render clean front and back faces.

### 1.3 2D-to-3D Label Lifting, Match-Score Graph, and Graph-Cut Math

Verified in:
- `src/samesh/models/sam.py:24-64, 99-115`
- `src/samesh/models/sam_mesh.py:50-56, 129-173, 235-608`
- `src/samesh/models/shape_diameter_function.py:28-151`
- `configs/mesh_segmentation.yaml:20-31`

Exact pipeline math:
1. **Valid-region SAM prompting & 2D mask cleanup**:
   - `point_grid_from_mask(faces != -1, n)` (`sam.py:99-115`) samples `n = points_per_side^2` (default `32^2 = 1024`) points strictly inside the rendered mesh foreground rather than across empty background.
   - All binary masks across modalities (`norms`, `sdf`, `matte`) for view `i` are concatenated and flattened into a single integer 2D label map via `combine_bmasks(masks, sort=True)` (`sam.py:24-32`), which sorts masks by **descending pixel area** and overwrites smaller masks on top of larger ones (`1..M`), then shifts `+1` and forces `cmask[faces == -1] = 0`.
   - `remove_artifacts(mask, mode='islands'|'holes', min_area=1024)` (`sam.py:43-63`) cleans 8-connected components `< min_area` pixels.
2. **Per-view 2D-to-3D face voting (`compute_face2label`, `sam_mesh.py:129-152`)**:
   - Global sequential label IDs are assigned across all views (`1` upward; `0` reserved for background).
   - `norms_mask(norms, pose, threshold=0.0)` filters pixels facing the camera (`|dot(n, lookat)| > threshold`; in AMSPaint, a small grazing threshold such as `0.15` avoids edge-grazing triangle bleed).
   - For each 2D region label `l`, find unique `faceid` values within `(cmask == l) & normal_mask` where pixel count `> threshold_counts` (default `16`) and `faceid != -1`. Increment `face2label[face][global_label] += matching_pixel_count`.
3. **Cross-view match-score graph & Leiden clustering (`lift`, `sam_mesh.py:155-172, 324-428`)**:
   - Reduce each view's `face2label` to each face's argmax label (`counter.most_common(1)[0][0]`).
   - For every pair of views `(i, j)` with `i < j`, count shared faces between `(label1, label2)` (`connections[l1][l2] += 1`). Keep pairs with overlap count `> counter_threshold` (default `32`; note `README.md:37` sets `0` for coarse/large-face meshes!).
   - Normalize outgoing overlap ratios per label: `ratio[l1][l2] = overlap(l1, l2) / sum_k overlap(l1, lk)`.
   - Remove outlier hub labels whose neighbor degree exceeds `max(percentile(degrees, 95), 16)`.
   - Build a `100`-bin histogram of all remaining `ratio` values, find the bin `accum_bin` reaching `12.5%` cumulative count (`connections_bin_threshold_percentage = 0.125`), and set `connections_ratio_threshold = max(accum_bin / 100, 0.075)`.
   - **Best-buddy (mutual) match criterion**: add undirected edge `(l1, l2)` iff **both** `ratio[l1][l2] > threshold` AND `ratio[l2][l1] > threshold`.
   - Run `igraph.Graph.community_leiden(resolution_parameter=0)` (`sam_mesh.py:403-415`) to collapse each community `comm` (`len(comm) > 1`) onto canonical label `comm[0]`.
   - Merge all views' `face2label` counters and take each face's most common canonical label.
4. **Island removal, hole filling, splitting, and alpha-expansion graph cut (`smooth`, `split`, `smooth_repartition_faces`)**:
   - `smooth` (`sam_mesh.py:430-480`): compute connected components on `trimesh.graph.face_adjacency`. Drop components that are BOTH `< 0.025 * max_component_faces` AND `< 0.025 * max_component_area`. Then run `64` iterations of unweighted neighbor majority-vote (`labels_adj.most_common(1)`) to fill unlabeled holes. Any still-unlabeled faces become `0`.
   - `split` (`sam_mesh.py:482-501`): separate disconnected components sharing the same label ID (including `0`) into distinct IDs.
   - `smooth_repartition_faces` (`sam_mesh.py:503-566`, `shape_diameter_function.py:28-151`): Boykov-Kolmogorov alpha-expansion min-cut over `face_adjacency`:
     - Data cost: `cost_data[f, l] = 0` if `partition[f] == l` else `1`.
     - Smoothness cost per adjacent edge `(f1, f2)`: `cost_smoothness[e] = -lambda * log(face_adjacency_angles[e] / pi + 1e-20)` with `lambda = 6` (`configs/mesh_segmentation.yaml:29`). Sharp concave/convex creases (`angle -> pi`) have near-zero cut penalty (`log(1) = 0`), while flat coplanar seams (`angle -> 0`) incur high penalty, snapping segment boundaries cleanly onto geometric creases!
     - **Performance warning for AMSPaint**: `samesh` rebuilds a `networkx.Graph` per label per iteration and converts it via `igraph.Graph.from_networkx(G)`. On 60k-80k face meshes with 30+ regions, building `nx.Graph` in Python loops is slow. Construct `igraph.Graph` directly from NumPy edge arrays `(sources, targets, capacities)` (or skip/cap `repartition` to top regions or boundary-band faces) to keep CPU graph-cut well under ~1s.

### 1.4 High-Poly Decimation & Full-Resolution Label Projection

- `samesh` has **no** built-in runtime decimation/projection; its benchmarks were pre-remeshed offline (`sam_mesh.py:649`: `backflip-benchmark-remeshed-processed`).
- **AMSPaint implementation** (`src/amspaint/mesh/loader.py`):
  - Meshes above `100,000` triangles are decimated to a `60k-80k` triangle normalized proxy (`proxy_mesh`).
  - Rendering + SAM 2.1 + 3D lifting run on `proxy_mesh`.
  - Labels project back to `full_mesh` via `scipy.spatial.cKDTree` over 6D feature vectors `[centroid_norm_x, centroid_norm_y, centroid_norm_z, w * nx, w * ny, w * nz]` (`normal_weight = 0.25`) so thin walls and sharp edges map onto the same-facing full-res side rather than bleeding through opposite wall faces.

---

## 2. Models & Windows Python 3.12 + RTX 4090 API

### 2.1 Local Cache & Hugging Face Status (`HF_HOME=D:\hf-cache`)

Verified on local filesystem and via `https://huggingface.co/api/models/...`:
- **`HF_HOME`**: `D:\hf-cache` (verified set in both current process and User environment).
- **`facebook/sam2.1-hiera-large`**:
  - Status: **Already cached locally** at `D:\hf-cache\hub\models--facebook--sam2.1-hiera-large\snapshots\665f8e2ad61cf5f53d65644ff27c8ee525124610\` (`config.json`, `model.safetensors`, `preprocessor_config.json`, `processor_config.json`).
  - Hugging Face metadata: `gated=False`, `license:apache-2.0`, `library=transformers`.
- **`google/siglip-base-patch16-384`**:
  - Status: **Not yet cached** in `D:\hf-cache\hub` (will download on first run to `D:\hf-cache\hub\models--google--siglip-base-patch16-384`).
  - Hugging Face metadata: `gated=False`, `license:apache-2.0`, `library=transformers`.

### 2.2 `facebook/sam2.1-hiera-large` Python 3.12 Windows API

Verified on PyPI and tested live against RTX 4090 (`torch==2.6.0`, `transformers==5.12.0` / PyPI `5.27.1`):
- **Do NOT depend on the `sam2` PyPI package on Windows**: `sam2==1.1.0` on PyPI publishes source tarball only (no `win_amd64` wheel) and attempts to compile C++/CUDA extensions during install.
- **Use `transformers` native `Sam2Model` + `Sam2Processor` (`transformers >= 4.56.0`)**: Pure PyTorch, zero C++/CUDA build required, loads all 741/741 tensors from `D:\hf-cache` in `<1s`.
- **CRITICAL TRAP (`AutoModel` vs `Sam2Model`)**:
  The cached `config.json` specifies `"architectures": ["Sam2VideoModel"]` and `"model_type": "sam2_video"`, and `processor_config.json` specifies `"processor_class": "Sam2VideoProcessor"`. Calling `AutoModel.from_pretrained("facebook/sam2.1-hiera-large")` instantiates `Sam2VideoModel` instead of the image segmentation model!
  **Always import and load explicitly**:
  ```python
  from transformers import Sam2Model, Sam2Processor

  processor = Sam2Processor.from_pretrained("facebook/sam2.1-hiera-large")
  model = Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").to("cuda", dtype=torch.bfloat16).eval()
  ```
  (Note: `Sam2Model` logs a benign informational warning that `sam2_video` config is instantiating `Sam2Model` — verified harmless and all 741 weights load cleanly.)
- **Verified fast batched AMG inference pattern** (verified shape outputs on RTX 4090):
  1. Preprocess image once: `img_inputs = processor(images=pil_img, return_tensors="pt").to("cuda")` (or `bfloat16` for `pixel_values`).
  2. Compute image embeddings **once per view**:
     `image_embeddings = model.get_image_embeddings(img_inputs["pixel_values"])`
  3. Sample `N` foreground points `(x, y)` in pixel coordinates where `face_id_map != -1` (like `samesh`'s `point_grid_from_mask`, avoiding wasted background prompts).
  4. Prompt in chunks (e.g. `points_per_batch=64`):
     - `input_points`: nested list `[ [ [x, y] ] for x, y in batch_pts ]` wrapped once for batch=1 -> shape `(1, B, 1, 2)` after `processor(images=..., input_points=..., input_labels=..., return_tensors="pt")` (or pass `original_sizes` + scaled coords directly).
     - `out = model(image_embeddings=image_embeddings, input_points=pts_t, input_labels=lbls_t, multimask_output=True)` -> `out.pred_masks` shape `(1, B, 3, 256, 256)`, `out.iou_scores` shape `(1, B, 3)`.
  5. Filter & upscale:
     - `processor.post_process_masks(out.pred_masks.cpu(), original_sizes)` upscales to `(H, W)`.
     - Alternatively use `processor.image_processor.filter_masks(...)` + `post_process_for_mask_generation(...)` (verified in `transformers.models.sam2.image_processing_sam2`) or compute stability score `area(logit > offset) / area(logit > -offset)` with `pred_iou_thresh=0.5`, `stability_score_thresh=0.7`, `stability_score_offset=1.0` (`configs/mesh_segmentation.yaml:16-18`) and IoU-based NMS (`crops_nms_thresh=0.7`).

### 2.3 `google/siglip-base-patch16-384` Zero-Shot API

Verified from Hugging Face `config.json`/`preprocessor_config.json` and `transformers.models.siglip.modeling_siglip.SiglipModel.forward`:
- Input image resolution: `384x384`, `mean=[0.5, 0.5, 0.5]`, `std=[0.5, 0.5, 0.5]`, bicubic (`resample=3`).
- Load with `AutoProcessor` / `SiglipProcessor` and `AutoModel` / `SiglipModel`:
  ```python
  from transformers import SiglipModel, SiglipProcessor

  processor = SiglipProcessor.from_pretrained("google/siglip-base-patch16-384")
  model = SiglipModel.from_pretrained("google/siglip-base-patch16-384").to("cuda", dtype=torch.float16).eval()
  ```
- **CRITICAL TRAP (`padding="max_length"`)**:
  `SiglipModel.forward` docstring explicitly notes:
  `# important: we pass padding="max_length" since the model was trained with this`
  Always call:
  ```python
  inputs = processor(text=prompts, images=crops, padding="max_length", truncation=True, return_tensors="pt").to("cuda")
  with torch.no_grad():
      outputs = model(**inputs)
  probs = torch.sigmoid(outputs.logits_per_image)  # (num_crops, num_prompts)
  ```
- **Why `torch.sigmoid` instead of `softmax`**: SigLIP is trained with pairwise sigmoid contrastive loss (`logits = cos_sim * exp(logit_scale) + logit_bias`), so probabilities per prompt are independent sigmoids (`torch.sigmoid(logits_per_image)`). For assigning one winning spool among `K` prompts on a crop, `argmax` over `logits_per_image` (or `probs`) selects the best prompt, while raw `probs` gives an absolute confidence score (useful to detect weak matches and trigger geometric/dominant-spool fallback!).
- **Optional reference image matching**: `outputs.image_embeds` are already L2-normalized (`image_embeds / norm`), so cosine similarity against a user-uploaded reference image embedding is directly `crop_embeds @ ref_embed.T`.

---

## 3. Bambu Studio & OrcaSlicer `.3mf` Specification

Verified directly in C++ upstream sources:
- `bambulab/BambuStudio` (`master`): `src/libslic3r/Model.cpp`, `src/libslic3r/Model.hpp`, `src/libslic3r/TriangleSelector.cpp`, `src/libslic3r/TriangleSelector.hpp`, `src/libslic3r/Format/bbs_3mf.cpp`, `src/libslic3r/Format/bbs_3mf.hpp`
- `SoftFever/OrcaSlicer` (`main`): `src/libslic3r/Model.cpp`, `src/libslic3r/TriangleSelector.cpp`, `src/libslic3r/Format/bbs_3mf.cpp`
- Cross-checked against `SamiSalah221/3mf-to-glb` (`master`): `docs/3MF-COLOR-RESOLUTION-TECHNICAL-SPEC.md`, `src/lib/build3MF.ts`

### 3.1 Exact `paint_color` String Encoding

**Resolution of the question (`SLOT_CODES` vs `TriangleSelector::serialize()`)**:
They are **the exact same format**. `SLOT_CODES` (`CONST_FILAMENTS` in both `BambuStudio/src/libslic3r/Model.cpp:58-61` and `OrcaSlicer/src/libslic3r/Model.cpp:105-108`) is the precomputed lookup table for **unsplit leaf triangles** emitted by `TriangleSelector::serialize()` + `FacetsAnnotation::get_triangle_as_string()`:

```cpp
const std::vector<std::string> CONST_FILAMENTS = {
    "",   "4",  "8",  "0C", "1C",  "2C",  "3C",  "4C",  "5C",  "6C",  "7C",  "8C",  "9C",  "AC",  "BC",  "CC", "DC",
         "EC", "0FC", "1FC", "2FC", "3FC", "4FC", "5FC", "6FC", "7FC", "8FC", "9FC", "AFC", "BFC", "CFC", "DFC", "EFC",
};
```

How the nibble stream works (`TriangleSelector.cpp:2067-2144`, `Model.cpp:4706-4762`):
- Bits are packed 4 bits per hex digit (`xxyy`: low 2 bits `yy = split_sides`, high 2 bits `xx = state` when `yy == 0`).
- `get_triangle_as_string()` reads 4-bit chunks from start to end of the triangle's bit slice and **prepends** each uppercase hex char (`out.insert(out.begin(), digit)`). Therefore, the string is read **right-to-left** when decoding!
- For an **unsplit per-triangle slot** (1-based `slot`, `1..32`):
  - `slot = 0` (`NONE`, unpainted -> inherits part/object `extruder`): omit `paint_color` attribute (`""`).
  - `slot = 1` (`Extruder1`): `"4"` (`0b01_00`: `yy=0`, `xx=1`). Note: `Model::obj_import_face_color_deal` (`Model.cpp:4371`) skips `0` and writes `"4"` for `1` (or omitting `paint_color` when `part/object extruder == 1` produces identical slicing with smaller XML).
  - `slot = 2` (`Extruder2`): `"8"` (`0b10_00`: `yy=0`, `xx=2`).
  - `slot = 3..17` (`Extruder3..17`): `f"{slot - 3:X}C"` -> `"0C"`, `"1C"`, ..., `"EC"` (reversed nibbles `[0xC, slot - 3]`).
  - `slot = 18..32` (`Extruder18..32`): `f"{slot - 18:X}FC"` -> `"0FC"`, `"1FC"`, ..., `"EFC"` (reversed nibbles `[0xC, 0xF, slot - 18]`).
  - General formula for any `slot >= 3`:
    Let `n = slot - 3`. Emit nibbles `[0xC]`, then `n // 15` copies of `0xF`, then `n % 15`, and reverse the hex characters! (Verified in `TriangleSelector.cpp:2111-2120` and `OrcaSlicer/TriangleSelector.cpp:1985-2002` for up to `ExtruderMax`).
- **How Bambu Studio & OrcaSlicer parse `paint_color`**:
  - `bbs_3mf.cpp` reads `paint_color` (`MMU_SEGMENTATION_ATTR = "paint_color"`, line 336) and calls `volume->mmu_segmentation_facets.set_triangle_from_string(i, attr)` (`bbs_3mf.cpp:5870, 6035`).
  - Both BambuStudio and OrcaSlicer use the exact same `FacetsAnnotation::set_triangle_from_string` + `TriangleSelector::deserialize`.
  - **CRITICAL TRAP (Uppercase hex ONLY!)**: `Model.cpp:4741-4745` validates `const bool hex = (ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'F'); if (!hex) return;`. **Lowercase hex (`"0c"`, `"ac"`) is silently rejected and drops the triangle's paint!** Always emit uppercase hex.
  - **CRITICAL TRAP (No standard `pid`/`p1`/`p2`/`p3`)**: Bambu Studio ignores standard 3MF `<basematerials>` / `pid` / `p1` for MMU painting and uses `paint_color` + `model_settings.config` + `project_settings.config`.

### 3.2 Exact OPC ZIP Layout

Verified in `bbs_3mf.cpp:154-194, 7394-7590, 7645-8263, 8545-9055`:

```text
output.3mf (ZIP, DEFLATE)
├── [Content_Types].xml
├── _rels/.rels
├── 3D/
│   ├── 3dmodel.model               (root assembly: components + <build>, or inline mesh)
│   ├── _rels/3dmodel.model.rels    (relationship to /3D/Objects/object_1.model)
│   └── Objects/
│       └── object_1.model          (mesh <vertices> + <triangles> with paint_color)
└── Metadata/
    ├── model_settings.config       (XML: object/part extruder + plate instances)
    └── project_settings.config     (JSON: filament_colour, filament_type, etc.)
```

Notes on optional files:
- `Metadata/plate_1.png`, `Metadata/plate_1_small.png`, and `Metadata/plate_1.json` (`PlateBBoxData` via `PATTERN_CONFIG_FILE_FORMAT`, `bbs_3mf.hpp:32`) are optional on import (`bbs_3mf.cpp:2398-2409` skips missing auxiliary metadata cleanly). If `_rels/.rels` omits thumbnail relationships (or includes only `3D/3dmodel.model`), importers load cleanly without missing-file warnings.
- Production-extension split layout (`3D/3dmodel.model` referencing `/3D/Objects/object_1.model` via `3D/_rels/3dmodel.model.rels` with `p:path` and `p:UUID`) is the exact layout Bambu Studio and OrcaSlicer emit (`m_split_model = true`, `SaveStrategy::SplitModel`).

### 3.3 Exact XML & JSON Schemas

1. **`[Content_Types].xml`** (`bbs_3mf.cpp:7397-7403`):
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
    <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
    <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
    <Default Extension="png" ContentType="image/png"/>
    <Default Extension="gcode" ContentType="text/x.gcode"/>
   </Types>
   ```

2. **`_rels/.rels`** (`bbs_3mf.cpp:7523-7527`):
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
    <Relationship Target="/3D/3dmodel.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
   </Relationships>
   ```

3. **`3D/_rels/3dmodel.model.rels`** (`bbs_3mf.cpp:7908`):
   ```xml
   <?xml version="1.0" encoding="UTF-8"?>
   <Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
    <Relationship Target="/3D/Objects/object_1.model" Id="rel-1" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
   </Relationships>
   ```

4. **`3D/3dmodel.model`** (`bbs_3mf.cpp:7647-7651, 7725-7759, 7967-8010, 8276-8303`):
   - **CRITICAL TRAP (`Application` metadata)**: `bbs_3mf.cpp:4629` (BambuStudio) and `OrcaSlicer/bbs_3mf.cpp:4194` set `m_is_bbl_3mf = true` ONLY when `<metadata name="Application">` starts with `"BambuStudio-"` (or `"OrcaSlicer-"` in OrcaSlicer). Without `"BambuStudio-..."`, Bambu Studio treats the archive as a foreign 3MF!
   - Root attributes:
     ```xml
     <model unit="millimeter" xml:lang="en-US"
            xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
            xmlns:BambuStudio="http://schemas.bambulab.com/package/2021"
            xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
            requiredextensions="p">
       <metadata name="Application">BambuStudio-01.10.01.50</metadata>
       <metadata name="BambuStudio:3mfVersion">1</metadata>
       <resources>
         <object id="2" p:UUID="00000001-61cb-4c03-9d28-80fed5dfa1dc" type="model">
           <components>
             <component p:path="/3D/Objects/object_1.model" objectid="1"
                        p:UUID="00000000-b206-40ff-9872-83e8017abed1"
                        transform="1 0 0 0 1 0 0 0 1 0 0 0"/>
           </components>
         </object>
       </resources>
       <build p:UUID="2c7c17d8-22b5-4d84-8835-1976022ea369">
         <item objectid="2" p:UUID="00000002-b1ec-4553-aec9-835e5b724bb4"
               transform="1 0 0 0 1 0 0 0 1 0 0 0" printable="1"/>
       </build>
     </model>
     ```

5. **`3D/Objects/object_1.model`** (`bbs_3mf.cpp:8113-8259`):
   - Contains `<object id="1" p:UUID="..." type="model"><mesh><vertices>...</vertices><triangles>...</triangles></mesh></object>`.
   - Triangles: `<triangle v1="0" v2="1" v3="2" paint_color="0C"/>` (omit `paint_color` if `slot == 0` or matching default part extruder `1`).

6. **`Metadata/model_settings.config`** (`bbs_3mf.cpp:8695-9055`):
   - `<object id="2">` matches root `3dmodel.model` object id; `<part id="1" subtype="normal_part">` matches sub-model `objectid="1"`.
   - `extruder` metadata values are **1-based** (`"1"`, `"2"`, ..., `"16"`).
   - `matrix` metadata is 4x4 **row-major** 16 floats (`"1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"`), whereas 3MF XML `transform` attributes in `3dmodel.model` are 4x3 **column-major** 12 floats (`bbs_3mf.cpp:8265-8274` vs `8761-8770`).
   - Required `<plate>` structure:
     ```xml
     <?xml version="1.0" encoding="UTF-8"?>
     <config>
       <object id="2">
         <metadata key="name" value="model"/>
         <metadata key="extruder" value="1"/>
         <metadata face_count="1234"/>
         <part id="1" subtype="normal_part">
           <metadata key="name" value="model"/>
           <metadata key="matrix" value="1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1"/>
           <metadata key="extruder" value="1"/>
           <mesh_stat face_count="1234" edges_fixed="0" degenerate_facets="0"
                      facets_removed="0" facets_reversed="0" backwards_edges="0"/>
         </part>
       </object>
       <plate>
         <metadata key="plater_id" value="1"/>
         <metadata key="plater_name" value=""/>
         <metadata key="locked" value="false"/>
         <metadata key="filament_map_mode" value="Auto For Flush"/>
         <metadata key="filament_maps" value="1 2 3 4"/>
         <model_instance>
           <metadata key="object_id" value="2"/>
           <metadata key="instance_id" value="0"/>
           <metadata key="identify_id" value="1"/>
         </model_instance>
       </plate>
     </config>
     ```

7. **`Metadata/project_settings.config`** (`bbs_3mf.cpp:8545-8553, 3132-3162`):
   - JSON object with **0-indexed** arrays (`filament_colour[slot - 1]` corresponds to 1-based `extruder` / `paint_color` slot):
     - `filament_colour`: `["#1A1A1A", "#C12E1F", ...]` (`#RRGGBB` uppercase hex)
     - `filament_multi_colour`: same array of hex strings
     - `default_filament_colour`: `["" , ...]` or matching hex array
     - `filament_type`: `["PLA", "PLA", ...]`
     - `filament_settings_id`: `["Bambu PLA Basic @BBL X1C", ...]`
     - `filament_vendor`: `["Bambu Lab", ...]`
     - `filament_ids`: `["GFA00", ...]`
     - `single_extruder_multi_material`: `1` (or `"1"`)
     - `from`: `"project"`, `name`: `"project_settings"`, `version`: `"01.10.01.50"`

---

## 4. Local Slicer Executables Check

Checked `D:\`, `C:\Program Files`, `C:\Program Files (x86)`, `%LOCALAPPDATA%`, `%APPDATA%`, and Start Menu shortcuts:

| Slicer | Status | Verified Path |
|---|---|---|
| **Bambu Studio** | **Installed** | `D:\tmp\slicers\bambu\bambu-studio.exe` (159,776 bytes) |
| **OrcaSlicer** | **Installed** | `D:\tmp\slicers\orca\orca-slicer.exe` (303,104 bytes) |
| **PrusaSlicer** | **Installed** | `D:\tmp\slicers\PrusaSlicer-2.9.6\prusa-slicer-console.exe` & `D:\tmp\cwdtest\Programs\PrusaSlicer-2.9.9\prusa-slicer-console.exe` |

Note: `amspaint doctor` should probe `PATH`, standard Windows install folders (`C:\Program Files\Bambu Studio`, `C:\Program Files\OrcaSlicer`, `C:\Program Files\Prusa3D\PrusaSlicer`), and `D:\tmp\slicers\{bambu,orca,PrusaSlicer-*}` (or `AMSP_SLICER_PATH` / `shutil.which`). Also check `shutil.which("vaseweld")` so `doctor` reports companion tool availability.

---

## 5. Companion Conventions (`vaseweld` & `cutloom`)

Inspected `D:\Repos\ideas\vaseweld` and `D:\Repos\ideas\cutloom`:
- **License & Author**: MIT License (`Copyright (c) 2026 Christo Bosch` / `Booyaka101`, `cbosch101@gmail.com`).
- **Packaging (`pyproject.toml`)**:
  - `setuptools>=68.0` with `where = ["src"]` (`src/amspaint/...`).
  - `requires-python = ">=3.12"`.
  - `[project.scripts]` -> `amspaint = "amspaint.cli:main"`.
  - `[tool.pytest.ini_options]` with `testpaths = ["tests"]`.
- **CLI ergonomics (`cutloom/src/cutloom/cli.py`, `vaseweld/src/vaseweld/cli.py`)**:
  - `typer` CLI with `--version` / `-V` and `no_args_is_help=True`.
  - `doctor` command inspecting CUDA GPU (`torch.cuda.is_available()`, device name, `bf16` support), `moderngl` standalone context, `huggingface_hub.try_to_load_from_cache(...)` against `HF_HOME`, and external slicer/`vaseweld` binaries.
  - `ui` command binding FastAPI + `uvicorn` on `127.0.0.1:8422` (`cutloom` uses `8421`) with auto-browser launch (`--no-browser` flag).
- **Documentation style**:
  - Clean engineering tone, **no em dashes** in UI copy or docs, exact observed CLI output and timings, and a companion note linking `vaseweld` (`https://github.com/Booyaka101/vaseweld`) for spiral-vase G-code post-processing.
