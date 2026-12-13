import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/OrbitControls.js';

// State
const state = {
  sessionId: null,
  presets: [],
  presetsBySeries: {},
  rack: [],
  brushSlot: 0,
  mode: 'inspect', // 'inspect' | 'brush'
  wireframe: false,
  turntable: false,
  hasPainted: false,
  meshMeta: null,
  // Geometry buffers for fast Three.js coloring & brush hit testing
  nFaces: 0,
  triPositions: null, // Float32Array (9 * F)
  triCentroids: null, // Float32Array (3 * F)
  faceSlots: null, // Int32Array (F)
  faceRegions: null, // Int32Array (F)
  meshRadius: 50,
  pendingBrushFaces: new Set(),
  isBrushing: false,
  optimizeTimer: null,
  activeJobSource: null,
};

// DOM references
const el = {
  gpuPill: document.getElementById('gpu-pill'),
  slicerPill: document.getElementById('slicer-pill'),
  projectFileInput: document.getElementById('project-file-input'),
  btnSaveProject: document.getElementById('btn-save-project'),
  btnExport3mf: document.getElementById('btn-export-3mf'),
  meshBadge: document.getElementById('mesh-badge'),
  dropzone: document.getElementById('dropzone'),
  meshFileInput: document.getElementById('mesh-file-input'),
  sampleButtons: document.getElementById('sample-buttons'),
  meshMeta: document.getElementById('mesh-meta'),
  metaFaces: document.getElementById('meta-faces'),
  metaDims: document.getElementById('meta-dims'),
  metaWatertight: document.getElementById('meta-watertight'),
  spoolList: document.getElementById('spool-list'),
  btnAddSpool: document.getElementById('btn-add-spool'),
  btnRemSpool: document.getElementById('btn-rem-spool'),
  selectRackPreset: document.getElementById('select-rack-preset'),
  btnLoadRack: document.getElementById('btn-load-rack'),
  btnSaveRack: document.getElementById('btn-save-rack'),
  paintElapsed: document.getElementById('paint-elapsed'),
  btnAutoPaint: document.getElementById('btn-auto-paint'),
  progressPanel: document.getElementById('progress-panel'),
  paintProgress: document.getElementById('paint-progress'),
  paintStageLabel: document.getElementById('paint-stage-label'),
  paintPctLabel: document.getElementById('paint-pct-label'),
  errorBanner: document.getElementById('error-banner'),
  btnResetRaw: document.getElementById('btn-reset-raw'),
  sliderPurge: document.getElementById('slider-purge'),
  outPurge: document.getElementById('out-purge'),
  selectLayerHeight: document.getElementById('select-layer-height'),
  inputMinFaces: document.getElementById('input-min-faces'),
  threeStage: document.getElementById('three-stage'),
  viewportEmpty: document.getElementById('viewport-empty'),
  btnModeInspect: document.getElementById('btn-mode-inspect'),
  btnModeBrush: document.getElementById('btn-mode-brush'),
  brushBar: document.getElementById('brush-bar'),
  brushSwatches: document.getElementById('brush-swatches'),
  sliderBrushRadius: document.getElementById('slider-brush-radius'),
  btnToggleWire: document.getElementById('btn-toggle-wire'),
  btnToggleTurntable: document.getElementById('btn-toggle-turntable'),
  btnResetCam: document.getElementById('btn-reset-cam'),
  inspectorCard: document.getElementById('inspector-card'),
  inspectorTitle: document.getElementById('inspector-title'),
  inspectorMeta: document.getElementById('inspector-meta'),
  inspectorScores: document.getElementById('inspector-scores'),
  btnCloseInspector: document.getElementById('btn-close-inspector'),
  purgeHeadline: document.getElementById('purge-headline'),
  hudSpools: document.getElementById('hud-spools'),
  hudLayers: document.getElementById('hud-layers'),
  hudGrams: document.getElementById('hud-grams'),
  hudTime: document.getElementById('hud-time'),
};

// Three.js scene setup
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(42, 1, 0.1, 5000);
camera.position.set(120, 95, 135);

const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
el.threeStage.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.target.set(0, 25, 0);

// Studio 3-point lighting
scene.add(new THREE.AmbientLight(0xdbeafe, 0.72));
const hemiLight = new THREE.HemisphereLight(0xf8fafc, 0x1e293b, 0.65);
scene.add(hemiLight);
const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
keyLight.position.set(140, 220, 160);
scene.add(keyLight);
const fillLight = new THREE.DirectionalLight(0x93c5fd, 0.55);
fillLight.position.set(-150, 90, -110);
scene.add(fillLight);
const rimLight = new THREE.DirectionalLight(0xfde68a, 0.35);
rimLight.position.set(0, -80, -160);
scene.add(rimLight);

// Bambu 256x256mm virtual build plate grid
const buildPlateGroup = new THREE.Group();
const gridHelper = new THREE.GridHelper(256, 16, 0x38bdf8, 0x1e293b);
gridHelper.material.opacity = 0.45;
gridHelper.material.transparent = true;
buildPlateGroup.add(gridHelper);

const plateGeo = new THREE.PlaneGeometry(256, 256);
const plateMat = new THREE.MeshBasicMaterial({
  color: 0x0d1422,
  transparent: true,
  opacity: 0.45,
  side: THREE.DoubleSide,
  depthWrite: false,
});
const plateMesh = new THREE.Mesh(plateGeo, plateMat);
plateMesh.rotation.x = -Math.PI / 2;
plateMesh.position.y = -0.05;
buildPlateGroup.add(plateMesh);
scene.add(buildPlateGroup);

// Container for active 3D print mesh (rotated -90 deg X so Z-up STL/3MF stands Y-up)
const modelGroup = new THREE.Group();
modelGroup.rotation.x = -Math.PI / 2;
scene.add(modelGroup);

let solidMesh = null;
let wireMesh = null;

const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();

function resizeViewport() {
  const rect = el.threeStage.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height));
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}
window.addEventListener('resize', resizeViewport);
new ResizeObserver(resizeViewport).observe(el.threeStage);
resizeViewport();

function animate() {
  requestAnimationFrame(animate);
  if (state.turntable && solidMesh) {
    modelGroup.rotation.z += 0.005;
  }
  controls.update();
  renderer.render(scene, camera);
}
animate();

// Helpers
function showError(msg) {
  if (!msg) {
    el.errorBanner.hidden = true;
    el.errorBanner.textContent = '';
    return;
  }
  el.errorBanner.hidden = false;
  el.errorBanner.textContent = msg;
}

function hexToRgbLinear(hex) {
  const clean = (hex || '#94A3B8').replace('#', '');
  const r = parseInt(clean.slice(0, 2), 16) / 255;
  const g = parseInt(clean.slice(2, 4), 16) / 255;
  const b = parseInt(clean.slice(4, 6), 16) / 255;
  const c = new THREE.Color(r, g, b);
  return [c.r, c.g, c.b];
}

function amsLabel(idx) {
  const unit = String.fromCharCode(65 + Math.floor(idx / 4));
  const bay = (idx % 4) + 1;
  return `${unit}${bay}`;
}

function buildPresetSelectHtml(selectedPresetId) {
  const parts = ['<option value="">Custom Color</option>'];
  for (const [series, items] of Object.entries(state.presetsBySeries)) {
    parts.push(`<optgroup label="${escapeHtml(series)}">`);
    for (const p of items) {
      const sel = p.id === selectedPresetId ? ' selected' : '';
      parts.push(`<option value="${escapeHtml(p.id)}"${sel}>${escapeHtml(p.name)}</option>`);
    }
    parts.push('</optgroup>');
  }
  return parts.join('');
}

function escapeHtml(str) {
  return String(str ?? '')
    .replaceAll('&', '&amp;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('"', '&quot;');
}

function renderBrushSwatches() {
  el.brushSwatches.innerHTML = '';
  state.rack.forEach((slot, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'brush-swatch' + (state.brushSlot === idx ? ' selected' : '');
    btn.style.background = slot.color_hex;
    btn.title = `${amsLabel(idx)}: ${slot.name} (${slot.filament_type})`;
    btn.addEventListener('click', () => {
      state.brushSlot = idx;
      renderBrushSwatches();
      renderRack();
    });
    el.brushSwatches.appendChild(btn);
  });
}

function renderRack() {
  el.spoolList.innerHTML = '';
  const n = state.rack.length;
  document.querySelectorAll('.rack-size-btn').forEach((b) => {
    b.classList.toggle('btn-active', Number(b.dataset.slots) === n);
  });
  el.btnAddSpool.disabled = n >= 16;
  el.btnRemSpool.disabled = n <= 1;

  state.rack.forEach((slot, idx) => {
    slot.slot_index = idx;
    const card = document.createElement('div');
    card.className = 'spool-card' + (state.mode === 'brush' && state.brushSlot === idx ? ' active-brush' : '');

    const top = document.createElement('div');
    top.className = 'spool-top';

    const bay = document.createElement('span');
    bay.className = 'spool-bay';
    bay.textContent = amsLabel(idx);

    const colorInput = document.createElement('input');
    colorInput.type = 'color';
    colorInput.className = 'spool-color';
    colorInput.value = slot.color_hex;
    colorInput.title = 'Pick spool color';
    colorInput.addEventListener('input', (e) => {
      slot.color_hex = e.target.value.toUpperCase();
      slot.preset_id = null;
      presetSel.value = '';
      recolorMeshFromSlots();
      renderBrushSwatches();
    });
    colorInput.addEventListener('change', () => syncRackToServer());

    const presetSel = document.createElement('select');
    presetSel.innerHTML = buildPresetSelectHtml(slot.preset_id);
    presetSel.addEventListener('change', (e) => {
      const pid = e.target.value;
      const found = state.presets.find((p) => p.id === pid);
      if (found) {
        slot.preset_id = found.id;
        slot.name = found.name;
        slot.vendor = found.vendor;
        slot.filament_type = found.filament_type;
        slot.filament_settings_id = found.filament_settings_id;
        slot.color_hex = found.color_hex;
        slot.nozzle_temp_c = found.nozzle_temp_c;
        slot.bed_temp_c = found.bed_temp_c;
        slot.flush_multiplier = found.flush_multiplier;
        colorInput.value = found.color_hex;
        matBadge.textContent = found.series.includes('Silk') ? 'Silk' : found.filament_type;
        recolorMeshFromSlots();
        renderBrushSwatches();
        syncRackToServer();
      }
    });

    const matBadge = document.createElement('span');
    matBadge.className = 'material-badge';
    matBadge.textContent = (slot.filament_settings_id || '').includes('Silk')
      ? 'Silk'
      : slot.filament_type || 'PLA';

    top.append(bay, colorInput, presetSel, matBadge);

    const bottom = document.createElement('div');
    bottom.className = 'spool-bottom';

    const promptInput = document.createElement('input');
    promptInput.type = 'text';
    promptInput.placeholder = 'Semantic prompt (e.g. scales, wings, eyes)';
    promptInput.value = slot.prompt || '';
    promptInput.addEventListener('input', (e) => {
      slot.prompt = e.target.value;
    });
    promptInput.addEventListener('change', () => syncRackToServer());

    const refLabel = document.createElement('label');
    refLabel.className = 'ref-btn' + (slot.reference_image_b64 ? ' has-ref' : '');
    refLabel.title = slot.reference_image_b64
      ? 'Reference image attached (click to replace)'
      : 'Attach optional reference image';
    if (slot.reference_image_b64) {
      const thumb = document.createElement('img');
      thumb.className = 'ref-thumb';
      thumb.src = slot.reference_image_b64;
      thumb.alt = 'Ref';
      refLabel.appendChild(thumb);
    }
    const refText = document.createElement('span');
    refText.textContent = slot.reference_image_b64 ? 'Ref' : '+Img';
    refLabel.appendChild(refText);

    const refInput = document.createElement('input');
    refInput.type = 'file';
    refInput.accept = 'image/*';
    refInput.className = 'visually-hidden';
    refInput.addEventListener('change', (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        slot.reference_image_b64 = reader.result;
        renderRack();
        syncRackToServer();
      };
      reader.readAsDataURL(file);
    });
    refLabel.appendChild(refInput);

    bottom.append(promptInput, refLabel);
    card.append(top, bottom);
    el.spoolList.appendChild(card);
  });

  renderBrushSwatches();
}

async function syncRackToServer() {
  if (!state.sessionId) return;
  try {
    await fetch(`/api/session/${state.sessionId}/rack`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'Studio Rack', slots: state.rack }),
    });
  } catch (err) {
    console.warn('Rack sync failed:', err);
  }
}

async function setRackSize(count) {
  const clamped = Math.max(1, Math.min(16, count));
  try {
    const res = await fetch(`/api/presets?slots=${clamped}`);
    const data = await res.json();
    const defaults = data.default_rack.slots;
    const next = [];
    for (let i = 0; i < clamped; i++) {
      if (i < state.rack.length) {
        next.push({ ...state.rack[i], slot_index: i });
      } else {
        next.push({ ...defaults[i], slot_index: i });
      }
    }
    state.rack = next;
    if (state.brushSlot >= clamped) state.brushSlot = 0;
    renderRack();
    recolorMeshFromSlots();
    syncRackToServer();
  } catch (err) {
    showError(`Failed to resize rack: ${err.message}`);
  }
}

// Geometry & Three.js rendering
function clearThreeMesh() {
  if (solidMesh) {
    solidMesh.geometry.dispose();
    solidMesh.material.dispose();
    modelGroup.remove(solidMesh);
    solidMesh = null;
  }
  if (wireMesh) {
    wireMesh.geometry.dispose();
    wireMesh.material.dispose();
    modelGroup.remove(wireMesh);
    wireMesh = null;
  }
}

function buildNonIndexedMesh(verticesF32, facesU32, faceSlotsI32, faceRegionsI32) {
  clearThreeMesh();
  const nFaces = Math.floor(facesU32.length / 3);
  state.nFaces = nFaces;
  state.faceSlots = faceSlotsI32;
  state.faceRegions = faceRegionsI32;

  const positions = new Float32Array(nFaces * 9);
  const centroids = new Float32Array(nFaces * 3);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;

  for (let f = 0; f < nFaces; f++) {
    const i0 = facesU32[f * 3] * 3;
    const i1 = facesU32[f * 3 + 1] * 3;
    const i2 = facesU32[f * 3 + 2] * 3;

    const x0 = verticesF32[i0], y0 = verticesF32[i0 + 1], z0 = verticesF32[i0 + 2];
    const x1 = verticesF32[i1], y1 = verticesF32[i1 + 1], z1 = verticesF32[i1 + 2];
    const x2 = verticesF32[i2], y2 = verticesF32[i2 + 1], z2 = verticesF32[i2 + 2];

    const p = f * 9;
    positions[p] = x0; positions[p + 1] = y0; positions[p + 2] = z0;
    positions[p + 3] = x1; positions[p + 4] = y1; positions[p + 5] = z1;
    positions[p + 6] = x2; positions[p + 7] = y2; positions[p + 8] = z2;

    const c = f * 3;
    centroids[c] = (x0 + x1 + x2) / 3;
    centroids[c + 1] = (y0 + y1 + y2) / 3;
    centroids[c + 2] = (z0 + z1 + z2) / 3;

    minX = Math.min(minX, x0, x1, x2); maxX = Math.max(maxX, x0, x1, x2);
    minY = Math.min(minY, y0, y1, y2); maxY = Math.max(maxY, y0, y1, y2);
    minZ = Math.min(minZ, z0, z1, z2); maxZ = Math.max(maxZ, z0, z1, z2);
  }

  state.triPositions = positions;
  state.triCentroids = centroids;

  const colors = new Float32Array(nFaces * 9);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geo.computeVertexNormals();
  geo.computeBoundingSphere();

  // Position model centered on XY and resting at Y=0 in Three.js world space
  const cx = 0.5 * (minX + maxX);
  const cy = 0.5 * (minY + maxY);
  const spanX = maxX - minX;
  const spanY = maxY - minY;
  const spanZ = maxZ - minZ;
  state.meshRadius = Math.max(1, 0.5 * Math.hypot(spanX, spanY, spanZ));

  modelGroup.position.set(-cx, -minZ, cy);
  modelGroup.rotation.z = 0;

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.42,
    metalness: 0.06,
    side: THREE.DoubleSide,
    flatShading: true,
  });

  solidMesh = new THREE.Mesh(geo, mat);
  modelGroup.add(solidMesh);

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0x05080f,
    wireframe: true,
    transparent: true,
    opacity: 0.25,
    polygonOffset: true,
    polygonOffsetFactor: -1,
  });
  wireMesh = new THREE.Mesh(geo, wireMat);
  wireMesh.visible = state.wireframe;
  modelGroup.add(wireMesh);

  recolorMeshFromSlots();
  el.viewportEmpty.hidden = true;
  resetCameraView(spanX, spanY, spanZ);
}

function resetCameraView(spanX, spanY, spanZ) {
  const sx = spanX || state.meshMeta?.extents_mm?.[0] || 80;
  const sy = spanY || state.meshMeta?.extents_mm?.[1] || 80;
  const sz = spanZ || state.meshMeta?.extents_mm?.[2] || 80;
  const radius = Math.max(10, 0.5 * Math.hypot(sx, sy, sz));
  const dist = radius * 2.35;
  controls.target.set(0, sz * 0.48, 0);
  camera.position.set(dist * 0.78, sz * 0.62 + dist * 0.45, -dist * 0.78);
  camera.near = Math.max(0.05, radius * 0.005);
  camera.far = Math.max(2000, radius * 40);
  camera.updateProjectionMatrix();
  controls.update();
}

function recolorMeshFromSlots() {
  if (!solidMesh || !state.faceSlots) return;
  const colorAttr = solidMesh.geometry.getAttribute('color');
  const arr = colorAttr.array;
  const palette = state.rack.map((s) => hexToRgbLinear(s.color_hex));
  const unpainted = hexToRgbLinear('#8D99AE');

  const slots = state.faceSlots;
  for (let f = 0; f < state.nFaces; f++) {
    const slot = slots[f];
    const rgb = slot >= 0 && slot < palette.length ? palette[slot] : unpainted;
    const base = f * 9;
    arr[base] = rgb[0]; arr[base + 1] = rgb[1]; arr[base + 2] = rgb[2];
    arr[base + 3] = rgb[0]; arr[base + 4] = rgb[1]; arr[base + 5] = rgb[2];
    arr[base + 6] = rgb[0]; arr[base + 7] = rgb[1]; arr[base + 8] = rgb[2];
  }
  colorAttr.needsUpdate = true;
}

async function fetchGeometryAndLoad(sessionId) {
  const res = await fetch(`/api/session/${sessionId}/geometry`);
  if (!res.ok) throw new Error(`Failed to fetch geometry (${res.status})`);
  const buf = await res.arrayBuffer();
  const header = new Int32Array(buf, 0, 4);
  const nVerts = header[0];
  const nFaces = header[1];

  let offset = 16;
  const verts = new Float32Array(buf, offset, nVerts * 3);
  offset += nVerts * 3 * 4;
  const faces = new Uint32Array(buf, offset, nFaces * 3);
  offset += nFaces * 3 * 4;
  const faceSlots = new Int32Array(buf, offset, nFaces).slice();
  offset += nFaces * 4;
  const faceRegions = new Int32Array(buf, offset, nFaces).slice();

  buildNonIndexedMesh(verts, faces, faceSlots, faceRegions);
}

async function fetchFaceSlots(sessionId) {
  const res = await fetch(`/api/session/${sessionId}/face_slots`);
  if (!res.ok) throw new Error(`Failed to fetch face slots (${res.status})`);
  const buf = await res.arrayBuffer();
  const header = new Int32Array(buf, 0, 2);
  const nFaces = header[0];
  state.faceSlots = new Int32Array(buf, 8, nFaces).slice();
  state.faceRegions = new Int32Array(buf, 8 + nFaces * 4, nFaces).slice();
  recolorMeshFromSlots();
}

function updatePurgeHud(summary) {
  if (!summary) return;
  const before = summary.before_swaps ?? 0;
  const after = summary.after_swaps ?? 0;
  const pct = Math.round(summary.pct_saved ?? 0);
  const sign = pct > 0 ? '-' : '';
  el.purgeHeadline.innerHTML =
    `Swaps: ${before} -> ${after} <span class="purge-savings">(${sign}${Math.abs(pct)}% purge waste)</span>`;

  const afterStats = summary.after_stats || {};
  const used = afterStats.unique_spools_used || [];
  el.hudSpools.textContent = String(used.length);
  el.hudLayers.textContent = `${afterStats.swap_affected_layers ?? 0} / ${afterStats.total_layers ?? 0}`;
  el.hudGrams.textContent = `${(summary.purge_grams_saved ?? 0).toFixed(1)} g`;
  el.hudTime.textContent = `${((summary.extra_time_saved_s ?? 0) / 60).toFixed(1)} min`;
}

function applySessionState(data) {
  state.sessionId = data.session_id;
  state.meshMeta = data.mesh_stats;
  state.hasPainted = Boolean(data.has_painted);

  if (data.rack?.slots?.length) {
    state.rack = data.rack.slots;
    renderRack();
  }

  const st = data.mesh_stats;
  if (st) {
    el.meshBadge.textContent = data.mesh_name || 'Loaded';
    el.meshBadge.className = 'pill pill-ok';
    el.meshMeta.hidden = false;
    el.metaFaces.textContent = Number(st.cleaned_faces).toLocaleString();
    const ex = st.extents_mm || [0, 0, 0];
    el.metaDims.textContent = `${ex[0].toFixed(0)} x ${ex[1].toFixed(0)} x ${ex[2].toFixed(0)}`;
    el.metaWatertight.textContent = st.is_watertight ? 'Yes' : 'Open';
  }

  el.btnAutoPaint.disabled = !state.sessionId;
  el.btnExport3mf.disabled = !state.sessionId;
  el.btnSaveProject.disabled = !state.sessionId;
  el.sliderPurge.disabled = !state.hasPainted;
  el.btnResetRaw.disabled = !state.hasPainted;

  if (data.swap_summary) {
    updatePurgeHud(data.swap_summary);
  }
}

async function loadMeshFile(file) {
  showError('');
  const form = new FormData();
  form.append('file', file);
  form.append('rack_json', JSON.stringify({ name: 'Studio Rack', slots: state.rack }));

  try {
    const isProject = file.name.toLowerCase().endsWith('.amspaint') || file.name.toLowerCase().endsWith('.json');
    const url = isProject ? '/api/project/load' : '/api/mesh/upload';
    const res = await fetch(url, { method: 'POST', body: form });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Upload failed');
    }
    const data = await res.json();
    applySessionState(data);
    await fetchGeometryAndLoad(data.session_id);
    el.inspectorCard.hidden = true;
  } catch (err) {
    showError(err.message);
  }
}

async function loadSample(sampleName) {
  showError('');
  try {
    const res = await fetch(`/api/mesh/sample/${encodeURIComponent(sampleName)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: 'Studio Rack', slots: state.rack }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Sample load failed');
    }
    const data = await res.json();
    applySessionState(data);
    await fetchGeometryAndLoad(data.session_id);
    el.inspectorCard.hidden = true;
  } catch (err) {
    showError(err.message);
  }
}

// Auto-paint pipeline + SSE
function setStageChip(stageKey, status) {
  const order = ['render', 'sam', 'siglip', 'optimize'];
  const idx = order.indexOf(stageKey);
  document.querySelectorAll('.stage-chip').forEach((chip) => {
    const cIdx = order.indexOf(chip.dataset.stage);
    chip.classList.remove('active', 'done');
    if (status === 'done') {
      chip.classList.add('done');
    } else if (cIdx < idx) {
      chip.classList.add('done');
    } else if (cIdx === idx) {
      chip.classList.add('active');
    }
  });
}

async function runAutoPaint() {
  if (!state.sessionId) return;
  showError('');
  if (state.activeJobSource) {
    state.activeJobSource.close();
    state.activeJobSource = null;
  }

  el.btnAutoPaint.disabled = true;
  el.progressPanel.hidden = false;
  el.paintProgress.value = 2;
  el.paintStageLabel.textContent = 'Starting GPU pipeline...';
  el.paintPctLabel.textContent = '2%';
  el.paintElapsed.textContent = 'Running';
  el.paintElapsed.className = 'pill pill-warn';

  try {
    const payload = {
      rack: { name: 'Studio Rack', slots: state.rack },
      num_views: 16,
      layer_height_mm: parseFloat(el.selectLayerHeight.value),
      min_faces: parseInt(el.inputMinFaces.value, 10) || 12,
      min_area_mm2: 4.0,
      slider: parseFloat(el.sliderPurge.value) / 100.0,
    };
    const res = await fetch(`/api/session/${state.sessionId}/paint`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ detail: res.statusText }));
      throw new Error(err.detail || 'Auto-paint launch failed');
    }
    const { job_id } = await res.json();
    subscribeJobEvents(job_id);
  } catch (err) {
    el.btnAutoPaint.disabled = false;
    el.paintElapsed.textContent = 'Error';
    showError(err.message);
  }
}

function subscribeJobEvents(jobId) {
  const es = new EventSource(`/api/job/${jobId}/events`);
  state.activeJobSource = es;

  es.onmessage = async (ev) => {
    const msg = JSON.parse(ev.data);
    const pct = Math.round((msg.progress || 0) * 100);
    el.paintProgress.value = pct;
    el.paintPctLabel.textContent = `${pct}%`;
    el.paintStageLabel.textContent = msg.message || msg.stage || 'Working...';
    if (msg.stage) setStageChip(msg.stage, msg.status);

    if (msg.status === 'done') {
      es.close();
      state.activeJobSource = null;
      await finishPaintJob(jobId, msg.elapsed_s);
    } else if (msg.status === 'error') {
      es.close();
      state.activeJobSource = null;
      el.btnAutoPaint.disabled = false;
      el.paintElapsed.textContent = 'Failed';
      showError(msg.error || msg.message || 'Auto-paint failed');
    }
  };

  es.onerror = () => {
    es.close();
    state.activeJobSource = null;
    pollJobFallback(jobId);
  };
}

async function pollJobFallback(jobId) {
  while (true) {
    await new Promise((r) => setTimeout(r, 400));
    const res = await fetch(`/api/job/${jobId}`);
    if (!res.ok) break;
    const data = await res.json();
    const pct = Math.round((data.progress || 0) * 100);
    el.paintProgress.value = pct;
    el.paintPctLabel.textContent = `${pct}%`;
    el.paintStageLabel.textContent = data.message || data.stage || 'Working...';
    if (data.stage) setStageChip(data.stage, data.status);
    if (data.status === 'done') {
      await finishPaintJob(jobId, data.elapsed_s);
      break;
    }
    if (data.status === 'error') {
      el.btnAutoPaint.disabled = false;
      el.paintElapsed.textContent = 'Failed';
      showError(data.error || 'Auto-paint failed');
      break;
    }
  }
}

async function finishPaintJob(jobId, elapsedS) {
  try {
    const stRes = await fetch(`/api/session/${state.sessionId}/state`);
    const stData = await stRes.json();
    applySessionState(stData);
    await fetchFaceSlots(state.sessionId);
    setStageChip('optimize', 'done');
    el.paintProgress.value = 100;
    el.paintPctLabel.textContent = '100%';
    el.paintStageLabel.textContent = 'Complete';
    el.paintElapsed.textContent = elapsedS ? `${Number(elapsedS).toFixed(1)}s` : 'Done';
    el.paintElapsed.className = 'pill pill-ok';
  } catch (err) {
    showError(err.message);
  } finally {
    el.btnAutoPaint.disabled = false;
  }
}

// Instant CPU island cleanup optimization
function scheduleOptimize() {
  if (!state.sessionId || !state.hasPainted) return;
  if (state.optimizeTimer) clearTimeout(state.optimizeTimer);
  state.optimizeTimer = setTimeout(runOptimizeNow, 75);
}

async function runOptimizeNow(resetRaw = false) {
  if (!state.sessionId) return;
  try {
    const payload = {
      slider: resetRaw ? 0.0 : parseFloat(el.sliderPurge.value) / 100.0,
      min_faces: resetRaw ? 0 : parseInt(el.inputMinFaces.value, 10) || 12,
      min_area_mm2: resetRaw ? 0.0 : 4.0,
      layer_height_mm: parseFloat(el.selectLayerHeight.value),
      reset_overrides: resetRaw,
    };
    if (resetRaw) {
      el.sliderPurge.value = '0';
      el.outPurge.textContent = '0%';
    }
    const res = await fetch(`/api/session/${state.sessionId}/optimize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (!res.ok) return;
    const data = await res.json();
    updatePurgeHud(data.swap_summary);
    await fetchFaceSlots(state.sessionId);
  } catch (err) {
    console.warn('Optimize error:', err);
  }
}

// Region click inspection + brush painting
function raycastMesh(clientX, clientY) {
  if (!solidMesh) return null;
  const rect = renderer.domElement.getBoundingClientRect();
  pointerNDC.x = ((clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((clientY - rect.top) / rect.height) * 2 + 1;
  raycaster.setFromCamera(pointerNDC, camera);
  const hits = raycaster.intersectObject(solidMesh, false);
  return hits.length > 0 ? hits[0] : null;
}

async function inspectHitFace(faceIndex) {
  if (!state.sessionId || faceIndex == null || faceIndex < 0) return;
  try {
    const res = await fetch(`/api/session/${state.sessionId}/inspect_face/${faceIndex}`);
    if (!res.ok) return;
    const info = await res.json();
    renderInspector(info);
  } catch (err) {
    console.warn('Inspect failed:', err);
  }
}

function renderInspector(info) {
  el.inspectorCard.hidden = false;
  el.inspectorTitle.textContent = info.region_id >= 0
    ? `Region #${info.region_id} (Face ${info.face_index})`
    : `Face #${info.face_index}`;
  el.inspectorMeta.innerHTML =
    `<span>${Number(info.face_count).toLocaleString()} tris</span>` +
    `<span>${Number(info.area_mm2).toFixed(1)} mm&sup2;</span>`;

  el.inspectorScores.innerHTML = '';
  const scoreMap = info.scores || {};
  state.rack.forEach((slot, idx) => {
    const rawScore = Number(scoreMap[String(idx)] ?? 0);
    const pct = Math.max(0, Math.min(100, Math.round(rawScore * 100)));
    const row = document.createElement('button');
    row.type = 'button';
    row.className = 'score-row' + (info.assigned_slot === idx ? ' assigned' : '');

    const dot = document.createElement('span');
    dot.className = 'score-dot';
    dot.style.background = slot.color_hex;

    const barWrap = document.createElement('div');
    barWrap.className = 'score-bar-wrap';
    const label = document.createElement('span');
    label.textContent = `${amsLabel(idx)} ${slot.name}` + (slot.prompt ? ` (${slot.prompt})` : '');
    const track = document.createElement('div');
    track.className = 'score-bar-track';
    const fill = document.createElement('div');
    fill.className = 'score-bar-fill';
    fill.style.width = `${pct}%`;
    track.appendChild(fill);
    barWrap.append(label, track);

    const scoreTxt = document.createElement('span');
    scoreTxt.style.fontFamily = 'var(--font-mono)';
    scoreTxt.style.textAlign = 'right';
    scoreTxt.textContent = info.scores ? `${pct}%` : 'Assign';

    row.append(dot, barWrap, scoreTxt);
    row.addEventListener('click', () => reassignRegion(info.region_id, info.face_index, idx));
    el.inspectorScores.appendChild(row);
  });
}

async function reassignRegion(regionId, faceIndex, slotIndex) {
  if (!state.sessionId) return;
  const payload = regionId >= 0
    ? { region_id: regionId, slot: slotIndex }
    : { face_indices: [faceIndex], slot: slotIndex };

  const res = await fetch(`/api/session/${state.sessionId}/override`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) return;
  const data = await res.json();
  state.hasPainted = true;
  el.sliderPurge.disabled = false;
  el.btnResetRaw.disabled = false;
  updatePurgeHud(data.swap_summary);
  await fetchFaceSlots(state.sessionId);
  await inspectHitFace(faceIndex);
}

function paintBrushAtHit(hit) {
  if (!hit || !state.triCentroids || !state.faceSlots) return;
  const localPt = modelGroup.worldToLocal(hit.point.clone());
  const pctRadius = parseFloat(el.sliderBrushRadius.value) || 5;
  const radius = (pctRadius / 100) * state.meshRadius * 0.45;
  const r2 = radius * radius;

  const centroids = state.triCentroids;
  const slots = state.faceSlots;
  const colorAttr = solidMesh.geometry.getAttribute('color');
  const arr = colorAttr.array;
  const rgb = hexToRgbLinear(state.rack[state.brushSlot]?.color_hex || '#FFFFFF');

  const lx = localPt.x, ly = localPt.y, lz = localPt.z;
  let changed = false;

  for (let f = 0; f < state.nFaces; f++) {
    const c = f * 3;
    const dx = centroids[c] - lx;
    const dy = centroids[c + 1] - ly;
    const dz = centroids[c + 2] - lz;
    if (dx * dx + dy * dy + dz * dz <= r2) {
      if (slots[f] !== state.brushSlot) {
        slots[f] = state.brushSlot;
        const base = f * 9;
        arr[base] = rgb[0]; arr[base + 1] = rgb[1]; arr[base + 2] = rgb[2];
        arr[base + 3] = rgb[0]; arr[base + 4] = rgb[1]; arr[base + 5] = rgb[2];
        arr[base + 6] = rgb[0]; arr[base + 7] = rgb[1]; arr[base + 8] = rgb[2];
        changed = true;
      }
      state.pendingBrushFaces.add(f);
    }
  }
  if (changed) colorAttr.needsUpdate = true;
}

async function flushBrushStroke() {
  if (!state.sessionId || state.pendingBrushFaces.size === 0) return;
  const faces = Array.from(state.pendingBrushFaces);
  state.pendingBrushFaces.clear();
  const res = await fetch(`/api/session/${state.sessionId}/override`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ face_indices: faces, slot: state.brushSlot }),
  });
  if (res.ok) {
    const data = await res.json();
    state.hasPainted = true;
    el.sliderPurge.disabled = false;
    el.btnResetRaw.disabled = false;
    updatePurgeHud(data.swap_summary);
  }
}

let pointerDownPos = { x: 0, y: 0 };
renderer.domElement.addEventListener('pointerdown', (e) => {
  pointerDownPos = { x: e.clientX, y: e.clientY };
  if (state.mode === 'brush' && e.button === 0 && solidMesh) {
    const hit = raycastMesh(e.clientX, e.clientY);
    if (hit) {
      controls.enabled = false;
      state.isBrushing = true;
      paintBrushAtHit(hit);
    }
  }
});

renderer.domElement.addEventListener('pointermove', (e) => {
  if (state.isBrushing && state.mode === 'brush') {
    const hit = raycastMesh(e.clientX, e.clientY);
    if (hit) paintBrushAtHit(hit);
  }
});

window.addEventListener('pointerup', async (e) => {
  if (state.isBrushing) {
    state.isBrushing = false;
    controls.enabled = true;
    await flushBrushStroke();
    return;
  }
  if (state.mode === 'inspect' && e.button === 0 && e.target === renderer.domElement) {
    const moved = Math.hypot(e.clientX - pointerDownPos.x, e.clientY - pointerDownPos.y);
    if (moved < 5) {
      const hit = raycastMesh(e.clientX, e.clientY);
      if (hit && hit.faceIndex != null) {
        await inspectHitFace(hit.faceIndex);
      }
    }
  }
});

// Rack presets
async function refreshRackPresets() {
  try {
    const res = await fetch('/api/racks');
    const data = await res.json();
    el.selectRackPreset.innerHTML = '<option value="">Saved rack presets...</option>';
    for (const item of data.racks || []) {
      const opt = document.createElement('option');
      opt.value = item.name;
      opt.textContent = `${item.name} (${item.slot_count} spools)`;
      el.selectRackPreset.appendChild(opt);
    }
  } catch (err) {
    console.warn('Failed to fetch saved racks:', err);
  }
}

// Wire DOM events
el.dropzone.addEventListener('click', () => el.meshFileInput.click());
el.dropzone.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    el.meshFileInput.click();
  }
});
el.dropzone.addEventListener('dragover', (e) => {
  e.preventDefault();
  el.dropzone.classList.add('drag-over');
});
el.dropzone.addEventListener('dragleave', () => el.dropzone.classList.remove('drag-over'));
el.dropzone.addEventListener('drop', (e) => {
  e.preventDefault();
  el.dropzone.classList.remove('drag-over');
  const file = e.dataTransfer?.files?.[0];
  if (file) loadMeshFile(file);
});
el.meshFileInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (file) loadMeshFile(file);
});
el.projectFileInput.addEventListener('change', (e) => {
  const file = e.target.files?.[0];
  if (file) loadMeshFile(file);
});

document.querySelectorAll('.rack-size-btn').forEach((btn) => {
  btn.addEventListener('click', () => setRackSize(Number(btn.dataset.slots)));
});
el.btnAddSpool.addEventListener('click', () => setRackSize(state.rack.length + 1));
el.btnRemSpool.addEventListener('click', () => setRackSize(state.rack.length - 1));

el.btnSaveRack.addEventListener('click', async () => {
  const name = window.prompt('Rack preset name:', `Custom ${state.rack.length}-Spool`);
  if (!name || !name.trim()) return;
  await fetch('/api/racks', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: name.trim(), slots: state.rack }),
  });
  await refreshRackPresets();
  el.selectRackPreset.value = name.trim();
});

el.btnLoadRack.addEventListener('click', async () => {
  const name = el.selectRackPreset.value;
  if (!name) return;
  const res = await fetch('/api/racks');
  const data = await res.json();
  const found = (data.racks || []).find((r) => r.name === name);
  if (found && found.slots) {
    state.rack = found.slots;
    renderRack();
    recolorMeshFromSlots();
    syncRackToServer();
  }
});

el.btnAutoPaint.addEventListener('click', runAutoPaint);
el.sliderPurge.addEventListener('input', () => {
  el.outPurge.textContent = `${el.sliderPurge.value}%`;
  scheduleOptimize();
});
el.selectLayerHeight.addEventListener('change', scheduleOptimize);
el.inputMinFaces.addEventListener('change', scheduleOptimize);
el.btnResetRaw.addEventListener('click', () => runOptimizeNow(true));

el.btnModeInspect.addEventListener('click', () => {
  state.mode = 'inspect';
  el.btnModeInspect.classList.add('btn-active');
  el.btnModeBrush.classList.remove('btn-active');
  el.brushBar.hidden = true;
  renderRack();
});
el.btnModeBrush.addEventListener('click', () => {
  state.mode = 'brush';
  el.btnModeBrush.classList.add('btn-active');
  el.btnModeInspect.classList.remove('btn-active');
  el.brushBar.hidden = false;
  renderRack();
});

el.btnToggleWire.addEventListener('click', () => {
  state.wireframe = !state.wireframe;
  el.btnToggleWire.classList.toggle('btn-active', state.wireframe);
  if (wireMesh) wireMesh.visible = state.wireframe;
});
el.btnToggleTurntable.addEventListener('click', () => {
  state.turntable = !state.turntable;
  el.btnToggleTurntable.classList.toggle('btn-active', state.turntable);
});
el.btnResetCam.addEventListener('click', () => resetCameraView());
el.btnCloseInspector.addEventListener('click', () => {
  el.inspectorCard.hidden = true;
});

el.btnExport3mf.addEventListener('click', () => {
  if (!state.sessionId) return;
  window.location.href = `/api/session/${state.sessionId}/export.3mf`;
});
el.btnSaveProject.addEventListener('click', () => {
  if (!state.sessionId) return;
  window.location.href = `/api/session/${state.sessionId}/project.amspaint`;
});

// Boot initialization
async function init() {
  try {
    const [healthRes, presetsRes, samplesRes] = await Promise.all([
      fetch('/api/health'),
      fetch('/api/presets?slots=4'),
      fetch('/api/samples'),
    ]);

    const health = await healthRes.json();
    if (health.cuda_available) {
      el.gpuPill.textContent = `GPU: ${health.gpu_name}`;
      el.gpuPill.className = 'pill pill-ok';
    } else {
      el.gpuPill.textContent = 'CPU Mode (No CUDA)';
      el.gpuPill.className = 'pill pill-warn';
    }
    const slicers = health.slicers || [];
    if (slicers.length > 0) {
      el.slicerPill.textContent = `Slicer: ${slicers[0].name}`;
      el.slicerPill.className = 'pill pill-ok';
    } else {
      el.slicerPill.textContent = 'Export ready (.3mf)';
    }

    const presetsData = await presetsRes.json();
    state.presets = presetsData.presets || [];
    state.presetsBySeries = presetsData.by_series || {};
    state.rack = presetsData.default_rack?.slots || [];
    renderRack();

    const samplesData = await samplesRes.json();
    el.sampleButtons.innerHTML = '';
    for (const sample of samplesData.samples || []) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'btn btn-sm';
      btn.textContent = sample.label;
      btn.addEventListener('click', () => loadSample(sample.name));
      el.sampleButtons.appendChild(btn);
    }

    await refreshRackPresets();

    const params = new URLSearchParams(window.location.search);
    const autoSession = params.get('session');
    const autoSample = params.get('sample');
    if (autoSession) {
      const sRes = await fetch(`/api/session/${encodeURIComponent(autoSession)}/state`);
      if (sRes.ok) {
        const sData = await sRes.json();
        applySessionState(sData);
        await fetchGeometryAndLoad(sData.session_id);
      }
    } else if (autoSample) {
      await loadSample(autoSample);
    }
  } catch (err) {
    showError(`Studio initialization failed: ${err.message}`);
  }
}

init();
