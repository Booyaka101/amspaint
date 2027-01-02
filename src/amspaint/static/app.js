import * as THREE from 'three';
import { OrbitControls } from '/static/vendor/OrbitControls.js';

// ------------------------------------------------------------------
// Studio State
// ------------------------------------------------------------------

const MAX_UNDO = 25;

const state = {
  sessionId: null,
  presets: [],
  presetsBySeries: {},
  samples: [],
  rack: [],
  brushSlot: 0,
  tool: 'select', // 'select' | 'fill' | 'brush' | 'height'
  brushRadius: 5.0,
  fillAngleDeg: 30,
  fillSameColor: false,
  numViews: 16,
  hasTexture: false,
  colorSourceKind: 'none',
  paintMode: 'ai', // 'ai' | 'texture'
  subdivideEdges: true,
  matcherBackend: 'auto',
  lifterBackend: 'auto',
  availableLifters: { sam2: true, partfield: false, p3sam: false },
  autoSymmetry: true,
  flushMultiplier: 1.0,
  flushMetric: 'ciede2000',
  flushIsOverride: false,
  regions: [],
  objectName: '',
  painterBackend: '',
  symmetryScore: 0,
  canRecolorize: false,
  vlmReady: false,
  cudaAvailable: false,
  wireframe: false,
  turntable: false,
  showPlate: true,
  hasPainted: false,
  meshMeta: null,
  // Mesh geometry buffers (Z-up mm)
  nFaces: 0,
  triPositions: null, // Float32Array(9 * F)
  triCentroids: null, // Float32Array(3 * F)
  triNormals: null, // Float32Array(3 * F)
  faceSlots: null, // Int32Array(F)
  faceRegions: null, // Int32Array(F)
  boundsMin: [0, 0, 0],
  boundsMax: [60, 31, 48],
  meshRadius: 45,
  // Undo / Redo
  undoStack: [],
  redoStack: [],
  // Brush interaction
  isBrushing: false,
  brushChangedFaces: new Set(),
  // Swap & Layer Clip
  shadingMode: 'filaments', // 'filaments' | 'regions' | 'heatmap'
  hoverRegionId: -1,
  selectedRegionId: -1,
  lastSwapSummary: null,
  clipZMm: Infinity,
  optimizeTimer: null,
  flushTimer: null,
  activeJobSource: null,
};

// ------------------------------------------------------------------
// DOM Elements
// ------------------------------------------------------------------

const el = {
  meshFileInput: document.getElementById('mesh-file-input'),
  btnOpenMesh: document.getElementById('btn-open-mesh'),
  sampleSelect: document.getElementById('sample-select'),
  projectFileInput: document.getElementById('project-file-input'),
  btnLoadProject: document.getElementById('btn-load-project'),
  btnSaveProject: document.getElementById('btn-save-project'),
  btnExport3mf: document.getElementById('btn-export-3mf'),
  btnShortcuts: document.getElementById('btn-shortcuts'),
  btnCloseShortcuts: document.getElementById('btn-close-shortcuts'),
  shortcutsPopover: document.getElementById('shortcuts-popover'),
  btnThemeToggle: document.getElementById('btn-theme-toggle'),
  iconSun: document.getElementById('icon-sun'),
  iconMoon: document.getElementById('icon-moon'),
  autoPaintSection: document.getElementById('auto-paint-section'),
  meshBadge: document.getElementById('mesh-badge'),
  metaFaces: document.getElementById('meta-faces'),
  metaDims: document.getElementById('meta-dims'),
  metaWt: document.getElementById('meta-wt'),
  metaColorSrc: document.getElementById('meta-color-src'),
  ledgerBays: document.getElementById('ledger-bays'),
  ledgerSwaps: document.getElementById('ledger-swaps'),
  ledgerPurge: document.getElementById('ledger-purge'),
  ledgerSaved: document.getElementById('ledger-saved'),
  viewportArea: document.getElementById('viewport-area'),
  canvas: document.getElementById('viewport-canvas'),
  dragOverlay: document.getElementById('drag-overlay'),
  dockToolButtons: document.querySelectorAll('.dock-btn[data-tool]'),
  toolContexts: document.querySelectorAll('.tool-ctx[data-for]'),
  quickPalette: document.getElementById('quick-palette'),
  fillAngle: document.getElementById('fill-angle'),
  fillAngleVal: document.getElementById('fill-angle-val'),
  fillSameColor: document.getElementById('fill-same-color'),
  brushRadius: document.getElementById('brush-radius'),
  brushRadiusVal: document.getElementById('brush-radius-val'),
  heightZMin: document.getElementById('height-z-min'),
  heightZMax: document.getElementById('height-z-max'),
  btnApplyHeight: document.getElementById('btn-apply-height'),
  btnUndo: document.getElementById('btn-undo'),
  btnRedo: document.getElementById('btn-redo'),
  btnWireframe: document.getElementById('btn-wireframe'),
  btnTurntable: document.getElementById('btn-turntable'),
  btnPlate: document.getElementById('btn-plate'),
  btnResetView: document.getElementById('btn-reset-view'),
  clipRange: document.getElementById('clip-layer-range'),
  clipLayerVal: document.getElementById('clip-layer-val'),
  clipMmVal: document.getElementById('clip-mm-val'),
  btnClipReset: document.getElementById('btn-clip-reset'),
  camIso: document.getElementById('cam-iso'),
  camTop: document.getElementById('cam-top'),
  camFront: document.getElementById('cam-front'),
  camSide: document.getElementById('cam-side'),
  shadingBtns: document.querySelectorAll('#shading-mode-bar .seg-btn'),
  spoolCountTag: document.getElementById('spool-count-tag'),
  rackPresetBtns: document.querySelectorAll('.btn-rack-preset'),
  btnAddSpool: document.getElementById('btn-add-spool'),
  btnRemoveSpool: document.getElementById('btn-remove-spool'),
  btnRackPresets: document.getElementById('btn-rack-presets'),
  rackPopover: document.getElementById('rack-popover'),
  rackPresetName: document.getElementById('rack-preset-name'),
  btnSaveRack: document.getElementById('btn-save-rack'),
  rackSavedList: document.getElementById('rack-saved-list'),
  btnAutoSpools: document.getElementById('btn-auto-spools'),
  spoolList: document.getElementById('spool-list'),
  autopaintMeta: document.getElementById('autopaint-meta'),
  paintModeBtns: document.querySelectorAll('#paint-mode-group .seg-btn'),
  btnModeTexture: document.getElementById('btn-mode-texture'),
  aiModeOpts: document.getElementById('ai-mode-opts'),
  textureModeOpts: document.getElementById('texture-mode-opts'),
  chkSubdivideEdges: document.getElementById('chk-subdivide-edges'),
  textureSourceNote: document.getElementById('texture-source-note'),
  viewPresetBtns: document.querySelectorAll('#view-preset-group .seg-btn'),
  painterEngineBtns: document.querySelectorAll('#painter-engine-group .seg-btn'),
  lifterBackendSelect: document.getElementById('lifter-backend-select'),
  chkAutoSymmetry: document.getElementById('chk-auto-symmetry'),
  paintStylePrompt: document.getElementById('paint-style-prompt'),
  btnAutoPaint: document.getElementById('btn-auto-paint'),
  btnRecolorize: document.getElementById('btn-recolorize'),
  paintActionRow: document.querySelector('.paint-action-row'),
  paintProgressWrap: document.getElementById('paint-progress-wrap'),
  paintProgressBar: document.getElementById('paint-progress-bar'),
  paintStatusMsg: document.getElementById('paint-status-msg'),
  optSummaryTag: document.getElementById('opt-summary-tag'),
  kpiSwaps: document.getElementById('kpi-swaps'),
  kpiPurge: document.getElementById('kpi-purge'),
  kpiTime: document.getElementById('kpi-time'),
  swapHistogram: document.getElementById('swap-histogram'),
  histHoverReadout: document.getElementById('hist-hover-readout'),
  sliderPurge: document.getElementById('slider-purge'),
  sliderPurgeVal: document.getElementById('slider-purge-val'),
  sliderLayerHeight: document.getElementById('slider-layer-height'),
  layerHeightVal: document.getElementById('layer-height-val'),
  sliderMinFaces: document.getElementById('slider-min-faces'),
  minFacesVal: document.getElementById('min-faces-val'),
  sliderFlushGrams: document.getElementById('slider-flush-grams'),
  flushGramsVal: document.getElementById('flush-grams-val'),
  spoolUsageList: document.getElementById('spool-usage-list'),
  btnResetRaw: document.getElementById('btn-reset-raw'),
  flushMatrixSummaryTag: document.getElementById('flush-matrix-summary-tag'),
  flushMultiplierVal: document.getElementById('flush-multiplier-val'),
  sliderFlushMultiplier: document.getElementById('slider-flush-multiplier'),
  flushMetricBtns: document.querySelectorAll('#flush-metric-group .seg-btn'),
  flushAsymmetricReadout: document.getElementById('flush-asymmetric-readout'),
  flushTspSavings: document.getElementById('flush-tsp-savings'),
  btnFlushReset: document.getElementById('btn-flush-reset'),
  flushMatrixGrid: document.getElementById('flush-matrix-grid'),
  detectedObjectBanner: document.getElementById('detected-object-banner'),
  partsList: document.getElementById('parts-list'),
  regionSummaryTag: document.getElementById('region-summary-tag'),
  regionInfo: document.getElementById('region-info'),
  regionRecolorStrip: document.getElementById('region-recolor-strip'),
  siglipBars: document.getElementById('siglip-bars'),
  gpuDot: document.getElementById('gpu-dot'),
  gpuStatusText: document.getElementById('gpu-status-text'),
  slicerStatusText: document.getElementById('slicer-status-text'),
  statusHint: document.getElementById('status-hint'),
  statusSwapLine: document.getElementById('status-swap-line'),
  toastContainer: document.getElementById('toast-container'),
};

// ------------------------------------------------------------------
// Helpers: Range Progress CSS, Colors, Toasts
// ------------------------------------------------------------------

function syncRangeProgress(input) {
  if (!input) return;
  const min = parseFloat(input.min || '0');
  const max = parseFloat(input.max || '100');
  const val = parseFloat(input.value || '0');
  const pct = max > min ? Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100)) : 0;
  input.style.setProperty('--control-progress', `${pct.toFixed(1)}%`);
}

function syncAllRanges() {
  document.querySelectorAll('input[type="range"]').forEach(syncRangeProgress);
}

function showToast(message, isError = false) {
  const node = document.createElement('div');
  node.className = `toast${isError ? ' error' : ''}`;
  node.textContent = message;
  el.toastContainer.appendChild(node);
  setTimeout(() => node.remove(), isError ? 5200 : 3200);
}

function setStatusHint(text) {
  el.statusHint.textContent = text;
}

function escapeHtml(str) {
  return String(str ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function safeHexColor(hex, fallback = '#888888') {
  const s = String(hex ?? '').trim();
  return /^#[0-9a-fA-F]{3,8}$/.test(s) ? s : fallback;
}

function updateAutopaintMeta() {
  if (!el.autopaintMeta) return;
  if (state.paintMode === 'texture') {
    el.autopaintMeta.textContent = 'CPU · Texture';
    return;
  }
  if (state.matcherBackend === 'siglip') {
    el.autopaintMeta.textContent = state.cudaAvailable ? 'SigLIP GPU' : 'SigLIP CPU';
    return;
  }
  el.autopaintMeta.textContent = state.vlmReady
    ? 'Qwen3-VL'
    : (state.cudaAvailable ? 'SigLIP GPU' : 'CPU');
}

function syncRecolorizeButton(forceDisabled = false) {
  if (!el.btnRecolorize) return;
  const aiMode = state.paintMode === 'ai';
  el.btnRecolorize.hidden = !aiMode;
  el.btnRecolorize.disabled = forceDisabled || !aiMode || !state.canRecolorize;
  if (el.paintActionRow) {
    el.paintActionRow.classList.toggle('single', !aiMode);
  }
}

function amsBayLabel(slotIdx) {
  const unit = String.fromCharCode(65 + Math.floor(slotIdx / 4));
  const bay = (slotIdx % 4) + 1;
  return `${unit}${bay}`;
}

function hexToRgbFloat(hex) {
  const m = /^#?([0-9a-f]{6})$/i.exec((hex || '').trim());
  if (!m) return [0.75, 0.77, 0.8];
  const n = parseInt(m[1], 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

function formatDuration(sec) {
  const s = Math.max(0, Math.round(sec || 0));
  if (s < 60) return `${s}s`;
  const m = Math.floor(s / 60);
  const rem = s % 60;
  if (m < 60) return `${m}m ${rem}s`;
  const h = Math.floor(m / 60);
  return `${h}h ${m % 60}m`;
}

// ------------------------------------------------------------------
// Theme Sync (booyaka:theme + same-origin postMessage + 3D backdrop)
// ------------------------------------------------------------------

function readStorage(key) {
  try {
    return window.localStorage.getItem(key);
  } catch {
    return null;
  }
}

function writeStorage(key, val) {
  try {
    window.localStorage.setItem(key, val);
  } catch {
    /* ignore */
  }
}

function currentTheme() {
  const explicit = document.documentElement.dataset.theme;
  if (explicit === 'dark' || explicit === 'light') return explicit;
  return window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
}

function cssVar(name, fallback) {
  const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  return v || fallback;
}

function broadcastTheme(theme) {
  document.querySelectorAll('iframe').forEach((frame) => {
    if (frame.contentWindow) {
      try {
        frame.contentWindow.postMessage({ type: 'booyaka:theme', theme }, window.location.origin);
      } catch {
        /* ignore */
      }
    }
  });
  if (window.parent && window.parent !== window) {
    try {
      window.parent.postMessage({ type: 'booyaka:theme', theme }, window.location.origin);
    } catch {
      /* ignore */
    }
  }
}

function syncThemeUI() {
  const dark = currentTheme() === 'dark';
  if (el.iconSun) el.iconSun.classList.toggle('hidden', !dark);
  if (el.iconMoon) el.iconMoon.classList.toggle('hidden', dark);
  if (el.btnThemeToggle) {
    el.btnThemeToggle.title = dark ? 'Switch to Pure Paper (light)' : 'Switch to Crisp Obsidian (dark)';
  }
}

function applyTheme(theme, { persist = true, broadcast = true } = {}) {
  if (theme !== 'dark' && theme !== 'light') return;
  document.documentElement.dataset.theme = theme;
  if (persist) writeStorage('booyaka:theme', theme);
  syncThemeUI();
  applySceneTheme();
  if (state.lastSwapSummary) {
    renderSwapHistogram(state.lastSwapSummary);
  }
  if (broadcast) broadcastTheme(theme);
}

// ------------------------------------------------------------------
// Three.js Z-Up Studio Viewport (PEI Plate + Softbox IBL + PLA Shading)
// ------------------------------------------------------------------

let renderer;
let scene;
let hemiLight;
let camera;
let controls;
let meshGroup;
let mainMesh = null;
let wireMesh = null;
let plateGroup;
let cursorRing;
let heightBandGroup;
let clipPlane;
const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
const zUnit = new THREE.Vector3(0, 0, 1);
const _tmpNormal = new THREE.Vector3();
const _tmpPos = new THREE.Vector3();

function applySceneTheme() {
  if (!scene) return;
  const dark = currentTheme() === 'dark';
  const accentHex = dark ? 0xf06a43 : 0xd94e2a;
  const accentHoverHex = dark ? 0xf5805d : 0xc2411f;
  scene.background = new THREE.Color(dark ? 0x111113 : 0xebebee);
  if (hemiLight) {
    hemiLight.groundColor.setHex(dark ? 0x242427 : 0x45454a);
  }
  if (cursorRing && cursorRing.material) {
    cursorRing.material.color.setHex(accentHex);
  }
  if (heightBandGroup && heightBandGroup.userData) {
    const { bot, box } = heightBandGroup.userData;
    if (bot && bot.material) bot.material.color.setHex(accentHex);
    if (box && box.material) box.material.color.setHex(accentHoverHex);
  }
}

function createStudioEnvironment(webglRenderer) {
  const pmrem = new THREE.PMREMGenerator(webglRenderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(0x1f1f23);

  const addPanel = (color, intensity, pos, scale) => {
    const geom = new THREE.PlaneGeometry(1, 1);
    const mat = new THREE.MeshBasicMaterial({
      color: new THREE.Color(color).multiplyScalar(intensity),
      side: THREE.DoubleSide,
    });
    const m = new THREE.Mesh(geom, mat);
    m.position.set(pos[0], pos[1], pos[2]);
    m.lookAt(0, 0, 0);
    m.scale.set(scale[0], scale[1], 1);
    envScene.add(m);
  };

  addPanel(0xffffff, 2.4, [0, 0, 14], [18, 18]);
  addPanel(0xf0f0f2, 1.4, [-14, -8, 6], [12, 10]);
  addPanel(0xfff5ec, 1.25, [14, 10, 5], [12, 10]);
  addPanel(0x525256, 0.8, [0, 16, 2], [20, 8]);

  const rt = pmrem.fromScene(envScene, 0.04);
  pmrem.dispose();
  return rt.texture;
}

function buildBambuPeiPlateGroup() {
  const group = new THREE.Group();
  const sizePx = 1024;
  const cvs = document.createElement('canvas');
  cvs.width = sizePx;
  cvs.height = sizePx;
  const ctx = cvs.getContext('2d');

  // Neutral matte graphite textured PEI base
  ctx.fillStyle = '#222225';
  ctx.fillRect(0, 0, sizePx, sizePx);

  // Subtle deterministic PEI powder grain
  let seed = 1337;
  const nextRand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  for (let i = 0; i < 9000; i += 1) {
    const x = nextRand() * sizePx;
    const y = nextRand() * sizePx;
    const lum = nextRand() > 0.5 ? 'rgba(255,255,255,0.028)' : 'rgba(0,0,0,0.06)';
    ctx.fillStyle = lum;
    ctx.fillRect(x, y, 2, 2);
  }

  const mmToPx = sizePx / 256.0;
  // 10mm minor grid
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.045)';
  ctx.lineWidth = 1;
  for (let mm = 0; mm <= 256; mm += 10) {
    const p = Math.round(mm * mmToPx) + 0.5;
    ctx.beginPath();
    ctx.moveTo(p, 0);
    ctx.lineTo(p, sizePx);
    ctx.moveTo(0, p);
    ctx.lineTo(sizePx, p);
    ctx.stroke();
  }

  // 50mm major grid centered around (128, 128)
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.11)';
  ctx.lineWidth = 1.5;
  for (let offset = -100; offset <= 100; offset += 50) {
    const p = Math.round((128 + offset) * mmToPx) + 0.5;
    ctx.beginPath();
    ctx.moveTo(p, 0);
    ctx.lineTo(p, sizePx);
    ctx.moveTo(0, p);
    ctx.lineTo(sizePx, p);
    ctx.stroke();
  }

  // Center axis crosshairs
  const c = sizePx * 0.5;
  ctx.strokeStyle = 'rgba(240, 106, 67, 0.55)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(c - 32, c);
  ctx.lineTo(c + 32, c);
  ctx.moveTo(c, c - 32);
  ctx.lineTo(c, c + 32);
  ctx.stroke();

  // Outer calibration border + Bambu PEI bed label
  ctx.strokeStyle = 'rgba(255, 255, 255, 0.22)';
  ctx.lineWidth = 3;
  ctx.strokeRect(4, 4, sizePx - 8, sizePx - 8);

  ctx.fillStyle = 'rgba(244, 244, 246, 0.36)';
  ctx.font = '600 22px monospace';
  ctx.fillText('256 x 256 mm  PEI', 22, sizePx - 24);
  ctx.fillStyle = 'rgba(248, 113, 113, 0.78)';
  ctx.fillText('X+', 26, sizePx - 56);
  ctx.fillStyle = 'rgba(52, 211, 153, 0.78)';
  ctx.fillText('Y+', 64, sizePx - 56);

  const tex = new THREE.CanvasTexture(cvs);
  tex.anisotropy = 8;
  tex.colorSpace = THREE.SRGBColorSpace;

  const bedMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(256, 256),
    new THREE.MeshStandardMaterial({
      map: tex,
      roughness: 0.78,
      metalness: 0.12,
    })
  );
  bedMesh.receiveShadow = true;
  group.add(bedMesh);

  // Thin metallic bezel beneath the PEI plate
  const frame = new THREE.Mesh(
    new THREE.BoxGeometry(260, 260, 1.6),
    new THREE.MeshStandardMaterial({
      color: 0x161618,
      roughness: 0.55,
      metalness: 0.45,
    })
  );
  frame.position.z = -0.95;
  group.add(frame);

  return group;
}

function setupStudioScene() {
  renderer = new THREE.WebGLRenderer({ canvas: el.canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.06;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.localClippingEnabled = true;

  scene = new THREE.Scene();
  scene.background = new THREE.Color(currentTheme() === 'dark' ? 0x111113 : 0xebebee);
  scene.environment = createStudioEnvironment(renderer);

  camera = new THREE.PerspectiveCamera(38, 1, 0.2, 4000);
  camera.up.set(0, 0, 1); // True CAD Z-up coordinate system
  camera.position.set(92, -108, 72);

  controls = new OrbitControls(camera, el.canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 8;
  controls.maxDistance = 900;

  // Neutral calibrated 3-point + hemisphere studio rig
  hemiLight = new THREE.HemisphereLight(0xf6f6f7, 0x242427, 0.45);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.25);
  keyLight.position.set(110, -130, 175);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  keyLight.shadow.camera.near = 20;
  keyLight.shadow.camera.far = 500;
  keyLight.shadow.camera.left = -95;
  keyLight.shadow.camera.right = 95;
  keyLight.shadow.camera.top = 95;
  keyLight.shadow.camera.bottom = -95;
  keyLight.shadow.bias = -0.0008;
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(0xededf0, 0.55);
  rimLight.position.set(-120, 130, 95);
  scene.add(rimLight);

  const fillLight = new THREE.DirectionalLight(0xfcf8f2, 0.36);
  fillLight.position.set(95, 110, -40);
  scene.add(fillLight);

  clipPlane = new THREE.Plane(new THREE.Vector3(0, 0, -1), 10000);

  plateGroup = buildBambuPeiPlateGroup();
  scene.add(plateGroup);

  meshGroup = new THREE.Group();
  scene.add(meshGroup);

  // 3D surface cursor ring for Brush & Smart Fill
  const ringGeom = new THREE.RingGeometry(0.86, 1.0, 48);
  const ringMat = new THREE.MeshBasicMaterial({
    color: currentTheme() === 'dark' ? 0xf06a43 : 0xd94e2a,
    side: THREE.DoubleSide,
    depthTest: true,
    transparent: true,
    opacity: 0.92,
  });
  cursorRing = new THREE.Mesh(ringGeom, ringMat);
  cursorRing.visible = false;
  scene.add(cursorRing);

  // Height-range visual band helper
  heightBandGroup = buildHeightBandHelper();
  heightBandGroup.visible = false;
  scene.add(heightBandGroup);

  applySceneTheme();

  const onResize = () => {
    const rect = el.viewportArea.getBoundingClientRect();
    const w = Math.max(1, Math.floor(rect.width));
    const h = Math.max(1, Math.floor(rect.height));
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);
  };
  new ResizeObserver(onResize).observe(el.viewportArea);
  onResize();

  const tick = () => {
    requestAnimationFrame(tick);
    if (state.turntable && mainMesh && !state.isBrushing) {
      controls.autoRotate = true;
      controls.autoRotateSpeed = 1.6;
    } else {
      controls.autoRotate = false;
    }
    controls.update();
    renderer.render(scene, camera);
  };
  tick();
}

function buildHeightBandHelper() {
  const dark = currentTheme() === 'dark';
  const grp = new THREE.Group();
  const planeGeom = new THREE.PlaneGeometry(1, 1);
  const mat = new THREE.MeshBasicMaterial({
    color: dark ? 0xf06a43 : 0xd94e2a,
    transparent: true,
    opacity: 0.16,
    side: THREE.DoubleSide,
    depthWrite: false,
  });
  const bot = new THREE.Mesh(planeGeom, mat);
  const top = new THREE.Mesh(planeGeom, mat);
  const box = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(1, 1, 1)),
    new THREE.LineBasicMaterial({ color: dark ? 0xf5805d : 0xc2411f, transparent: true, opacity: 0.72 })
  );
  grp.userData = { bot, top, box };
  grp.add(bot, top, box);
  return grp;
}

function updateHeightBandVisual() {
  if (!heightBandGroup) return;
  if (state.tool !== 'height' || !mainMesh) {
    heightBandGroup.visible = false;
    return;
  }
  const zFloor = state.boundsMin[2];
  const zSpan = Math.max(1, state.boundsMax[2] - zFloor);
  const lo = Math.max(0, Math.min(parseFloat(el.heightZMin.value || '0'), zSpan));
  const hi = Math.max(0, Math.min(parseFloat(el.heightZMax.value || '0'), zSpan));
  const z0 = zFloor + Math.min(lo, hi);
  const z1 = zFloor + Math.max(lo, hi);
  const h = Math.max(0.15, z1 - z0);

  const w = Math.max(12, (state.boundsMax[0] - state.boundsMin[0]) * 1.25);
  const d = Math.max(12, (state.boundsMax[1] - state.boundsMin[1]) * 1.25);
  const cx = 0.5 * (state.boundsMin[0] + state.boundsMax[0]);
  const cy = 0.5 * (state.boundsMin[1] + state.boundsMax[1]);

  const { bot, top, box } = heightBandGroup.userData;
  bot.scale.set(w, d, 1);
  bot.position.set(cx, cy, z0);
  top.scale.set(w, d, 1);
  top.position.set(cx, cy, z1);
  box.scale.set(w, d, h);
  box.position.set(cx, cy, 0.5 * (z0 + z1));
  heightBandGroup.visible = true;
}

// Fast spatial-hashed crease-aware smooth normals for silky PLA look without blurring sharp CAD corners
function computeCreaseSmoothNormals(triPositions, triNormals, angleDeg = 42.0) {
  const nVerts = triPositions.length / 3;
  const outNormals = new Float32Array(triPositions.length);
  const cosLimit = Math.cos((angleDeg * Math.PI) / 180.0);

  // Quantize vertex coordinates (0.0005 mm grid) into spatial map -> list of face indices
  const buckets = new Map();
  const invStep = 2000.0;
  for (let v = 0; v < nVerts; v += 1) {
    const qx = Math.round(triPositions[v * 3] * invStep);
    const qy = Math.round(triPositions[v * 3 + 1] * invStep);
    const qz = Math.round(triPositions[v * 3 + 2] * invStep);
    const key = `${qx},${qy},${qz}`;
    let list = buckets.get(key);
    if (!list) {
      list = [v];
      buckets.set(key, list);
    } else {
      list.push(v);
    }
  }

  for (let v = 0; v < nVerts; v += 1) {
    const f = (v / 3) | 0;
    const fnx = triNormals[f * 3];
    const fny = triNormals[f * 3 + 1];
    const fnz = triNormals[f * 3 + 2];
    const qx = Math.round(triPositions[v * 3] * invStep);
    const qy = Math.round(triPositions[v * 3 + 1] * invStep);
    const qz = Math.round(triPositions[v * 3 + 2] * invStep);
    const list = buckets.get(`${qx},${qy},${qz}`);

    let sx = 0;
    let sy = 0;
    let sz = 0;
    if (list && list.length > 1) {
      for (let i = 0; i < list.length; i += 1) {
        const ov = list[i];
        const of = (ov / 3) | 0;
        const onx = triNormals[of * 3];
        const ony = triNormals[of * 3 + 1];
        const onz = triNormals[of * 3 + 2];
        if (fnx * onx + fny * ony + fnz * onz >= cosLimit) {
          sx += onx;
          sy += ony;
          sz += onz;
        }
      }
    } else {
      sx = fnx;
      sy = fny;
      sz = fnz;
    }

    const len = Math.hypot(sx, sy, sz) || 1.0;
    outNormals[v * 3] = sx / len;
    outNormals[v * 3 + 1] = sy / len;
    outNormals[v * 3 + 2] = sz / len;
  }
  return outNormals;
}

function buildGeometryFromBinary(buf, { preserveCamera = false } = {}) {
  const hdr = new Int32Array(buf, 0, 4);
  const nVerts = hdr[0];
  const nFaces = hdr[1];

  const vBytes = nVerts * 12;
  const fBytes = nFaces * 12;
  const sBytes = nFaces * 4;

  const verts = new Float32Array(buf, 16, nVerts * 3);
  const faces = new Uint32Array(buf, 16 + vBytes, nFaces * 3);
  const slots = new Int32Array(buf, 16 + vBytes + fBytes, nFaces);
  const regions = new Int32Array(buf, 16 + vBytes + fBytes + sBytes, nFaces);

  const triPositions = new Float32Array(nFaces * 9);
  const triCentroids = new Float32Array(nFaces * 3);
  const triNormals = new Float32Array(nFaces * 3);
  const triColors = new Float32Array(nFaces * 9);

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let f = 0; f < nFaces; f += 1) {
    const i0 = faces[f * 3];
    const i1 = faces[f * 3 + 1];
    const i2 = faces[f * 3 + 2];

    const x0 = verts[i0 * 3];
    const y0 = verts[i0 * 3 + 1];
    const z0 = verts[i0 * 3 + 2];
    const x1 = verts[i1 * 3];
    const y1 = verts[i1 * 3 + 1];
    const z1 = verts[i1 * 3 + 2];
    const x2 = verts[i2 * 3];
    const y2 = verts[i2 * 3 + 1];
    const z2 = verts[i2 * 3 + 2];

    const p = f * 9;
    triPositions[p] = x0;
    triPositions[p + 1] = y0;
    triPositions[p + 2] = z0;
    triPositions[p + 3] = x1;
    triPositions[p + 4] = y1;
    triPositions[p + 5] = z1;
    triPositions[p + 6] = x2;
    triPositions[p + 7] = y2;
    triPositions[p + 8] = z2;

    const c = f * 3;
    triCentroids[c] = (x0 + x1 + x2) / 3;
    triCentroids[c + 1] = (y0 + y1 + y2) / 3;
    triCentroids[c + 2] = (z0 + z1 + z2) / 3;

    const ax = x1 - x0;
    const ay = y1 - y0;
    const az = z1 - z0;
    const bx = x2 - x0;
    const by = y2 - y0;
    const bz = z2 - z0;
    const nx = ay * bz - az * by;
    const ny = az * bx - ax * bz;
    const nz = ax * by - ay * bx;
    const nLen = Math.hypot(nx, ny, nz) || 1.0;
    triNormals[c] = nx / nLen;
    triNormals[c + 1] = ny / nLen;
    triNormals[c + 2] = nz / nLen;

    minX = Math.min(minX, x0, x1, x2);
    minY = Math.min(minY, y0, y1, y2);
    minZ = Math.min(minZ, z0, z1, z2);
    maxX = Math.max(maxX, x0, x1, x2);
    maxY = Math.max(maxY, y0, y1, y2);
    maxZ = Math.max(maxZ, z0, z1, z2);
  }

  state.nFaces = nFaces;
  state.triPositions = triPositions;
  state.triCentroids = triCentroids;
  state.triNormals = triNormals;
  state.faceSlots = new Int32Array(slots);
  state.faceRegions = new Int32Array(regions);
  state.boundsMin = [minX, minY, minZ];
  state.boundsMax = [maxX, maxY, maxZ];
  state.meshRadius = Math.max(
    5,
    0.5 * Math.hypot(maxX - minX, maxY - minY, maxZ - minZ)
  );

  // Dispose old mesh resources cleanly
  while (meshGroup.children.length > 0) {
    const child = meshGroup.children.pop();
    if (child.geometry) child.geometry.dispose();
    if (child.material) child.material.dispose();
  }

  const smoothNormals = computeCreaseSmoothNormals(triPositions, triNormals, 42.0);
  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(triPositions, 3));
  geom.setAttribute('normal', new THREE.BufferAttribute(smoothNormals, 3));
  geom.setAttribute('color', new THREE.BufferAttribute(triColors, 3));
  geom.computeBoundingSphere();

  const mat = new THREE.MeshStandardMaterial({
    vertexColors: true,
    roughness: 0.46,
    metalness: 0.04,
    envMapIntensity: 0.65,
    side: THREE.DoubleSide,
    clippingPlanes: [clipPlane],
    clipShadows: true,
  });

  mainMesh = new THREE.Mesh(geom, mat);
  mainMesh.castShadow = true;
  mainMesh.receiveShadow = true;
  meshGroup.add(mainMesh);

  const wireMat = new THREE.MeshBasicMaterial({
    color: 0xffffff,
    wireframe: true,
    transparent: true,
    opacity: 0.11,
    clippingPlanes: [clipPlane],
  });
  wireMesh = new THREE.Mesh(geom, wireMat);
  wireMesh.visible = state.wireframe;
  meshGroup.add(wireMesh);

  // Seat build plate right at mesh base Z and scale height inputs
  plateGroup.position.set(0, 0, minZ - 0.04);
  el.heightZMin.value = '0.0';
  el.heightZMax.value = Math.min(12, Math.max(2, (maxZ - minZ) * 0.25)).toFixed(1);

  recolorGeometryFaces();
  resetClipToTop();
  if (!preserveCamera) {
    fitCameraView('iso');
  }
  updateHeightBandVisual();
}

const _tmpColor = new THREE.Color();

function categoricalRegionColor(rid) {
  if (rid < 0) return [0.35, 0.37, 0.42];
  const hue = (rid * 0.61803398875) % 1.0;
  const sat = 0.68;
  const lum = 0.56 - 0.08 * (rid % 2);
  _tmpColor.setHSL(hue, sat, lum);
  return [_tmpColor.r, _tmpColor.g, _tmpColor.b];
}

function encodeReferenceImage(file) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    const url = URL.createObjectURL(file);
    img.onload = () => {
      try {
        const size = 384;
        const cvs = document.createElement('canvas');
        cvs.width = size;
        cvs.height = size;
        const ctx = cvs.getContext('2d');
        ctx.fillStyle = '#ffffff';
        ctx.fillRect(0, 0, size, size);
        const scale = Math.min(size / img.width, size / img.height);
        const dw = img.width * scale;
        const dh = img.height * scale;
        ctx.drawImage(img, (size - dw) * 0.5, (size - dh) * 0.5, dw, dh);
        resolve(cvs.toDataURL('image/jpeg', 0.85));
      } catch (err) {
        reject(err);
      } finally {
        URL.revokeObjectURL(url);
      }
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Could not decode reference image'));
    };
    img.src = url;
  });
}

function recolorGeometryFaces() {
  if (!mainMesh || !state.faceSlots) return;
  const colorAttr = mainMesh.geometry.getAttribute('color');
  const arr = colorAttr.array;
  const palette = state.rack.map((s) => hexToRgbFloat(s.color_hex));
  const fallback = [0.76, 0.78, 0.82];
  const regions = state.faceRegions;
  const mode = state.shadingMode;

  const hlTarget =
    state.selectedRegionId >= 0
      ? state.selectedRegionId
      : state.tool === 'select'
        ? state.hoverRegionId
        : -1;
  const hasHighlight = hlTarget >= 0 && regions;

  const regionColCache = new Map();
  const profile = state.lastSwapSummary?.after_stats?.layer_swap_profile || [];
  const profLen = profile.length;
  const zMin = state.boundsMin[2];
  const zSpan = Math.max(1e-4, state.boundsMax[2] - zMin);

  for (let f = 0; f < state.nFaces; f += 1) {
    let r;
    let g;
    let b;

    if (mode === 'regions' && regions) {
      const rid = regions[f];
      let c = regionColCache.get(rid);
      if (!c) {
        c = categoricalRegionColor(rid);
        regionColCache.set(rid, c);
      }
      [r, g, b] = c;
    } else if (mode === 'heatmap' && profLen > 0 && state.triCentroids) {
      const frac = Math.max(0, Math.min(0.9999, (state.triCentroids[f * 3 + 2] - zMin) / zSpan));
      const spoolsAtLayer = profile[Math.floor(frac * profLen)] || 1;
      if (spoolsAtLayer <= 1) {
        r = 0.28; g = 0.32; b = 0.39;
      } else if (spoolsAtLayer === 2) {
        r = 0.88; g = 0.62; b = 0.22;
      } else {
        r = 0.88; g = 0.27; b = 0.24;
      }
    } else {
      const rgb = palette[state.faceSlots[f]] || fallback;
      [r, g, b] = rgb;
    }

    if (hasHighlight) {
      const rid = regions[f];
      if (rid === hlTarget) {
        r = Math.min(1.0, r * 0.78 + 0.05);
        g = Math.min(1.0, g * 0.78 + 0.24);
        b = Math.min(1.0, b * 0.78 + 0.16);
      } else {
        r *= 0.34;
        g *= 0.34;
        b *= 0.34;
      }
    }

    const base = f * 9;
    arr[base] = r;
    arr[base + 1] = g;
    arr[base + 2] = b;
    arr[base + 3] = r;
    arr[base + 4] = g;
    arr[base + 5] = b;
    arr[base + 6] = r;
    arr[base + 7] = g;
    arr[base + 8] = b;
  }
  colorAttr.needsUpdate = true;
}

function fitCameraView(preset = 'iso') {
  if (!mainMesh) return;
  const cx = 0.5 * (state.boundsMin[0] + state.boundsMax[0]);
  const cy = 0.5 * (state.boundsMin[1] + state.boundsMax[1]);
  const cz = 0.5 * (state.boundsMin[2] + state.boundsMax[2]);
  const r = state.meshRadius;
  const dist = Math.max(45, r * 2.55);

  controls.target.set(cx, cy, cz);
  if (preset === 'top') {
    camera.position.set(cx, cy - 0.5, cz + dist * 1.15);
  } else if (preset === 'front') {
    camera.position.set(cx, cy - dist * 1.1, cz + r * 0.2);
  } else if (preset === 'side') {
    camera.position.set(cx + dist * 1.1, cy, cz + r * 0.2);
  } else {
    camera.position.set(cx + dist * 0.72, cy - dist * 0.85, cz + dist * 0.56);
  }
  controls.update();
}

// ------------------------------------------------------------------
// Z-Layer Clipping Scrubber & Live Swap Histogram
// ------------------------------------------------------------------

function resetClipToTop() {
  const lh = parseFloat(el.sliderLayerHeight.value || '0.20');
  const zSpan = Math.max(lh, state.boundsMax[2] - state.boundsMin[2]);
  const totalLayers = Math.max(1, Math.ceil(zSpan / lh));
  el.clipRange.min = '1';
  el.clipRange.max = String(totalLayers);
  el.clipRange.value = String(totalLayers);
  syncRangeProgress(el.clipRange);
  applyLayerClip(totalLayers, totalLayers, lh);
}

function applyLayerClip(layerIdx, totalLayers, lh) {
  const zFloor = state.boundsMin[2];
  const zTop = state.boundsMax[2];
  const worldClipZ = layerIdx >= totalLayers ? zTop + 25.0 : zFloor + layerIdx * lh;
  state.clipZMm = worldClipZ;
  if (clipPlane) {
    clipPlane.constant = worldClipZ;
  }
  const mmDisplay = Math.min(zTop - zFloor, layerIdx * lh).toFixed(1);
  el.clipLayerVal.textContent = `L${layerIdx}`;
  el.clipMmVal.textContent = `${mmDisplay}mm`;
  if (state.lastSwapSummary) {
    renderSwapHistogram(state.lastSwapSummary);
  }
}

function renderSwapHistogram(summary) {
  const canvas = el.swapHistogram;
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  const afterStats = summary?.after_stats || {};
  const profile = afterStats.layer_swap_profile || [];
  const baseColor = cssVar('--border-strong', '#71717a');
  const lowColor = cssVar('--ink-3', '#71717a');
  const medColor = cssVar('--ochre', '#b45309');
  const highColor = cssVar('--crimson', '#dc2626');
  const clipColor = cssVar('--accent', '#d94e2a');
  if (!profile.length) {
    ctx.fillStyle = baseColor;
    ctx.fillRect(0, h - 2, w, 2);
    return;
  }

  const maxSpools = Math.max(2, ...profile);
  const n = profile.length;
  const barW = w / n;

  for (let i = 0; i < n; i += 1) {
    const count = profile[i];
    const barH = Math.max(3, (count / maxSpools) * (h - 8));
    const x = i * barW;
    const y = h - barH;
    if (count <= 1) {
      ctx.fillStyle = lowColor;
    } else if (count === 2) {
      ctx.fillStyle = medColor;
    } else {
      ctx.fillStyle = highColor;
    }
    ctx.fillRect(x, y, Math.max(1, barW - 0.6), barH);
  }

  // Draw current Z-clip marker line if below top
  const maxLayer = parseInt(el.clipRange.max || '1', 10);
  const curLayer = parseInt(el.clipRange.value || '1', 10);
  if (maxLayer > 0 && curLayer < maxLayer) {
    const frac = curLayer / maxLayer;
    const mx = Math.round(frac * w) + 0.5;
    ctx.strokeStyle = clipColor;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(mx, 0);
    ctx.lineTo(mx, h);
    ctx.stroke();
  }
}

// ------------------------------------------------------------------
// Undo / Redo Stack
// ------------------------------------------------------------------

function updateUndoRedoButtons() {
  el.btnUndo.disabled = state.undoStack.length === 0;
  el.btnRedo.disabled = state.redoStack.length === 0;
}

function pushUndoSnapshot() {
  if (!state.faceSlots) return;
  state.undoStack.push(new Int32Array(state.faceSlots));
  if (state.undoStack.length > MAX_UNDO) {
    state.undoStack.shift();
  }
  state.redoStack = [];
  updateUndoRedoButtons();
}

async function restoreSlotSnapshot(snapshot) {
  if (!state.sessionId || !snapshot) return;
  state.faceSlots = new Int32Array(snapshot);
  recolorGeometryFaces();
  const res = await fetch(`/api/session/${state.sessionId}/slots`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/octet-stream' },
    body: state.faceSlots.buffer,
  });
  if (!res.ok) {
    showToast('Failed to sync Undo/Redo state', true);
    return;
  }
  const data = await res.json();
  updateSwapStatsUI(data.swap_summary);
}

async function performUndo() {
  if (state.undoStack.length === 0 || !state.faceSlots) return;
  state.redoStack.push(new Int32Array(state.faceSlots));
  const prev = state.undoStack.pop();
  updateUndoRedoButtons();
  await restoreSlotSnapshot(prev);
  setStatusHint('Undid last paint operation');
}

async function performRedo() {
  if (state.redoStack.length === 0 || !state.faceSlots) return;
  state.undoStack.push(new Int32Array(state.faceSlots));
  const next = state.redoStack.pop();
  updateUndoRedoButtons();
  await restoreSlotSnapshot(next);
  setStatusHint('Redid paint operation');
}

// ------------------------------------------------------------------
// Backend API Calls & State Hydration
// ------------------------------------------------------------------

async function fetchJson(url, opts) {
  const res = await fetch(url, opts);
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json();
}

async function loadEnvironmentAndCatalog() {
  const [health, presetsData, samplesData] = await Promise.all([
    fetchJson('/api/health'),
    fetchJson('/api/presets?slots=4'),
    fetchJson('/api/samples'),
  ]);

  state.cudaAvailable = Boolean(health.cuda_available);
  state.vlmReady = Boolean(health.vlm_ready);
  if (health.available_lifters) {
    state.availableLifters = health.available_lifters;
    syncLifterOptions();
  }
  if (health.cuda_available) {
    el.gpuDot.className = 'dot ok';
    el.gpuStatusText.textContent = `${health.gpu_name} · ${health.vram_free_gb}/${health.vram_total_gb} GB`;
  } else {
    el.gpuDot.className = 'dot err';
    el.gpuStatusText.textContent = 'CPU fallback (no CUDA)';
  }
  updateAutopaintMeta();

  if (health.slicers && health.slicers.length > 0) {
    el.slicerStatusText.textContent = `Slicer: ${health.slicers[0].name}`;
  } else {
    el.slicerStatusText.textContent = 'Slicer: none found';
  }

  state.presets = presetsData.presets || [];
  state.presetsBySeries = presetsData.by_series || {};
  state.rack = presetsData.default_rack.slots;
  renderSpoolRack();

  state.samples = samplesData.samples || [];
  el.sampleSelect.innerHTML = '';
  const customOpt = document.createElement('option');
  customOpt.value = '';
  customOpt.textContent = 'Custom file';
  customOpt.disabled = true;
  customOpt.hidden = true;
  el.sampleSelect.appendChild(customOpt);
  for (const s of state.samples) {
    const opt = document.createElement('option');
    opt.value = s.name;
    opt.textContent = `${s.label} (${s.license || 'CC0'})`;
    el.sampleSelect.appendChild(opt);
  }

  // Automatically load 3DBenchy on startup for immediate usable state
  if (state.samples.length > 0) {
    const first = state.samples[0];
    el.sampleSelect.value = first.name;
    await loadSampleMesh(first.name, false);
  }
}

function formatColorSourceLabel(kind) {
  if (kind === 'uv_texture') return 'UV Texture';
  if (kind === 'vertex_color') return 'Vertex Color';
  if (kind === 'face_color') return 'Face Color';
  return '';
}

function setPaintMode(mode) {
  const resolved = mode === 'texture' && state.hasTexture ? 'texture' : 'ai';
  state.paintMode = resolved;
  el.paintModeBtns.forEach((btn) => {
    const active = btn.dataset.mode === resolved;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
  if (el.aiModeOpts) el.aiModeOpts.hidden = resolved !== 'ai';
  if (el.textureModeOpts) el.textureModeOpts.hidden = resolved !== 'texture';
  updateAutopaintMeta();
  syncRecolorizeButton();
  if (el.btnAutoPaint) {
    el.btnAutoPaint.textContent = resolved === 'texture' ? 'Quantize Texture' : 'Auto-Paint Mesh';
  }
  if (el.btnResetRaw) {
    el.btnResetRaw.textContent =
      resolved === 'texture' ? 'Reset Raw Quantized Assignment' : 'Reset Raw AI Assignment';
  }
  if (state.regions && state.regions.length) {
    renderPartsList();
  }
}

function syncColorSourceUI() {
  const label = formatColorSourceLabel(state.colorSourceKind);
  if (el.metaColorSrc) {
    el.metaColorSrc.hidden = !state.hasTexture;
    el.metaColorSrc.textContent = label || 'Colored';
  }
  if (el.btnModeTexture) {
    el.btnModeTexture.disabled = !state.hasTexture;
    el.btnModeTexture.title = state.hasTexture
      ? `Quantize ${label} directly onto AMS filaments (CPU, no GPU required)`
      : 'Load a textured .glb/.gltf/.obj or vertex-colored .ply to enable Texture Quantize';
  }
  if (el.btnAutoSpools) {
    el.btnAutoSpools.disabled = !state.hasTexture || !state.sessionId;
  }
  if (el.textureSourceNote) {
    el.textureSourceNote.textContent = state.hasTexture
      ? `Source: ${label} · CPU CIEDE2000 matching`
      : 'CPU CIEDE2000 matching · no GPU required';
  }
}

function syncLifterOptions() {
  if (!el.lifterBackendSelect) return;
  const labels = {
    auto: 'Auto (best available)',
    sam2: state.availableLifters.sam2 ? 'SAM 2.1 (multi-view)' : 'SAM 2.1 (missing deps)',
    partfield: state.availableLifters.partfield
      ? 'PartField (native 3D)'
      : 'PartField (SAM2 fallback)',
    p3sam: state.availableLifters.p3sam
      ? 'P3-SAM (proposals)'
      : 'P3-SAM (SAM2 fallback)',
  };
  Array.from(el.lifterBackendSelect.options).forEach((opt) => {
    if (labels[opt.value]) opt.textContent = labels[opt.value];
  });
}

function syncFlushMetricButtons(metric) {
  const norm = metric === 'cie76' ? 'cie76' : 'ciede2000';
  state.flushMetric = norm;
  el.flushMetricBtns.forEach((btn) => {
    const active = btn.dataset.metric === norm;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-pressed', active ? 'true' : 'false');
  });
}

function flushCellClass(val) {
  if (val <= 180) return 'fm-low';
  if (val <= 320) return 'fm-med';
  if (val <= 500) return 'fm-high';
  return 'fm-max';
}

function renderFlushMatrixFromSummary(summary) {
  if (!summary) return;
  const mult = Number(summary.flush_multiplier ?? state.flushMultiplier ?? 1.0);
  const metric = summary.flush_metric || state.flushMetric || 'ciede2000';
  const isOverride = Boolean(summary.flush_is_override);
  const purgeMm3 = Number(summary.asymmetric_purge_mm3 ?? 0);
  const purgeGrams = Number(summary.asymmetric_purge_grams ?? 0);
  const swapPlan = summary.swap_plan || {};
  const tspPct = Number(swapPlan.flush_pct_saved ?? 0);

  state.flushMultiplier = mult;
  state.flushIsOverride = isOverride;
  syncFlushMetricButtons(metric);

  if (el.sliderFlushMultiplier && document.activeElement !== el.sliderFlushMultiplier) {
    const clamped = Math.max(0.3, Math.min(1.5, mult));
    el.sliderFlushMultiplier.value = clamped.toFixed(2);
    syncRangeProgress(el.sliderFlushMultiplier);
  }
  if (el.flushMultiplierVal) {
    el.flushMultiplierVal.textContent = `${mult.toFixed(2)}x`;
  }
  if (el.flushMatrixSummaryTag) {
    const tagPrefix = isOverride ? 'Custom' : `${mult.toFixed(2)}x`;
    el.flushMatrixSummaryTag.textContent = `${tagPrefix} · ${purgeGrams.toFixed(1)} g`;
  }
  if (el.flushAsymmetricReadout) {
    el.flushAsymmetricReadout.textContent = `${purgeGrams.toFixed(1)} g (${Math.round(purgeMm3).toLocaleString()} mm³)`;
  }
  if (el.flushTspSavings) {
    el.flushTspSavings.textContent = isOverride
      ? `Imported/custom matrix · TSP saved ${tspPct.toFixed(1)}%`
      : `TSP saved ${tspPct.toFixed(1)}% vs naive order`;
  }
  if (el.btnFlushReset) {
    el.btnFlushReset.hidden = !isOverride;
  }

  if (!el.flushMatrixGrid) return;
  const matrix = Array.isArray(summary.flush_matrix) ? summary.flush_matrix : [];
  el.flushMatrixGrid.innerHTML = '';
  const n = matrix.length;
  if (!n) return;

  el.flushMatrixGrid.style.gridTemplateColumns = `34px repeat(${n}, minmax(38px, 1fr))`;

  const corner = document.createElement('div');
  corner.className = 'fm-cell fm-head';
  corner.textContent = '↓ / →';
  el.flushMatrixGrid.appendChild(corner);

  for (let j = 0; j < n; j += 1) {
    const sp = state.rack[j];
    const head = document.createElement('div');
    head.className = 'fm-cell fm-head';
    const dot = document.createElement('span');
    dot.className = 'mini-dot';
    dot.style.background = safeHexColor(sp ? sp.color_hex : '#888888');
    const lbl = document.createElement('span');
    lbl.textContent = amsBayLabel(j);
    head.append(dot, lbl);
    el.flushMatrixGrid.appendChild(head);
  }

  for (let i = 0; i < n; i += 1) {
    const spRow = state.rack[i];
    const rHead = document.createElement('div');
    rHead.className = 'fm-cell fm-head';
    const dot = document.createElement('span');
    dot.className = 'mini-dot';
    dot.style.background = safeHexColor(spRow ? spRow.color_hex : '#888888');
    const lbl = document.createElement('span');
    lbl.textContent = amsBayLabel(i);
    rHead.append(dot, lbl);
    el.flushMatrixGrid.appendChild(rHead);

    const rowVals = Array.isArray(matrix[i]) ? matrix[i] : [];
    for (let j = 0; j < n; j += 1) {
      const cell = document.createElement('div');
      if (i === j) {
        cell.className = 'fm-cell fm-diag mono';
        cell.textContent = '–';
        cell.title = `${amsBayLabel(i)} (same filament)`;
      } else {
        const val = Number(rowVals[j] ?? 0);
        cell.className = `fm-cell ${flushCellClass(val)} mono`;
        cell.textContent = String(Math.round(val));
        cell.title = `${amsBayLabel(i)} → ${amsBayLabel(j)}: ${val.toFixed(1)} mm³`;
      }
      el.flushMatrixGrid.appendChild(cell);
    }
  }
}

function scheduleFlushMatrixUpdate(payload) {
  if (!state.sessionId) return;
  clearTimeout(state.flushTimer);
  state.flushTimer = setTimeout(() => updateFlushMatrix(payload), 120);
}

async function updateFlushMatrix(payload) {
  if (!state.sessionId) return;
  try {
    const data = await fetchJson(`/api/session/${state.sessionId}/flush_matrix`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (data.swap_summary) {
      updateSwapStatsUI(data.swap_summary);
    }
  } catch (err) {
    showToast(`Flush matrix update failed: ${err.message}`, true);
  }
}

async function refreshFlushMatrix() {
  if (!state.sessionId) return;
  try {
    const data = await fetchJson(`/api/session/${state.sessionId}/flush_matrix`);
    const merged = {
      ...(state.lastSwapSummary || {}),
      flush_multiplier: data.flush_multiplier,
      flush_metric: data.flush_metric,
      flush_is_override: data.is_override,
      flush_matrix: data.matrix_mm3,
      flush_vector: data.vector_mm3,
      asymmetric_purge_mm3: data.asymmetric_purge_mm3,
      asymmetric_purge_grams: data.asymmetric_purge_grams,
      swap_plan: data.swap_plan,
    };
    state.lastSwapSummary = merged;
    renderFlushMatrixFromSummary(merged);
  } catch (err) {
    showToast(`Could not refresh flush matrix: ${err.message}`, true);
  }
}

async function autoPickSpoolsFromTexture() {
  if (!state.sessionId || !state.hasTexture) return;
  el.btnAutoSpools.disabled = true;
  try {
    setStatusHint(`Auto-picking ${state.rack.length} Bambu spools from ${formatColorSourceLabel(state.colorSourceKind)}...`);
    const data = await fetchJson(`/api/session/${state.sessionId}/auto_spools`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ num_spools: state.rack.length }),
    });
    if (data.rack && Array.isArray(data.rack.slots)) {
      state.rack = data.rack.slots;
      if (state.brushSlot >= state.rack.length) state.brushSlot = 0;
      renderSpoolRack();
      renderPartsList();
      recolorGeometryFaces();
      await refreshFlushMatrix();
      showToast(`Auto-picked ${state.rack.length} Bambu spools from ${formatColorSourceLabel(data.color_source_kind)}`);
      setStatusHint(`Auto-picked ${state.rack.length} spools via Lab k-means++`);
    }
  } catch (err) {
    showToast(`Auto-Pick Spools failed: ${err.message}`, true);
  } finally {
    el.btnAutoSpools.disabled = !state.hasTexture;
  }
}

async function hydrateSession(sessionState) {
  state.sessionId = sessionState.session_id;
  state.hasPainted = Boolean(sessionState.has_painted);
  state.hasTexture = Boolean(sessionState.has_texture);
  state.colorSourceKind = sessionState.color_source_kind || 'none';
  state.meshMeta = sessionState.mesh_stats;
  state.hoverRegionId = -1;
  state.selectedRegionId = -1;
  state.regions = sessionState.regions || [];
  state.objectName = sessionState.object_name || '';
  state.painterBackend = sessionState.painter_backend || '';
  state.symmetryScore = sessionState.symmetry_score || 0;
  state.canRecolorize = Boolean(sessionState.can_recolorize);
  state.undoStack = [];
  state.redoStack = [];
  updateUndoRedoButtons();

  if (sessionState.rack && Array.isArray(sessionState.rack.slots)) {
    state.rack = sessionState.rack.slots;
    if (state.brushSlot >= state.rack.length) {
      state.brushSlot = 0;
    }
    renderSpoolRack();
  }

  const st = sessionState.mesh_stats;
  el.meshBadge.textContent = sessionState.mesh_name;
  el.metaFaces.textContent = `${st.cleaned_faces.toLocaleString()} tris`;
  el.metaDims.textContent = `${st.extents_mm[0].toFixed(1)} x ${st.extents_mm[1].toFixed(1)} x ${st.extents_mm[2].toFixed(1)} mm`;
  el.metaWt.textContent = st.is_watertight ? 'Manifold' : 'Open edges';
  el.metaWt.className = `spec-tag${st.is_watertight ? ' good' : ''}`;

  el.btnAutoPaint.disabled = false;
  el.btnExport3mf.disabled = false;
  el.btnSaveProject.disabled = false;
  el.btnResetRaw.disabled = !state.hasPainted;

  syncColorSourceUI();
  setPaintMode(sessionState.paint_mode || (state.hasTexture ? 'texture' : 'ai'));
  syncRecolorizeButton();

  el.regionInfo.textContent = 'Click any triangle in Select mode or hover a detected part above to inspect and recolor.';
  el.regionRecolorStrip.hidden = true;
  el.regionRecolorStrip.innerHTML = '';
  el.siglipBars.innerHTML = '';
  renderPartsList();

  if (sessionState.optimize_params) {
    const op = sessionState.optimize_params;
    el.sliderPurge.value = String(Math.round((op.slider ?? 0.15) * 100));
    el.sliderPurgeVal.textContent = `${el.sliderPurge.value}%`;
    el.sliderLayerHeight.value = Number(op.layer_height_mm ?? 0.2).toFixed(2);
    el.layerHeightVal.textContent = `${el.sliderLayerHeight.value}mm`;
    el.sliderMinFaces.value = String(op.min_faces ?? 12);
    el.minFacesVal.textContent = el.sliderMinFaces.value;
    if (el.sliderFlushGrams) {
      el.sliderFlushGrams.value = Number(op.flush_grams_per_swap ?? 0.45).toFixed(2);
      el.flushGramsVal.textContent = `${el.sliderFlushGrams.value} g`;
    }
    state.flushMultiplier = Number(op.flush_multiplier ?? 1.0);
    state.flushIsOverride = Boolean(op.flush_is_override);
    syncFlushMetricButtons(op.flush_metric || 'ciede2000');
    syncAllRanges();
  }

  updateSwapStatsUI(sessionState.swap_summary);

  const buf = await (await fetch(`/api/session/${state.sessionId}/geometry`)).arrayBuffer();
  buildGeometryFromBinary(buf);
  setStatusHint(`Loaded ${sessionState.mesh_name} (${st.cleaned_faces.toLocaleString()} triangles)`);
}

async function loadSampleMesh(sampleName, sendCurrentRack = false) {
  if (!sampleName) return;
  try {
    setStatusHint(`Loading ${sampleName}...`);
    const body = sendCurrentRack ? JSON.stringify({ name: 'Custom Rack', slots: state.rack }) : null;
    const data = await fetchJson(`/api/mesh/sample/${encodeURIComponent(sampleName)}`, {
      method: 'POST',
      headers: body ? { 'Content-Type': 'application/json' } : undefined,
      body,
    });
    await hydrateSession(data);
  } catch (err) {
    showToast(`Sample load failed: ${err.message}`, true);
  }
}

async function uploadMeshFile(file) {
  try {
    setStatusHint(`Loading ${file.name}...`);
    const fd = new FormData();
    fd.append('file', file);
    fd.append('rack_json', JSON.stringify({ name: 'Studio Rack', slots: state.rack }));
    const data = await fetchJson('/api/mesh/upload', { method: 'POST', body: fd });
    el.sampleSelect.value = '';
    await hydrateSession(data);
    if (data.has_painted && file.name.toLowerCase().endsWith('.3mf')) {
      showToast(
        `Loaded painted 3MF (${data.rack?.slots?.length || 0} spools, ${(data.mesh_stats?.cleaned_faces || 0).toLocaleString()} tris)`
      );
    }
  } catch (err) {
    showToast(`Upload failed: ${err.message}`, true);
  }
}

async function loadProjectFile(file) {
  try {
    setStatusHint(`Restoring ${file.name}...`);
    const fd = new FormData();
    fd.append('file', file);
    const data = await fetchJson('/api/project/load', { method: 'POST', body: fd });
    el.sampleSelect.value = '';
    await hydrateSession(data);
    if (data.has_painted && file.name.toLowerCase().endsWith('.3mf')) {
      showToast(
        `Loaded painted 3MF (${data.rack?.slots?.length || 0} spools, ${(data.mesh_stats?.cleaned_faces || 0).toLocaleString()} tris)`
      );
    }
    showToast(`Restored project ${file.name}`);
  } catch (err) {
    showToast(`Project load failed: ${err.message}`, true);
  }
}

// ------------------------------------------------------------------
// Filament Rack Management
// ------------------------------------------------------------------

function syncActiveSpoolChip() {
  if (!el.quickPalette) return;
  el.quickPalette.innerHTML = '';
  const maxShown = Math.min(state.rack.length, 8);
  for (let i = 0; i < maxShown; i += 1) {
    const sp = state.rack[i];
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `qbay-btn${i === state.brushSlot ? ' active' : ''}`;
    btn.title = `${amsBayLabel(i)} · ${sp.name || 'Spool'} (Key ${i + 1})`;
    const swatch = document.createElement('span');
    swatch.className = 'chip-swatch';
    swatch.style.background = safeHexColor(sp.color_hex);
    const labelSpan = document.createElement('span');
    labelSpan.textContent = amsBayLabel(i);
    btn.append(swatch, labelSpan);
    btn.addEventListener('click', () => setActiveSpool(i));
    el.quickPalette.appendChild(btn);
  }
  const s = state.rack[state.brushSlot] || state.rack[0];
  if (cursorRing && s) {
    cursorRing.material.color.set(s.color_hex);
  }
}

async function pushRackToSession() {
  if (!state.sessionId) return;
  await fetchJson(`/api/session/${state.sessionId}/rack`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name: 'Studio AMS Rack', slots: state.rack }),
  });
  await refreshFlushMatrix();
}

function makePresetOptionsHtml(selectedId, fallbackHex) {
  const groups = [];
  for (const [series, items] of Object.entries(state.presetsBySeries)) {
    const opts = items
      .map((p) => {
        const sel = p.id === selectedId || (!selectedId && p.color_hex === fallbackHex) ? ' selected' : '';
        return `<option value="${escapeHtml(p.id)}"${sel}>${escapeHtml(p.name)} (${escapeHtml(p.color_hex)})</option>`;
      })
      .join('');
    groups.push(`<optgroup label="${escapeHtml(series)}">${opts}</optgroup>`);
  }
  return groups.join('');
}

function renderSpoolRack() {
  el.spoolList.innerHTML = '';
  el.spoolCountTag.textContent = `${state.rack.length} ${state.rack.length === 1 ? 'bay' : 'bays'}`;
  if (el.ledgerBays) el.ledgerBays.textContent = String(state.rack.length);

  state.rack.forEach((slot, idx) => {
    slot.slot_index = idx;
    slot.extruder_id = idx + 1;
    slot.ams_label = amsBayLabel(idx);

    const row = document.createElement('div');
    row.className = `spool-row${idx === state.brushSlot ? ' active-bay' : ''}`;
    const hasRef = Boolean(slot.reference_image_b64);
    const safeHex = safeHexColor(slot.color_hex);
    const safeRefSrc =
      typeof slot.reference_image_b64 === 'string' && slot.reference_image_b64.startsWith('data:image/')
        ? escapeHtml(slot.reference_image_b64)
        : '';
    row.innerHTML = `
      <div class="spool-top">
        <button class="bay-pill" type="button" title="Select ${slot.ams_label} (Key ${idx + 1})">${slot.ams_label}</button>
        <input class="spool-color" type="color" value="${safeHex}" title="Custom hex color">
        <select class="spool-preset" aria-label="Filament preset for ${slot.ams_label}">
          ${makePresetOptionsHtml(slot.preset_id, safeHex)}
        </select>
      </div>
      <div class="spool-bottom">
        <input class="spool-prompt" type="text" value="${escapeHtml(slot.prompt || '')}" placeholder="Auto-paint target (e.g. hull, chimney)">
        <input class="ref-file-input" type="file" accept="image/*" hidden>
        ${
          hasRef && safeRefSrc
            ? `<div class="ref-thumb-wrap"><img class="ref-thumb" src="${safeRefSrc}" alt="Ref"><button class="ref-clear" type="button" title="Remove reference image">&times;</button></div>`
            : `<button class="ref-btn" type="button" title="Upload visual reference image for SigLIP matching">+Img</button>`
        }
      </div>
    `;

    const bayBtn = row.querySelector('.bay-pill');
    const colorInput = row.querySelector('.spool-color');
    const presetSelect = row.querySelector('.spool-preset');
    const promptInput = row.querySelector('.spool-prompt');
    const refInput = row.querySelector('.ref-file-input');
    const refBtn = row.querySelector('.ref-btn');
    const refClear = row.querySelector('.ref-clear');

    if (refBtn) {
      refBtn.addEventListener('click', () => refInput.click());
    }
    if (refClear) {
      refClear.addEventListener('click', async () => {
        slot.reference_image_b64 = null;
        renderSpoolRack();
        await pushRackToSession();
      });
    }
    refInput.addEventListener('change', async () => {
      const f = refInput.files?.[0];
      if (!f) return;
      try {
        slot.reference_image_b64 = await encodeReferenceImage(f);
        renderSpoolRack();
        await pushRackToSession();
        showToast(`Attached reference image to ${slot.ams_label}`);
      } catch (err) {
        showToast(err.message, true);
      }
    });

    bayBtn.addEventListener('click', () => {
      setActiveSpool(idx);
    });

    colorInput.addEventListener('input', () => {
      slot.color_hex = colorInput.value.toUpperCase();
      slot.preset_id = null;
      recolorGeometryFaces();
      syncActiveSpoolChip();
      renderPartsList();
    });
    colorInput.addEventListener('change', () => pushRackToSession());

    presetSelect.addEventListener('change', () => {
      const p = state.presets.find((item) => item.id === presetSelect.value);
      if (p) {
        slot.preset_id = p.id;
        slot.name = p.name;
        slot.vendor = p.vendor;
        slot.filament_type = p.filament_type;
        slot.filament_settings_id = p.filament_settings_id;
        slot.color_hex = p.color_hex;
        slot.nozzle_temp_c = p.nozzle_temp_c;
        slot.bed_temp_c = p.bed_temp_c;
        slot.flush_multiplier = p.flush_multiplier;
        colorInput.value = p.color_hex;
        recolorGeometryFaces();
        syncActiveSpoolChip();
        renderPartsList();
        pushRackToSession();
      }
    });

    promptInput.addEventListener('input', () => {
      slot.prompt = promptInput.value;
    });
    promptInput.addEventListener('change', () => pushRackToSession());

    el.spoolList.appendChild(row);
  });

  syncActiveSpoolChip();
}

function setActiveSpool(idx) {
  if (idx < 0 || idx >= state.rack.length) return;
  state.brushSlot = idx;
  document.querySelectorAll('.spool-row').forEach((node, i) => {
    node.classList.toggle('active-bay', i === idx);
  });
  syncActiveSpoolChip();
}

async function applyRackSize(count) {
  const data = await fetchJson(`/api/presets?slots=${count}`);
  const fresh = data.default_rack.slots;
  state.rack = fresh.map((s, i) => ({
    ...s,
    prompt: state.rack[i] ? state.rack[i].prompt : '',
  }));
  if (state.brushSlot >= state.rack.length) state.brushSlot = 0;
  renderSpoolRack();
  renderPartsList();
  recolorGeometryFaces();
  await pushRackToSession();
}

// ------------------------------------------------------------------
// GPU Auto-Paint + Live SSE Progress
// ------------------------------------------------------------------

async function startAutoPaint(recolorizeOnly = false) {
  if (!state.sessionId) return;
  if (recolorizeOnly && (!state.canRecolorize || state.paintMode !== 'ai')) return;
  if (state.activeJobSource) {
    state.activeJobSource.close();
    state.activeJobSource = null;
  }

  pushUndoSnapshot();
  el.btnAutoPaint.disabled = true;
  syncRecolorizeButton(true);
  el.paintProgressWrap.hidden = false;
  el.paintProgressBar.style.width = '4%';
  el.paintStatusMsg.textContent =
    state.paintMode === 'texture'
      ? 'Starting CPU texture quantizer...'
      : (recolorizeOnly
          ? 'Re-colorizing existing 3D parts...'
          : 'Starting SAM 2.1 + AI painting pipeline...');

  const finishJobUi = () => {
    el.btnAutoPaint.disabled = false;
    syncRecolorizeButton(false);
    el.paintProgressWrap.hidden = true;
  };

  try {
    const reqBody = {
      rack: { name: 'Studio AMS Rack', slots: state.rack },
      mode: state.paintMode,
      subdivide_edges: state.subdivideEdges,
      num_views: state.numViews,
      layer_height_mm: parseFloat(el.sliderLayerHeight.value),
      min_faces: parseInt(el.sliderMinFaces.value, 10),
      slider: parseInt(el.sliderPurge.value, 10) / 100.0,
      flush_grams_per_swap: parseFloat(el.sliderFlushGrams?.value || '0.45'),
      flush_multiplier: state.flushMultiplier,
      flush_metric: state.flushMetric,
      matcher_backend: state.matcherBackend,
      lifter_backend: state.lifterBackend,
      style_prompt: (el.paintStylePrompt?.value || '').trim(),
      auto_symmetry: state.autoSymmetry,
      recolorize_only: Boolean(recolorizeOnly),
    };
    const job = await fetchJson(`/api/session/${state.sessionId}/paint`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(reqBody),
    });

    const es = new EventSource(`/api/job/${job.job_id}/events`);
    state.activeJobSource = es;

    es.onmessage = async (ev) => {
      let payload;
      try {
        payload = JSON.parse(ev.data);
      } catch {
        return;
      }
      const pct = Math.max(4, Math.min(100, Math.round((payload.progress || 0) * 100)));
      el.paintProgressBar.style.width = `${pct}%`;
      el.paintStatusMsg.textContent = payload.message || payload.stage || 'Running...';

      if (payload.status === 'done') {
        es.close();
        state.activeJobSource = null;
        try {
          await refreshSlotsAndState(Boolean(payload.geometry_changed));
          el.btnResetRaw.disabled = false;
          const label = payload.mode === 'texture' ? 'Texture quantized' : 'Auto-Painted';
          showToast(`${label} in ${Number(payload.elapsed_s || 0).toFixed(2)}s`);
          setStatusHint(`${label} (${state.nFaces.toLocaleString()} triangles)`);
        } catch (refreshErr) {
          showToast(`Failed to refresh paint result: ${refreshErr.message}`, true);
        } finally {
          finishJobUi();
        }
      } else if (payload.status === 'error') {
        es.close();
        state.activeJobSource = null;
        finishJobUi();
        showToast(`Auto-Paint error: ${payload.error || payload.message}`, true);
      }
    };

    es.onerror = () => {
      es.close();
      state.activeJobSource = null;
      finishJobUi();
      showToast('Paint progress stream disconnected.', true);
    };
  } catch (err) {
    finishJobUi();
    showToast(`Auto-Paint launch failed: ${err.message}`, true);
  }
}

async function refreshSlotsAndState(forceGeometry = false) {
  if (!state.sessionId) return;
  const st = await fetchJson(`/api/session/${state.sessionId}/state`);
  if (st.rack && Array.isArray(st.rack.slots)) {
    state.rack = st.rack.slots;
    if (state.brushSlot >= state.rack.length) state.brushSlot = 0;
    renderSpoolRack();
  }
  state.hasPainted = Boolean(st.has_painted);
  state.hasTexture = Boolean(st.has_texture);
  state.colorSourceKind = st.color_source_kind || 'none';
  state.meshMeta = st.mesh_stats;
  state.regions = st.regions || [];
  state.objectName = st.object_name || '';
  state.painterBackend = st.painter_backend || '';
  state.symmetryScore = st.symmetry_score || 0;
  state.canRecolorize = Boolean(st.can_recolorize);
  syncColorSourceUI();
  setPaintMode(st.paint_mode || state.paintMode);

  const ms = st.mesh_stats;
  if (ms) {
    el.metaFaces.textContent = `${ms.cleaned_faces.toLocaleString()} tris`;
    el.metaWt.textContent = ms.is_watertight ? 'Manifold' : 'Open edges';
    el.metaWt.className = `spec-tag${ms.is_watertight ? ' good' : ''}`;
  }

  if (forceGeometry || (ms && ms.cleaned_faces !== state.nFaces)) {
    state.undoStack = [];
    state.redoStack = [];
    updateUndoRedoButtons();
    const geomBuf = await (await fetch(`/api/session/${state.sessionId}/geometry`)).arrayBuffer();
    buildGeometryFromBinary(geomBuf, { preserveCamera: true });
  } else {
    const fsBuf = await (await fetch(`/api/session/${state.sessionId}/face_slots`)).arrayBuffer();
    const n = new Int32Array(fsBuf, 0, 2)[0];
    state.faceSlots = new Int32Array(fsBuf, 8, n).slice();
    state.faceRegions = new Int32Array(fsBuf, 8 + n * 4, n).slice();
    recolorGeometryFaces();
  }
  renderPartsList();
  updateSwapStatsUI(st.swap_summary);
}

// ------------------------------------------------------------------
// Swap Optimizer & Statistics UI
// ------------------------------------------------------------------

function scheduleOptimize(resetOverrides = false) {
  if (!state.sessionId) return;
  clearTimeout(state.optimizeTimer);
  state.optimizeTimer = setTimeout(() => runOptimize(resetOverrides), 120);
}

async function runOptimize(resetOverrides = false) {
  if (!state.sessionId) return;
  try {
    const data = await fetchJson(`/api/session/${state.sessionId}/optimize`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        slider: parseInt(el.sliderPurge.value, 10) / 100.0,
        min_faces: parseInt(el.sliderMinFaces.value, 10),
        min_area_mm2: 4.0,
        layer_height_mm: parseFloat(el.sliderLayerHeight.value),
        flush_grams_per_swap: parseFloat(el.sliderFlushGrams?.value || '0.45'),
        reset_overrides: resetOverrides,
      }),
    });
    const fsBuf = await (await fetch(`/api/session/${state.sessionId}/face_slots`)).arrayBuffer();
    const n = new Int32Array(fsBuf, 0, 2)[0];
    state.faceSlots = new Int32Array(fsBuf, 8, n).slice();
    recolorGeometryFaces();
    updateSwapStatsUI(data.swap_summary);
    if (resetOverrides) {
      showToast(
        state.paintMode === 'texture'
          ? 'Reset to raw quantized assignment'
          : 'Reset to raw AI assignment'
      );
    }
  } catch (err) {
    showToast(`Optimization failed: ${err.message}`, true);
  }
}

function updateSwapStatsUI(summary) {
  if (!summary) return;
  state.lastSwapSummary = summary;
  const after = summary.after_stats || {};
  const beforeSwaps = summary.before_swaps ?? 0;
  const afterSwaps = summary.after_swaps ?? 0;
  const pctSaved = Number(summary.pct_saved || 0).toFixed(0);
  const flushGrams = Number(after.estimated_purge_grams ?? 0).toFixed(1);
  const timeSavedS = summary.extra_time_saved_s ?? 0;
  const affLayers = after.swap_affected_layers ?? 0;
  const totalLayers = after.total_layers ?? 0;

  const savedText = timeSavedS > 0 ? formatDuration(timeSavedS) : '0s';
  el.kpiSwaps.textContent = `${afterSwaps}`;
  el.kpiPurge.textContent = `${flushGrams} g`;
  el.kpiTime.textContent = savedText;
  el.optSummaryTag.textContent = summary.swaps_saved > 0 ? `-${pctSaved}%` : `${afterSwaps} swaps`;
  if (el.ledgerSwaps) el.ledgerSwaps.textContent = `${afterSwaps}`;
  if (el.ledgerPurge) el.ledgerPurge.textContent = `${flushGrams} g`;
  if (el.ledgerSaved) el.ledgerSaved.textContent = savedText;

  el.statusSwapLine.textContent = `Swaps: ${beforeSwaps} -> ${afterSwaps} (-${pctSaved}%) | Flush: ${flushGrams} g | Layers: ${affLayers}/${totalLayers}`;
  renderSwapHistogram(summary);
  renderSpoolUsage(summary);
  renderFlushMatrixFromSummary(summary);
  if (state.shadingMode === 'heatmap') {
    recolorGeometryFaces();
  }
}

function renderSpoolUsage(summary) {
  if (!el.spoolUsageList) return;
  const rows = summary?.spool_usage || [];
  el.spoolUsageList.innerHTML = '';
  const activeCount = rows.filter((r) => r.face_count > 0).length;

  rows.forEach((item) => {
    const row = document.createElement('div');
    row.className = 'usage-row';

    const dot = document.createElement('span');
    dot.className = 'mini-dot';
    dot.style.background = item.color_hex;

    const lbl = document.createElement('span');
    lbl.className = 'mono';
    lbl.textContent = item.ams_label;

    const track = document.createElement('div');
    track.className = 'usage-bar-track';
    const fill = document.createElement('div');
    fill.className = 'usage-bar-fill';
    fill.style.width = `${Math.max(item.face_count > 0 ? 3 : 0, item.face_pct)}%`;
    fill.style.background = item.color_hex;
    track.appendChild(fill);

    const pct = document.createElement('span');
    pct.className = 'mono';
    pct.textContent = `${item.face_pct.toFixed(0)}%`;

    row.append(dot, lbl, track, pct);

    if (item.face_count > 0 && activeCount > 1) {
      const sel = document.createElement('select');
      sel.className = 'usage-merge';
      sel.title = `Merge all ${item.ams_label} triangles into another bay`;
      const def = document.createElement('option');
      def.value = '';
      def.textContent = 'Merge...';
      sel.appendChild(def);
      rows.forEach((target) => {
        if (target.slot_index !== item.slot_index) {
          const opt = document.createElement('option');
          opt.value = String(target.slot_index);
          opt.textContent = `-> ${target.ams_label}`;
          sel.appendChild(opt);
        }
      });
      sel.addEventListener('change', async () => {
        const toSlot = parseInt(sel.value, 10);
        if (Number.isNaN(toSlot)) return;
        await mergeSpoolInto(item.slot_index, toSlot);
      });
      row.appendChild(sel);
    } else {
      const sp = document.createElement('span');
      sp.className = 'mono';
      sp.style.color = 'var(--ink-3)';
      sp.textContent = item.face_count > 0 ? '100%' : '0';
      row.appendChild(sp);
    }

    el.spoolUsageList.appendChild(row);
  });
}

async function mergeSpoolInto(fromSlot, toSlot) {
  if (!state.sessionId) return;
  pushUndoSnapshot();
  try {
    const res = await fetchJson(`/api/session/${state.sessionId}/replace_slot`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ from_slot: fromSlot, to_slot: toSlot }),
    });
    for (let f = 0; f < state.nFaces; f += 1) {
      if (state.faceSlots[f] === fromSlot) {
        state.faceSlots[f] = toSlot;
      }
    }
    state.hasPainted = true;
    el.btnResetRaw.disabled = false;
    await refreshSlotsAndState();
    showToast(`Merged ${amsBayLabel(fromSlot)} (${res.replaced_count.toLocaleString()} tris) into ${amsBayLabel(toSlot)}`);
  } catch (err) {
    showToast(`Merge failed: ${err.message}`, true);
  }
}

async function refreshSavedRacksPopover() {
  if (!el.rackSavedList) return;
  try {
    const data = await fetchJson('/api/racks');
    const racks = data.racks || [];
    el.rackSavedList.innerHTML = '';
    if (!racks.length) {
      el.rackSavedList.innerHTML = '<span class="ctx-hint">No saved racks yet.</span>';
      return;
    }
    racks.forEach((rk) => {
      const item = document.createElement('div');
      item.className = 'rack-saved-item';
      const title = document.createElement('span');
      title.textContent = `${rk.name} (${(rk.slots || []).length} bays)`;
      const btns = document.createElement('div');
      btns.className = 'rack-item-btns';

      const loadBtn = document.createElement('button');
      loadBtn.type = 'button';
      loadBtn.className = 'btn-tiny';
      loadBtn.textContent = 'Load';
      loadBtn.addEventListener('click', async () => {
        state.rack = rk.slots;
        if (state.brushSlot >= state.rack.length) state.brushSlot = 0;
        renderSpoolRack();
        renderPartsList();
        recolorGeometryFaces();
        await pushRackToSession();
        showToast(`Loaded rack "${rk.name}"`);
      });

      const delBtn = document.createElement('button');
      delBtn.type = 'button';
      delBtn.className = 'btn-tiny';
      delBtn.textContent = 'Del';
      delBtn.addEventListener('click', async () => {
        await fetchJson(`/api/racks/${encodeURIComponent(rk.name)}`, { method: 'DELETE' });
        await refreshSavedRacksPopover();
      });

      btns.append(loadBtn, delBtn);
      item.append(title, btns);
      el.rackSavedList.appendChild(item);
    });
  } catch (err) {
    showToast(`Could not load racks: ${err.message}`, true);
  }
}

// ------------------------------------------------------------------
// Tool Switching & Viewport Painting (Select, Smart Fill, Brush, Height)
// ------------------------------------------------------------------

function setActiveTool(toolName) {
  state.tool = toolName;
  el.dockToolButtons.forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tool === toolName);
  });
  el.toolContexts.forEach((ctx) => {
    ctx.hidden = ctx.dataset.for !== toolName;
  });
  if (cursorRing && toolName !== 'brush' && toolName !== 'fill') {
    cursorRing.visible = false;
  }
  if (toolName !== 'select' && state.hoverRegionId >= 0) {
    state.hoverRegionId = -1;
    recolorGeometryFaces();
  }
  updateHeightBandVisual();

  const hints = {
    select: 'Select mode: click region to inspect, click background to clear, Alt+Click to assign',
    fill: 'Smart Fill: click any surface to flood-fill up to crease angle',
    brush: 'Sphere Brush: drag across surface to paint triangles',
    height: 'Height Range: adjust Z Min/Max band and click Paint Band',
    eyedropper: 'Eyedropper: click any triangle to sample its AMS filament bay',
  };
  setStatusHint(hints[toolName] || '');
}

function updatePointerNDC(ev) {
  const rect = el.canvas.getBoundingClientRect();
  pointerNDC.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  pointerNDC.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
}

function raycastMesh(ev) {
  if (!mainMesh) return null;
  updatePointerNDC(ev);
  raycaster.setFromCamera(pointerNDC, camera);
  const hits = raycaster.intersectObject(mainMesh, false);
  for (let i = 0; i < hits.length; i += 1) {
    if (hits[i].point.z <= state.clipZMm + 1e-4) {
      return hits[i];
    }
  }
  return null;
}

function updateSurfaceCursor(hit) {
  if (!cursorRing || !hit || (state.tool !== 'brush' && state.tool !== 'fill')) {
    if (cursorRing) cursorRing.visible = false;
    return;
  }
  const f = hit.faceIndex;
  _tmpNormal.set(
    state.triNormals[f * 3],
    state.triNormals[f * 3 + 1],
    state.triNormals[f * 3 + 2]
  );
  _tmpPos.copy(hit.point).addScaledVector(_tmpNormal, 0.14);
  cursorRing.position.copy(_tmpPos);
  cursorRing.quaternion.setFromUnitVectors(zUnit, _tmpNormal);
  const rad = state.tool === 'brush' ? state.brushRadius : Math.max(2.0, state.meshRadius * 0.045);
  cursorRing.scale.set(rad, rad, 1);
  cursorRing.visible = true;
}

function applyBrushAtPoint(hitPoint) {
  const px = hitPoint.x;
  const py = hitPoint.y;
  const pz = hitPoint.z;
  const r2 = state.brushRadius * state.brushRadius;
  const colorAttr = mainMesh.geometry.getAttribute('color');
  const colArr = colorAttr.array;
  const rgb = hexToRgbFloat(state.rack[state.brushSlot].color_hex);

  let dirty = false;
  for (let f = 0; f < state.nFaces; f += 1) {
    const c = f * 3;
    const dx = state.triCentroids[c] - px;
    const dy = state.triCentroids[c + 1] - py;
    const dz = state.triCentroids[c + 2] - pz;
    if (dx * dx + dy * dy + dz * dz <= r2) {
      if (state.faceSlots[f] !== state.brushSlot) {
        state.faceSlots[f] = state.brushSlot;
        state.brushChangedFaces.add(f);
        const b = f * 9;
        colArr[b] = rgb[0];
        colArr[b + 1] = rgb[1];
        colArr[b + 2] = rgb[2];
        colArr[b + 3] = rgb[0];
        colArr[b + 4] = rgb[1];
        colArr[b + 5] = rgb[2];
        colArr[b + 6] = rgb[0];
        colArr[b + 7] = rgb[1];
        colArr[b + 8] = rgb[2];
        dirty = true;
      }
    }
  }
  if (dirty) colorAttr.needsUpdate = true;
}

async function commitBrushStroke() {
  if (!state.sessionId || state.brushChangedFaces.size === 0) return;
  const faceIndices = Array.from(state.brushChangedFaces);
  state.brushChangedFaces.clear();
  try {
    const data = await fetchJson(`/api/session/${state.sessionId}/override`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ face_indices: faceIndices, slot: state.brushSlot }),
    });
    state.hasPainted = true;
    el.btnResetRaw.disabled = false;
    updateSwapStatsUI(data.swap_summary);
  } catch (err) {
    showToast(`Brush sync failed: ${err.message}`, true);
  }
}

async function applySmartFillAtFace(faceIndex) {
  if (!state.sessionId) return;
  pushUndoSnapshot();
  setStatusHint(`Smart Fill (crease ${state.fillAngleDeg} deg)...`);
  try {
    const data = await fetchJson(`/api/session/${state.sessionId}/smart_fill`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        face_index: faceIndex,
        slot: state.brushSlot,
        crease_angle_deg: state.fillAngleDeg,
        same_color_only: state.fillSameColor,
      }),
    });
    for (const f of data.face_indices) {
      state.faceSlots[f] = state.brushSlot;
    }
    state.hasPainted = true;
    el.btnResetRaw.disabled = false;
    recolorGeometryFaces();
    updateSwapStatsUI(data.swap_summary);
    setStatusHint(`Filled ${data.painted_count.toLocaleString()} faces with ${amsBayLabel(state.brushSlot)}`);
  } catch (err) {
    showToast(`Smart Fill failed: ${err.message}`, true);
  }
}

async function applyHeightRangePaint() {
  if (!state.sessionId) return;
  const zMin = parseFloat(el.heightZMin.value || '0');
  const zMax = parseFloat(el.heightZMax.value || '10');
  pushUndoSnapshot();
  try {
    const data = await fetchJson(`/api/session/${state.sessionId}/height_range`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        z_min_mm: zMin,
        z_max_mm: zMax,
        slot: state.brushSlot,
      }),
    });
    for (const f of data.face_indices) {
      state.faceSlots[f] = state.brushSlot;
    }
    state.hasPainted = true;
    el.btnResetRaw.disabled = false;
    recolorGeometryFaces();
    updateSwapStatsUI(data.swap_summary);
    showToast(`Painted ${data.painted_count.toLocaleString()} faces in Z [${Math.min(zMin, zMax).toFixed(1)}, ${Math.max(zMin, zMax).toFixed(1)}] mm`);
  } catch (err) {
    showToast(`Height Range failed: ${err.message}`, true);
  }
}

async function overridePartSlot(regionId, slotIdx) {
  if (!state.sessionId) return;
  pushUndoSnapshot();
  try {
    const res = await fetchJson(`/api/session/${state.sessionId}/override`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        region_id: regionId,
        slot: slotIdx,
        mirror_symmetry: state.autoSymmetry,
      }),
    });
    await refreshSlotsAndState();
    updateSwapStatsUI(res.swap_summary);
  } catch (err) {
    showToast(`Override failed: ${err.message}`, true);
    throw err;
  }
}

function renderPartsList() {
  if (!el.partsList || !el.detectedObjectBanner) return;
  const regs = state.regions || [];
  if (!regs.length) {
    el.detectedObjectBanner.hidden = true;
    el.partsList.hidden = true;
    el.partsList.innerHTML = '';
    el.regionSummaryTag.textContent = '--';
    return;
  }

  const objTitle = state.objectName
    ? state.objectName
    : (state.paintMode === 'texture' ? 'Quantized Texture' : 'Segmented Mesh');
  const symNote = state.symmetryScore >= 0.85 ? ` · Sym ${Math.round(state.symmetryScore * 100)}%` : '';
  const capNote = regs.length >= 256 ? ' (top 256)' : '';
  el.detectedObjectBanner.textContent = `${objTitle} · ${regs.length} parts${capNote}${symNote}`;
  el.detectedObjectBanner.hidden = false;
  el.regionSummaryTag.textContent = `${regs.length} parts`;

  const prevScrollTop = el.partsList.scrollTop;
  el.partsList.innerHTML = '';
  el.partsList.hidden = false;

  regs.forEach((reg) => {
    const li = document.createElement('li');
    li.className = `part-row${reg.region_id === state.selectedRegionId ? ' selected' : ''}`;
    if (reg.symmetric_pair != null) {
      li.title = `Mirrored with Region #${reg.symmetric_pair}`;
    }

    const slotObj = state.rack[reg.assigned_slot] || state.rack[0];
    const partLabel = reg.part_name || `Region #${reg.region_id}`;

    const selBtn = document.createElement('button');
    selBtn.type = 'button';
    selBtn.className = 'part-select-btn';
    const dot = document.createElement('span');
    dot.className = 'mini-dot';
    dot.style.background = safeHexColor(slotObj ? slotObj.color_hex : '#888888');
    const nameSpan = document.createElement('span');
    nameSpan.textContent = partLabel;
    selBtn.append(dot, nameSpan);
    selBtn.addEventListener('click', async () => {
      await inspectRegionById(reg.region_id);
    });

    const areaSpan = document.createElement('span');
    areaSpan.className = 'part-area mono';
    const pctVal = reg.area_pct != null ? `${Number(reg.area_pct).toFixed(0)}%` : `${Number(reg.area_mm2 || 0).toFixed(0)}`;
    areaSpan.textContent = pctVal;

    const baySelect = document.createElement('select');
    baySelect.className = 'part-bay-select';
    baySelect.setAttribute('aria-label', `Filament bay for ${partLabel}`);
    state.rack.forEach((sp, idx) => {
      const opt = document.createElement('option');
      opt.value = String(idx);
      opt.textContent = amsBayLabel(idx);
      if (idx === reg.assigned_slot) opt.selected = true;
      baySelect.appendChild(opt);
    });
    baySelect.addEventListener('change', async () => {
      const targetSlot = parseInt(baySelect.value, 10);
      if (Number.isNaN(targetSlot)) return;
      try {
        await overridePartSlot(reg.region_id, targetSlot);
        if (state.selectedRegionId === reg.region_id) {
          await inspectRegionById(reg.region_id);
        }
        showToast(`Assigned ${partLabel} to ${amsBayLabel(targetSlot)}`);
      } catch {
        baySelect.value = String(reg.assigned_slot);
      }
    });

    li.addEventListener('mouseenter', () => {
      state.hoverRegionId = reg.region_id;
      recolorGeometryFaces();
    });
    li.addEventListener('mouseleave', () => {
      if (state.hoverRegionId === reg.region_id) {
        state.hoverRegionId = -1;
        recolorGeometryFaces();
      }
    });

    li.append(selBtn, areaSpan, baySelect);
    el.partsList.appendChild(li);
  });
  el.partsList.scrollTop = prevScrollTop;
}

async function inspectRegionById(regionId) {
  if (!state.faceRegions) return;
  for (let f = 0; f < state.faceRegions.length; f += 1) {
    if (state.faceRegions[f] === regionId) {
      await inspectHitFace(f, false);
      return;
    }
  }
}

async function inspectHitFace(faceIndex, altAssign = false) {
  if (!state.sessionId) return;
  try {
    const info = await fetchJson(`/api/session/${state.sessionId}/inspect_face/${faceIndex}`);
    if (altAssign) {
      pushUndoSnapshot();
      const payload = info.region_id >= 0
        ? { region_id: info.region_id, slot: state.brushSlot, mirror_symmetry: state.autoSymmetry }
        : { face_indices: [faceIndex], slot: state.brushSlot };
      const res = await fetchJson(`/api/session/${state.sessionId}/override`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      await refreshSlotsAndState();
      updateSwapStatsUI(res.swap_summary);
      return;
    }
    renderRegionInspector(info);
  } catch (err) {
    showToast(`Inspect failed: ${err.message}`, true);
  }
}

function renderRegionInspector(info) {
  const slotObj = state.rack[info.assigned_slot] || state.rack[0];
  state.selectedRegionId = info.region_id >= 0 ? info.region_id : -1;
  renderPartsList();
  recolorGeometryFaces();
  const titleText = info.part_name ? info.part_name : (info.region_id >= 0 ? `Region #${info.region_id}` : `Face #${info.face_index}`);
  const idBadge = info.region_id >= 0 ? `Region #${info.region_id}` : `Face #${info.face_index}`;
  el.regionSummaryTag.textContent = info.part_name || idBadge;
  const symBadge = info.symmetric_pair != null ? ` · Mirror #${escapeHtml(info.symmetric_pair)}` : '';
  const reasonLine = info.reason ? `<br><span class="muted">${escapeHtml(info.reason)}</span>` : '';
  el.regionInfo.innerHTML = `
    <strong>${escapeHtml(titleText)}</strong> (${escapeHtml(idBadge)}${symBadge})<br>
    <span class="mono">${Number(info.face_count || 0).toLocaleString()}</span> tris · <span class="mono">${escapeHtml(info.area_mm2)} mm&sup2;</span> ·
    Bay <strong>${escapeHtml(amsBayLabel(info.assigned_slot))}</strong> (${escapeHtml(slotObj ? slotObj.name : 'Unknown')})${reasonLine}
  `;

  el.regionRecolorStrip.innerHTML = '';
  el.regionRecolorStrip.hidden = false;
  state.rack.forEach((sp, idx) => {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = `recolor-btn${idx === info.assigned_slot ? ' current' : ''}`;
    const dot = document.createElement('span');
    dot.className = 'mini-dot';
    dot.style.background = safeHexColor(sp.color_hex);
    const lbl = document.createElement('span');
    lbl.textContent = amsBayLabel(idx);
    btn.append(dot, lbl);
    btn.addEventListener('click', async () => {
      pushUndoSnapshot();
      const payload = info.region_id >= 0
        ? { region_id: info.region_id, slot: idx, mirror_symmetry: state.autoSymmetry }
        : { face_indices: [info.face_index], slot: idx };
      try {
        await fetchJson(`/api/session/${state.sessionId}/override`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        await refreshSlotsAndState();
        info.assigned_slot = idx;
        renderRegionInspector(info);
      } catch (err) {
        showToast(`Override failed: ${err.message}`, true);
      }
    });
    el.regionRecolorStrip.appendChild(btn);
  });

  el.siglipBars.innerHTML = '';
  if (info.scores) {
    const entries = Object.entries(info.scores).sort((a, b) => b[1] - a[1]);
    const maxVal = Math.max(0.05, ...entries.map((e) => e[1]));
    for (const [slotStr, score] of entries) {
      const idx = parseInt(slotStr, 10);
      const sp = state.rack[idx];
      if (!sp) continue;
      const pct = Math.min(100, Math.round((score / maxVal) * 100));
      const row = document.createElement('div');
      row.className = 'siglip-row';
      const nameEl = document.createElement('span');
      nameEl.textContent = `${amsBayLabel(idx)} ${sp.name.slice(0, 9)}`;
      const trackEl = document.createElement('div');
      trackEl.className = 'siglip-bar-track';
      const fillEl = document.createElement('div');
      fillEl.className = 'siglip-bar-fill';
      fillEl.style.width = `${pct}%`;
      fillEl.style.background = safeHexColor(sp.color_hex);
      trackEl.appendChild(fillEl);
      const scoreEl = document.createElement('span');
      scoreEl.className = 'mono';
      scoreEl.textContent = Number(score).toFixed(2);
      row.append(nameEl, trackEl, scoreEl);
      el.siglipBars.appendChild(row);
    }
  }
}

// ------------------------------------------------------------------
// Event Wiring & Shortcuts
// ------------------------------------------------------------------

function wireEvents() {
  document.querySelectorAll('input[type="range"]').forEach((inp) => {
    inp.addEventListener('input', () => syncRangeProgress(inp));
  });

  // Top bar actions
  el.btnOpenMesh.addEventListener('click', () => el.meshFileInput.click());
  el.meshFileInput.addEventListener('change', () => {
    const f = el.meshFileInput.files?.[0];
    if (f) uploadMeshFile(f);
    el.meshFileInput.value = '';
  });

  el.sampleSelect.addEventListener('change', () => {
    if (el.sampleSelect.value) {
      loadSampleMesh(el.sampleSelect.value, false);
    }
  });

  el.btnLoadProject.addEventListener('click', () => el.projectFileInput.click());
  el.projectFileInput.addEventListener('change', () => {
    const f = el.projectFileInput.files?.[0];
    if (f) loadProjectFile(f);
    el.projectFileInput.value = '';
  });

  el.btnSaveProject.addEventListener('click', () => {
    if (state.sessionId) {
      window.location.href = `/api/session/${state.sessionId}/project.amspaint`;
    }
  });

  el.btnExport3mf.addEventListener('click', () => {
    if (state.sessionId) {
      window.location.href = `/api/session/${state.sessionId}/export.3mf`;
      showToast('Exported Bambu Studio .3mf');
    }
  });

  el.btnShortcuts.addEventListener('click', () => {
    el.shortcutsPopover.hidden = !el.shortcutsPopover.hidden;
  });
  el.btnCloseShortcuts.addEventListener('click', () => {
    el.shortcutsPopover.hidden = true;
  });
  if (el.btnThemeToggle) {
    el.btnThemeToggle.addEventListener('click', () => {
      applyTheme(currentTheme() === 'dark' ? 'light' : 'dark');
    });
  }
  window.addEventListener('message', (ev) => {
    if (ev.origin !== window.location.origin) return;
    if (ev.data && ev.data.type === 'booyaka:theme') {
      applyTheme(ev.data.theme, { persist: false, broadcast: false });
    }
  });
  if (window.matchMedia) {
    window.matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => {
      if (!document.documentElement.dataset.theme) {
        syncThemeUI();
        applySceneTheme();
        if (state.lastSwapSummary) renderSwapHistogram(state.lastSwapSummary);
      }
    });
  }

  // Left CAD dock
  el.dockToolButtons.forEach((btn) => {
    btn.addEventListener('click', () => setActiveTool(btn.dataset.tool));
  });
  el.btnUndo.addEventListener('click', performUndo);
  el.btnRedo.addEventListener('click', performRedo);
  el.btnWireframe.addEventListener('click', () => {
    state.wireframe = !state.wireframe;
    el.btnWireframe.classList.toggle('active', state.wireframe);
    if (wireMesh) wireMesh.visible = state.wireframe;
  });
  el.btnTurntable.addEventListener('click', () => {
    state.turntable = !state.turntable;
    el.btnTurntable.classList.toggle('active', state.turntable);
  });
  el.btnPlate.addEventListener('click', () => {
    state.showPlate = !state.showPlate;
    el.btnPlate.classList.toggle('active', state.showPlate);
    if (plateGroup) plateGroup.visible = state.showPlate;
  });
  el.btnResetView.addEventListener('click', () => fitCameraView('iso'));
  el.camIso.addEventListener('click', () => fitCameraView('iso'));
  el.camTop.addEventListener('click', () => fitCameraView('top'));
  el.camFront.addEventListener('click', () => fitCameraView('front'));
  el.camSide.addEventListener('click', () => fitCameraView('side'));
  el.shadingBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.shadingMode = btn.dataset.shading;
      el.shadingBtns.forEach((b) => b.classList.toggle('active', b === btn));
      recolorGeometryFaces();
      setStatusHint(`Shading: ${btn.textContent}`);
    });
  });

  // Contextual tool controls
  el.fillAngle.addEventListener('input', () => {
    state.fillAngleDeg = parseInt(el.fillAngle.value, 10);
    el.fillAngleVal.innerHTML = `${state.fillAngleDeg}&deg;`;
  });
  el.fillSameColor.addEventListener('change', () => {
    state.fillSameColor = el.fillSameColor.checked;
  });
  el.brushRadius.addEventListener('input', () => {
    state.brushRadius = parseFloat(el.brushRadius.value);
    el.brushRadiusVal.textContent = `${state.brushRadius.toFixed(1)} mm`;
  });
  el.heightZMin.addEventListener('input', updateHeightBandVisual);
  el.heightZMax.addEventListener('input', updateHeightBandVisual);
  el.btnApplyHeight.addEventListener('click', applyHeightRangePaint);

  // Z-Layer clipping scrubber
  el.clipRange.addEventListener('input', () => {
    const lh = parseFloat(el.sliderLayerHeight.value || '0.20');
    applyLayerClip(parseInt(el.clipRange.value, 10), parseInt(el.clipRange.max, 10), lh);
  });
  el.btnClipReset.addEventListener('click', resetClipToTop);

  // Swap histogram hover
  el.swapHistogram.addEventListener('mousemove', (ev) => {
    const profile = state.lastSwapSummary?.after_stats?.layer_swap_profile;
    if (!profile || !profile.length) return;
    const rect = el.swapHistogram.getBoundingClientRect();
    const frac = Math.max(0, Math.min(0.9999, (ev.clientX - rect.left) / rect.width));
    const bin = Math.floor(frac * profile.length);
    const totalLayers = state.lastSwapSummary.after_stats.total_layers || profile.length;
    const layerNum = Math.max(1, Math.min(totalLayers, Math.round(frac * totalLayers) + 1));
    const lh = state.lastSwapSummary.after_stats.layer_height_mm || 0.2;
    el.histHoverReadout.textContent = `L${layerNum} (${(layerNum * lh).toFixed(1)}mm) · ${profile[bin]} spools`;
  });
  el.swapHistogram.addEventListener('mouseleave', () => {
    el.histHoverReadout.textContent = 'Hover layers';
  });

  // Rack controls
  el.rackPresetBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      applyRackSize(parseInt(btn.dataset.slots, 10));
    });
  });
  el.btnAddSpool.addEventListener('click', async () => {
    if (state.rack.length >= 16 || !state.presets.length) return;
    const p = state.presets[state.rack.length % state.presets.length];
    state.rack.push({
      slot_index: state.rack.length,
      name: p.name,
      color_hex: p.color_hex,
      filament_type: p.filament_type,
      vendor: p.vendor,
      filament_settings_id: p.filament_settings_id,
      preset_id: p.id,
      prompt: '',
      nozzle_temp_c: p.nozzle_temp_c,
      bed_temp_c: p.bed_temp_c,
      flush_multiplier: p.flush_multiplier,
    });
    renderSpoolRack();
    renderPartsList();
    await pushRackToSession();
  });
  el.btnRemoveSpool.addEventListener('click', async () => {
    if (state.rack.length <= 1) return;
    state.rack.pop();
    if (state.brushSlot >= state.rack.length) state.brushSlot = state.rack.length - 1;
    renderSpoolRack();
    renderPartsList();
    recolorGeometryFaces();
    await pushRackToSession();
  });
  el.btnRackPresets.addEventListener('click', async () => {
    el.rackPopover.hidden = !el.rackPopover.hidden;
    if (!el.rackPopover.hidden) {
      if (!el.rackPresetName.value && state.meshMeta) {
        el.rackPresetName.value = `${el.meshBadge.textContent.replace(/\.[^.]+$/, '')} AMS`;
      }
      await refreshSavedRacksPopover();
    }
  });
  el.btnSaveRack.addEventListener('click', async () => {
    const rawName = (el.rackPresetName.value || '').trim() || 'Custom AMS';
    await fetchJson('/api/racks', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name: rawName, slots: state.rack }),
    });
    el.rackPresetName.value = '';
    await refreshSavedRacksPopover();
    showToast(`Saved rack "${rawName}"`);
  });

  // Auto-Paint & Optimizers
  if (el.btnAutoSpools) {
    el.btnAutoSpools.addEventListener('click', autoPickSpoolsFromTexture);
  }
  el.paintModeBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.disabled) return;
      setPaintMode(btn.dataset.mode);
    });
  });
  if (el.chkSubdivideEdges) {
    el.chkSubdivideEdges.addEventListener('change', () => {
      state.subdivideEdges = el.chkSubdivideEdges.checked;
    });
  }
  el.viewPresetBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.numViews = parseInt(btn.dataset.views, 10);
      el.viewPresetBtns.forEach((b) => {
        const active = b === btn;
        b.classList.toggle('active', active);
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
    });
  });
  el.painterEngineBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      state.matcherBackend = btn.dataset.engine || 'auto';
      el.painterEngineBtns.forEach((b) => {
        const active = b === btn;
        b.classList.toggle('active', active);
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
      updateAutopaintMeta();
    });
  });
  if (el.lifterBackendSelect) {
    el.lifterBackendSelect.addEventListener('change', () => {
      state.lifterBackend = el.lifterBackendSelect.value || 'auto';
    });
  }
  if (el.sliderFlushMultiplier) {
    el.sliderFlushMultiplier.addEventListener('input', () => {
      const val = parseFloat(el.sliderFlushMultiplier.value);
      state.flushMultiplier = val;
      if (el.flushMultiplierVal) {
        el.flushMultiplierVal.textContent = `${val.toFixed(2)}x`;
      }
      scheduleFlushMatrixUpdate({ multiplier: val });
    });
  }
  el.flushMetricBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const metric = btn.dataset.metric || 'ciede2000';
      syncFlushMetricButtons(metric);
      updateFlushMatrix({ metric });
    });
  });
  if (el.btnFlushReset) {
    el.btnFlushReset.addEventListener('click', () => {
      updateFlushMatrix({ reset_override: true });
    });
  }
  if (el.chkAutoSymmetry) {
    el.chkAutoSymmetry.addEventListener('change', () => {
      state.autoSymmetry = Boolean(el.chkAutoSymmetry.checked);
    });
  }
  el.btnAutoPaint.addEventListener('click', () => startAutoPaint(false));
  if (el.btnRecolorize) {
    el.btnRecolorize.addEventListener('click', () => startAutoPaint(true));
  }

  el.sliderPurge.addEventListener('input', () => {
    el.sliderPurgeVal.textContent = `${el.sliderPurge.value}%`;
    scheduleOptimize(false);
  });
  el.sliderLayerHeight.addEventListener('input', () => {
    el.layerHeightVal.textContent = `${Number(el.sliderLayerHeight.value).toFixed(2)}mm`;
    resetClipToTop();
    scheduleOptimize(false);
  });
  el.sliderMinFaces.addEventListener('input', () => {
    el.minFacesVal.textContent = el.sliderMinFaces.value;
    scheduleOptimize(false);
  });
  el.sliderFlushGrams.addEventListener('input', () => {
    el.flushGramsVal.textContent = `${Number(el.sliderFlushGrams.value).toFixed(2)} g`;
    scheduleOptimize(false);
  });
  el.btnResetRaw.addEventListener('click', () => {
    pushUndoSnapshot();
    runOptimize(true);
  });

  // Canvas pointer & paint interaction
  let downPos = { x: 0, y: 0 };
  el.canvas.addEventListener('pointerdown', (ev) => {
    downPos = { x: ev.clientX, y: ev.clientY };
    if (ev.button !== 0 || !mainMesh) return;

    if (state.tool === 'brush') {
      const hit = raycastMesh(ev);
      if (hit) {
        controls.enabled = false;
        state.isBrushing = true;
        state.brushChangedFaces.clear();
        pushUndoSnapshot();
        applyBrushAtPoint(hit.point);
      }
    }
  });

  el.canvas.addEventListener('pointermove', (ev) => {
    if (!mainMesh) return;
    const hit = raycastMesh(ev);
    updateSurfaceCursor(hit);
    if (state.isBrushing && state.tool === 'brush' && hit) {
      applyBrushAtPoint(hit.point);
    } else if (state.tool === 'select' && state.faceRegions) {
      const nextHover = hit ? state.faceRegions[hit.faceIndex] : -1;
      if (nextHover !== state.hoverRegionId) {
        state.hoverRegionId = nextHover;
        recolorGeometryFaces();
      }
    }
  });

  window.addEventListener('pointerup', async (ev) => {
    if (state.isBrushing) {
      state.isBrushing = false;
      controls.enabled = true;
      await commitBrushStroke();
      return;
    }

    if (ev.target !== el.canvas || ev.button !== 0 || !mainMesh) return;
    const moved = Math.hypot(ev.clientX - downPos.x, ev.clientY - downPos.y);
    if (moved > 5) return;

    const hit = raycastMesh(ev);
    if (!hit) {
      if (state.tool === 'select' && state.selectedRegionId >= 0) {
        state.selectedRegionId = -1;
        renderPartsList();
        recolorGeometryFaces();
        el.regionSummaryTag.textContent = state.regions.length ? `${state.regions.length} parts` : '--';
        el.regionInfo.textContent = 'Click any triangle in Select mode or hover a detected part above to inspect and recolor.';
        el.regionRecolorStrip.hidden = true;
        el.siglipBars.innerHTML = '';
      }
      return;
    }
    if (state.tool === 'fill') {
      await applySmartFillAtFace(hit.faceIndex);
    } else if (state.tool === 'eyedropper') {
      const picked = state.faceSlots[hit.faceIndex];
      setActiveSpool(picked);
      setStatusHint(`Sampled ${amsBayLabel(picked)} (${state.rack[picked]?.name || ''})`);
    } else if (state.tool === 'select') {
      await inspectHitFace(hit.faceIndex, ev.altKey);
    }
  });

  el.canvas.addEventListener('pointerleave', () => {
    if (cursorRing) cursorRing.visible = false;
    if (state.hoverRegionId >= 0) {
      state.hoverRegionId = -1;
      recolorGeometryFaces();
    }
  });

  // Drag & drop files onto viewport
  el.viewportArea.addEventListener('dragover', (ev) => {
    ev.preventDefault();
    el.dragOverlay.hidden = false;
  });
  el.viewportArea.addEventListener('dragleave', (ev) => {
    if (ev.target === el.dragOverlay) el.dragOverlay.hidden = true;
  });
  el.viewportArea.addEventListener('drop', (ev) => {
    ev.preventDefault();
    el.dragOverlay.hidden = true;
    const f = ev.dataTransfer?.files?.[0];
    if (!f) return;
    if (f.name.toLowerCase().endsWith('.amspaint') || f.name.toLowerCase().endsWith('.json')) {
      loadProjectFile(f);
    } else {
      uploadMeshFile(f);
    }
  });

  // Keyboard shortcuts
  window.addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') {
      let handled = false;
      if (el.shortcutsPopover && !el.shortcutsPopover.hidden) {
        el.shortcutsPopover.hidden = true;
        handled = true;
      }
      if (el.rackPopover && !el.rackPopover.hidden) {
        el.rackPopover.hidden = true;
        handled = true;
      }
      const activeTag = (document.activeElement?.tagName || '').toLowerCase();
      if (!handled && (activeTag === 'input' || activeTag === 'textarea' || activeTag === 'select')) {
        document.activeElement.blur();
      }
      return;
    }
    if ((ev.ctrlKey || ev.metaKey) && ev.key === 'Enter') {
      if (el.btnAutoPaint && !el.btnAutoPaint.disabled) {
        ev.preventDefault();
        el.btnAutoPaint.click();
      }
      return;
    }

    const tag = (ev.target?.tagName || '').toLowerCase();
    if (tag === 'input' || tag === 'textarea' || tag === 'select') return;

    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'z') {
      ev.preventDefault();
      if (ev.shiftKey) performRedo();
      else performUndo();
      return;
    }
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === 'y') {
      ev.preventDefault();
      performRedo();
      return;
    }

    if (ev.key === '/') {
      ev.preventDefault();
      if (state.paintMode === 'ai' && el.paintStylePrompt) {
        if (el.autoPaintSection) el.autoPaintSection.open = true;
        el.paintStylePrompt.focus();
      } else {
        const firstPrompt = el.spoolList?.querySelector('.spool-prompt');
        if (firstPrompt) firstPrompt.focus();
      }
      return;
    }
    if (ev.key === '?') {
      ev.preventDefault();
      if (el.shortcutsPopover) el.shortcutsPopover.hidden = !el.shortcutsPopover.hidden;
      return;
    }

    const k = ev.key.toLowerCase();
    if (k === 'v') setActiveTool('select');
    else if (k === 'f') setActiveTool('fill');
    else if (k === 'b') setActiveTool('brush');
    else if (k === 'h') setActiveTool('height');
    else if (k === 'i') setActiveTool('eyedropper');
    else if (k === 'w') el.btnWireframe.click();
    else if (k === 't') el.btnTurntable.click();
    else if (k === 'g') el.btnPlate.click();
    else if (k === 'r') fitCameraView('iso');
    else if (k === '[') {
      state.brushRadius = Math.max(1, state.brushRadius - 1);
      el.brushRadius.value = String(state.brushRadius);
      el.brushRadiusVal.textContent = `${state.brushRadius.toFixed(1)} mm`;
      syncRangeProgress(el.brushRadius);
    } else if (k === ']') {
      state.brushRadius = Math.min(25, state.brushRadius + 1);
      el.brushRadius.value = String(state.brushRadius);
      el.brushRadiusVal.textContent = `${state.brushRadius.toFixed(1)} mm`;
      syncRangeProgress(el.brushRadius);
    } else if (k >= '1' && k <= '9') {
      const idx = parseInt(k, 10) - 1;
      if (idx < state.rack.length) setActiveSpool(idx);
    }
  });
}

// ------------------------------------------------------------------
// Boot
// ------------------------------------------------------------------

syncThemeUI();
syncAllRanges();
setupStudioScene();
wireEvents();
setActiveTool('select');
loadEnvironmentAndCatalog().catch((err) => {
  showToast(`Startup error: ${err.message}`, true);
});
