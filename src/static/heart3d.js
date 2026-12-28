import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

const MODEL_URL = '/static/models/heart.glb';
const DEFAULT_CAMERA_POS = new THREE.Vector3(0.32, 0.22, 2.02);

const SHELL_PARTS = new Set([
  'LeftVentricle',
  'RightVentricle',
  'Atria',
  'AortaArch',
  'PulmonaryArtery',
  'VenaCava'
]);

const FEATURE_ID_LABELS = {
  HighBP: 'Tensi Tinggi',
  HighChol: 'Kolesterol Tinggi',
  Smoker: 'Perokok',
  Diabetes: 'Diabetes',
  BMI: 'BMI',
  PhysActivity: 'Aktivitas Fisik',
  Age: 'Usia',
  Stroke: 'Riwayat Stroke',
  GenHlth: 'Kesehatan Umum',
  DiffWalk: 'Sulit Berjalan'
};

const CORONARY_FLOW_PATHS = [
  [
    [0.08, 0.14, 0.22],
    [0.12, 0.02, 0.27],
    [0.16, -0.12, 0.28],
    [0.19, -0.25, 0.25],
    [0.21, -0.36, 0.18]
  ],
  [
    [0.09, 0.14, 0.21],
    [0.22, 0.12, 0.14],
    [0.29, 0.06, 0.01],
    [0.27, -0.02, -0.12]
  ],
  [
    [-0.08, 0.15, 0.21],
    [-0.22, 0.09, 0.15],
    [-0.27, 0.00, 0.03],
    [-0.22, -0.12, -0.08]
  ]
];

const SOLID_CALLOUTS = [
  { key: 'AortaArch', anchor: [-0.01, 0.44, 0.04], side: 'left', slotY: 0.16 },
  { key: 'Atria', anchor: [-0.21, 0.21, 0.05], side: 'left', slotY: 0.46 },
  { key: 'RightVentricle', anchor: [-0.14, -0.09, 0.20], side: 'left', slotY: 0.76 },
  { key: 'CoronaryArteries', anchor: [0.15, 0.06, 0.26], side: 'right', slotY: 0.26 },
  { key: 'IschemicZone', anchor: [0.16, -0.22, 0.22], side: 'right', slotY: 0.64 }
];

const XRAY_CALLOUTS = [
  { key: 'AortaArch', anchor: [-0.01, 0.44, 0.04], side: 'left', slotY: 0.15 },
  { key: 'HeartValves', anchor: [-0.03, 0.15, 0.05], side: 'left', slotY: 0.45 },
  { key: 'InnerChambers', anchor: [-0.06, -0.07, 0.09], side: 'left', slotY: 0.76 },
  { key: 'PlaqueDeposits', anchor: [0.15, 0.04, 0.26], side: 'right', slotY: 0.26 },
  { key: 'IschemicZone', anchor: [0.16, -0.22, 0.22], side: 'right', slotY: 0.64 }
];

const FOCUS_TARGETS = {
  AortaArch: { center: [0.02, 0.40, -0.04], offset: [0.42, 0.26, 0.88] },
  Atria: { center: [-0.08, 0.22, -0.06], offset: [-0.52, 0.24, 0.82] },
  RightVentricle: { center: [-0.08, -0.06, 0.12], offset: [-0.46, 0.12, 0.86] },
  LeftVentricle: { center: [0.12, -0.10, 0.08], offset: [0.46, 0.12, 0.90] },
  PulmonaryArtery: { center: [0.02, 0.30, 0.06], offset: [-0.36, 0.24, 0.86] },
  VenaCava: { center: [-0.20, 0.22, -0.06], offset: [-0.62, 0.16, 0.78] },
  CoronaryArteries: { center: [0.08, -0.04, 0.18], offset: [0.32, 0.12, 0.92] },
  PlaqueDeposits: { center: [0.08, -0.02, 0.18], offset: [0.34, 0.14, 0.88] },
  InnerChambers: { center: [0.04, -0.08, 0.06], offset: [0.22, 0.10, 0.92] },
  HeartValves: { center: [-0.02, 0.15, 0.02], offset: [0.26, 0.32, 0.78] },
  IschemicZone: { center: [0.14, -0.18, 0.16], offset: [0.46, 0.08, 0.82] }
};

function clamp(val, min, max) {
  return Math.min(max, Math.max(min, val));
}

function num(val, fallback) {
  const n = Number(val);
  return Number.isFinite(n) ? n : fallback;
}

function computeClinicalMetrics(payload, result) {
  const input = (result && result.input) || payload || {};
  const consensus = (result && result.consensus) || {};
  const avgProb = clamp(num(consensus.avg_prob ?? consensus.avg_probability, 0), 0, 1);
  const votes = num(consensus.high_risk_votes, 0);

  let riskLevel = 'idle';
  if (result && result.consensus) {
    if (votes >= 2 || avgProb >= 0.55) {
      riskLevel = 'high';
    } else if (votes === 1 || avgProb >= 0.30) {
      riskLevel = 'moderate';
    } else {
      riskLevel = 'low';
    }
  }

  const bpmMap = { idle: 64, low: 65, moderate: 88, high: 118 };
  const bpm = result && result.consensus
    ? Math.round(bpmMap[riskLevel] + avgProb * 8)
    : bpmMap.idle;

  const highChol = num(input.HighChol, 0) > 0 ? 1 : 0;
  const smoker = num(input.Smoker, 0) > 0 ? 1 : 0;
  const highBp = num(input.HighBP, 0) > 0 ? 1 : 0;
  const diabetesVal = num(input.Diabetes, 0);
  const diabetes = clamp(diabetesVal / 2, 0, 1);
  const bmi = num(input.BMI, 24);
  const bmiFactor = clamp((bmi - 24) / 14, 0, 1);
  const inactive = num(input.PhysActivity, 1) <= 0 ? 1 : 0;

  const vascularLoad = clamp(
    0.26 * highChol + 0.24 * smoker + 0.20 * diabetes + 0.18 * bmiFactor + 0.12 * inactive,
    0,
    1
  );
  const bpStrain = clamp(0.65 * highBp + 0.35 * avgProb, 0, 1);
  const ischemiaSeverity = clamp(vascularLoad * 0.58 + avgProb * 0.42, 0, 1);
  const flowSpeed = clamp(1.08 - vascularLoad * 0.72, 0.22, 1.15);

  const explanations = (result && result.explanations && result.explanations.xgboost) || [];
  const xaiMap = {};
  explanations.forEach((item) => {
    if (item && item.feature) {
      xaiMap[item.feature] = item;
    }
  });

  return {
    riskLevel,
    avgProb,
    bpm,
    vascularLoad,
    bpStrain,
    ischemiaSeverity,
    flowSpeed,
    highBp,
    highChol,
    smoker,
    diabetesVal,
    bmi,
    inactive,
    input,
    xaiMap
  };
}

function collectActiveDrivers(st) {
  const drivers = [];
  if (st.highChol) drivers.push('Kolesterol tinggi');
  if (st.smoker) drivers.push('Perokok');
  if (st.diabetesVal === 2) drivers.push('Diabetes');
  else if (st.diabetesVal === 1) drivers.push('Prediabetes');
  if (st.highBp) drivers.push('Tensi tinggi');
  if (st.bmi >= 30) drivers.push(`BMI ${st.bmi.toFixed(1)}`);
  else if (st.bmi >= 25) drivers.push(`BMI ${st.bmi.toFixed(1)}`);
  if (st.inactive) drivers.push('Kurang aktivitas fisik');
  return drivers;
}

function describePart(partName, st) {
  const drivers = collectActiveDrivers(st);
  const vPct = Math.round(st.vascularLoad * 100);
  const rPct = (st.avgProb * 100).toFixed(1);
  const isHighRisk = st.riskLevel === 'high' || st.vascularLoad >= 0.55;
  const isModRisk = !isHighRisk && (st.riskLevel === 'moderate' || st.vascularLoad >= 0.28 || st.highBp);

  const baseInfo = {
    AortaArch: {
      title: 'Aorta',
      features: ['HighBP', 'Age', 'Stroke'],
      shortSub: st.highBp ? 'Beban Hipertensi' : 'Tekanan Normal',
      severity: st.highBp ? (isHighRisk ? 'crimson' : 'amber') : 'sage',
      badge: st.highBp ? 'Tensi Tinggi' : 'Normal',
      indication: st.highBp ? 'Beban tekanan sistolik tinggi' : 'Tekanan aorta normal',
      why: st.highBp ? 'Ekspansi aorta melebar menahan afterload.' : 'Elastisitas dinding aorta stabil.'
    },
    CoronaryArteries: {
      title: 'Arteri Koroner',
      features: ['HighChol', 'Smoker', 'Diabetes', 'BMI'],
      shortSub: vPct >= 55 ? `Stenosis ${vPct}%` : (vPct >= 28 ? `Plak Awal ${vPct}%` : 'Aliran Lancar'),
      severity: vPct >= 55 ? 'crimson' : (vPct >= 28 ? 'amber' : 'sage'),
      badge: vPct >= 55 ? 'Risiko PJK' : (vPct >= 28 ? 'Waspada' : 'Lancar'),
      indication: vPct >= 55 ? 'Penyempitan koroner (aterosklerosis)' : (vPct >= 28 ? 'Penumpukan plak awal' : 'Perfusi koroner lancar'),
      why: drivers.length ? `Aliran distal melambat di sekitar plak (${drivers.slice(0, 2).join(', ')}).` : 'Aliran partikel darah merata.'
    },
    PlaqueDeposits: {
      title: 'Plak Koroner',
      features: ['HighChol', 'Smoker', 'Diabetes', 'BMI'],
      shortSub: vPct >= 55 ? `Plak Tebal (${vPct}%)` : (vPct >= 14 ? 'Plak Ringan' : 'Bersih'),
      severity: vPct >= 55 ? 'crimson' : (vPct >= 14 ? 'amber' : 'sage'),
      badge: vPct >= 55 ? 'Sumbatan' : (vPct >= 14 ? 'Akumulasi' : 'Bersih'),
      indication: vPct >= 55 ? 'Risiko penyumbatan koroner (PJK)' : (vPct >= 14 ? 'Akumulasi lipid ringan' : 'Bebas sumbatan plak'),
      why: vPct >= 14 ? `Nodul plak mempersempit jalur LAD, LCx, & RCA.` : 'Tidak ada deposit plak koroner.'
    },
    IschemicZone: {
      title: st.ischemiaSeverity >= 0.25 ? 'Zona Iskemia' : 'Ventrikel Kiri',
      features: ['HighChol', 'HighBP', 'Smoker', 'GenHlth'],
      shortSub: st.ischemiaSeverity >= 0.55 ? 'Suplai O2 Turun' : (st.ischemiaSeverity >= 0.25 ? 'Beban Awal' : 'Pompa Stabil'),
      severity: st.ischemiaSeverity >= 0.55 ? 'crimson' : (st.ischemiaSeverity >= 0.25 ? 'amber' : 'sage'),
      badge: st.ischemiaSeverity >= 0.55 ? 'Iskemia' : (st.ischemiaSeverity >= 0.25 ? 'Terbebani' : 'Sehat'),
      indication: st.ischemiaSeverity >= 0.55 ? 'Iskemia miokardium (hipoksia)' : (st.ischemiaSeverity >= 0.25 ? 'Stres suplai oksigen awal' : 'Otot LV teroksigenasi baik'),
      why: st.ischemiaSeverity >= 0.25 ? `Pasokan darah koroner turun (beban ${vPct}%, risiko ${rPct}%).` : 'Suplai oksigen otot jantung cukup.'
    },
    InnerChambers: {
      title: 'Rongga Bilik Dalam',
      features: ['HighBP', 'GenHlth', 'PhysActivity', 'BMI'],
      shortSub: isHighRisk ? 'Kongesti · EF Turun' : (isModRisk ? 'Beban Sedang' : 'Pompa Efisien'),
      severity: isHighRisk ? 'crimson' : (isModRisk ? 'amber' : 'sage'),
      badge: isHighRisk ? 'Kongesti' : (isModRisk ? 'Beban' : 'Efisien'),
      indication: isHighRisk ? 'Dilatasi kongestif & pompa melemah' : (isModRisk ? 'Peningkatan volume bilik' : 'Daya pompa bilik normal'),
      why: isHighRisk ? `Rongga membesar & kontraksi dangkal pada ${st.bpm} BPM.` : 'Kontraksi sistol–diastol dalam & teratur.'
    },
    HeartValves: {
      title: 'Katup Jantung',
      features: ['HighBP', 'Age', 'Stroke'],
      shortSub: isHighRisk ? 'Katup Tegang' : (st.highBp ? 'Beban Tekanan' : 'Normal'),
      severity: isHighRisk ? 'crimson' : (st.highBp ? 'amber' : 'sage'),
      badge: isHighRisk ? 'Tegang' : (st.highBp ? 'Tertekan' : 'Normal'),
      indication: isHighRisk || st.highBp ? 'Beban tekanan mekanis pada katup' : 'Katup membuka–menutup normal',
      why: isHighRisk || st.highBp ? 'Bukaan katup menyempit menahan tekanan tinggi.' : 'Aliran satu arah antar bilik sinkron.'
    },
    RightVentricle: {
      title: 'Ventrikel Kanan',
      features: ['PhysActivity', 'BMI', 'GenHlth'],
      shortSub: isHighRisk ? `Ritme ${st.bpm} BPM` : 'Aliran Paru Normal',
      severity: isHighRisk ? 'amber' : 'sage',
      badge: isHighRisk ? 'Terbebani' : 'Normal',
      indication: isHighRisk ? 'Frekuensi pompa paru meningkat' : 'Sirkulasi paru normal',
      why: isHighRisk ? `Memompa cepat (${st.bpm} BPM) ikuti beban sistemik.` : 'Irama pompa menuju paru stabil.'
    },
    LeftVentricle: {
      title: 'Ventrikel Kiri',
      features: ['HighBP', 'Age', 'GenHlth'],
      shortSub: st.highBp ? 'Hipertrofi Ringan' : 'Pompa Stabil',
      severity: isHighRisk ? 'crimson' : (st.highBp ? 'amber' : 'sage'),
      badge: isHighRisk ? 'Beban Berat' : (st.highBp ? 'Hipertensi' : 'Normal'),
      indication: st.highBp ? 'Beban dinding otot (afterload tinggi)' : 'Kontraksi ventrikel kiri stabil',
      why: st.highBp ? 'Dinding otot menegang melawan tekanan tinggi.' : 'Pemompaan sistemik ke aorta normal.'
    },
    Atria: {
      title: 'Atrium Kanan & Kiri',
      features: ['Age', 'Stroke', 'HighBP'],
      shortSub: isHighRisk ? `${st.bpm} BPM` : 'Pengisian Stabil',
      severity: isHighRisk ? 'amber' : 'sage',
      badge: isHighRisk ? 'Cepat' : 'Normal',
      indication: isHighRisk ? 'Waktu pengisian atrium memendek' : 'Sinkronisasi atrium normal',
      why: isHighRisk ? `Siklus pengisian cepat pada ${st.bpm} BPM.` : 'Pengisian darah ke bilik teratur.'
    },
    PulmonaryArtery: {
      title: 'Arteri Pulmonalis',
      features: ['PhysActivity', 'Smoker', 'BMI'],
      shortSub: 'Jalur Paru',
      severity: 'sage',
      badge: 'Normal',
      indication: 'Jalur oksigenasi paru',
      why: 'Menyalurkan darah dari ventrikel kanan ke paru.'
    },
    VenaCava: {
      title: 'Vena Cava',
      features: ['DiffWalk', 'PhysActivity', 'GenHlth'],
      shortSub: 'Aliran Balik',
      severity: 'sage',
      badge: 'Normal',
      indication: 'Aliran balik vena sistemik',
      why: 'Mengalirkan darah balik tubuh ke atrium kanan.'
    }
  };

  const entry = baseInfo[partName] || baseInfo.LeftVentricle;
  const chips = entry.features.map((fname) => {
    const label = FEATURE_ID_LABELS[fname] || fname;
    const val = st.input && Object.prototype.hasOwnProperty.call(st.input, fname)
      ? st.input[fname]
      : null;
    const xai = st.xaiMap ? st.xaiMap[fname] : null;
    const valStr = val !== null ? `${label}=${val}` : label;
    if (xai && Number.isFinite(Number(xai.value))) {
      const v = Number(xai.value);
      return `${valStr} (${v >= 0 ? '+' : ''}${v.toFixed(3)})`;
    }
    return valStr;
  });

  return {
    title: entry.title,
    shortSub: entry.shortSub,
    severity: entry.severity,
    badge: entry.badge,
    indication: entry.indication,
    why: entry.why,
    featuresStr: chips.join(' · ')
  };
}

function atrialPulse(phase) {
  const p = (phase + 0.16) % 1;
  if (p < 0.22) {
    return Math.sin((p / 0.22) * Math.PI);
  }
  return 0;
}

function ventricularPulse(phase) {
  if (phase < 0.11) {
    return Math.sin((phase / 0.11) * (Math.PI * 0.5));
  }
  if (phase < 0.36) {
    const t = (phase - 0.11) / 0.25;
    return Math.cos(t * (Math.PI * 0.5));
  }
  return -0.08 * Math.sin(((phase - 0.36) / 0.64) * Math.PI);
}

function createHeartViewport(opts) {
  const stage = document.getElementById(opts.stageId);
  const canvas = document.getElementById(opts.canvasId);
  if (!stage || !canvas) {
    return null;
  }

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      powerPreference: 'high-performance'
    });
  } catch (err) {
    const fallback = stage.querySelector('[data-heart-status]');
    if (fallback) {
      fallback.textContent = 'WebGL tidak tersedia di browser ini.';
      fallback.hidden = false;
    }
    return null;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(35, 1, 0.1, 30);
  camera.position.copy(DEFAULT_CAMERA_POS);

  const focusCamera = new THREE.PerspectiveCamera(34, 150 / 116, 0.05, 20);

  const controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  controls.dampingFactor = 0.07;
  controls.enablePan = false;
  controls.minDistance = 1.25;
  controls.maxDistance = 4.2;
  controls.autoRotate = true;
  controls.autoRotateSpeed = 0.5;

  controls.addEventListener('start', () => {
    controls.autoRotate = false;
  });

  const hemiLight = new THREE.HemisphereLight(0xd8e0ee, 0x161a21, 0.9);
  scene.add(hemiLight);

  const keyLight = new THREE.DirectionalLight(0xf3f6fc, 1.45);
  keyLight.position.set(2.4, 2.8, 3.2);
  scene.add(keyLight);

  const rimLight = new THREE.DirectionalLight(0x8592a6, 0.8);
  rimLight.position.set(-2.6, 1.2, -2.4);
  scene.add(rimLight);

  const fillLight = new THREE.DirectionalLight(0xb8c2d4, 0.45);
  fillLight.position.set(0.0, -2.2, 1.8);
  scene.add(fillLight);

  const heartRoot = new THREE.Group();
  scene.add(heartRoot);

  const parts = {};
  const solidMaterials = new Map();
  const xrayShellMat = new THREE.MeshPhysicalMaterial({
    color: 0x8592a6,
    roughness: 0.42,
    metalness: 0.05,
    transparent: true,
    opacity: 0.16,
    depthWrite: false,
    side: THREE.FrontSide
  });
  const xrayShellEdgeMat = new THREE.MeshBasicMaterial({
    color: 0x627086,
    wireframe: true,
    transparent: true,
    opacity: 0.10,
    depthWrite: false
  });
  const xrayVesselMat = new THREE.MeshStandardMaterial({
    color: 0xbf6b6e,
    roughness: 0.4,
    transparent: true,
    opacity: 0.88
  });
  const dimFocusMat = new THREE.MeshStandardMaterial({
    color: 0x454d5c,
    roughness: 0.6,
    transparent: true,
    opacity: 0.11,
    depthWrite: false
  });

  let viewMode = 'solid';
  let showLabels = true;
  let selectedPart = null;
  let state = computeClinicalMetrics({}, null);
  let simStates = { before: null, after: null };
  let phase = 0;
  let lastTime = performance.now();
  let isVisible = true;
  let modelLoaded = false;
  let modelScale = 1;
  let modelOffset = new THREE.Vector3();

  const flowCurves = CORONARY_FLOW_PATHS.map(
    (pts) => new THREE.CatmullRomCurve3(pts.map((p) => new THREE.Vector3(p[0], p[1], p[2])))
  );
  const particlesPerPath = 11;
  const totalParticles = flowCurves.length * particlesPerPath;
  const particleGeo = new THREE.SphereGeometry(0.011, 8, 8);
  const particleMat = new THREE.MeshBasicMaterial({
    color: 0xd8e0ee,
    transparent: true,
    opacity: 0.9
  });
  const flowInstanced = new THREE.InstancedMesh(particleGeo, particleMat, totalParticles);
  flowInstanced.visible = false;
  heartRoot.add(flowInstanced);

  const dummyObj = new THREE.Object3D();
  const tempPos = new THREE.Vector3();
  const projVec = new THREE.Vector3();

  const svgOverlay = stage.querySelector('[data-heart-svg]');
  const calloutsContainer = stage.querySelector('[data-heart-callouts]');
  const inspectBox = stage.querySelector('[data-heart-inspect]');
  const inspectCanvas = stage.querySelector('[data-inspect-canvas]');
  const inspectCtx = inspectCanvas ? inspectCanvas.getContext('2d') : null;
  const statusEl = stage.querySelector('[data-heart-status]');
  let calloutRefs = [];

  if (statusEl) {
    statusEl.textContent = 'Memuat model 3D...';
    statusEl.hidden = false;
  }

  const loader = new GLTFLoader();
  loader.load(
    MODEL_URL,
    (gltf) => {
      const model = gltf.scene;
      const box = new THREE.Box3().setFromObject(model);
      const size = new THREE.Vector3();
      const center = new THREE.Vector3();
      box.getSize(size);
      box.getCenter(center);

      const maxDim = Math.max(size.x, size.y, size.z) || 1;
      const scale = 1.66 / maxDim;
      modelScale = scale;
      model.scale.setScalar(scale);
      model.position.sub(center.multiplyScalar(scale));
      modelOffset.copy(model.position);

      model.traverse((obj) => {
        if (obj.isMesh) {
          const mat = obj.material ? obj.material.clone() : new THREE.MeshStandardMaterial({ color: 0x74292d, roughness: 0.55 });
          if (obj.name === 'IschemicZone' || obj.name === 'PlaqueDeposits' || obj.name === 'InnerChambers') {
            mat.transparent = true;
          }
          obj.material = mat;
          solidMaterials.set(obj, mat);
          obj.userData.partName = obj.name || 'HeartStructure';
          obj.userData.baseColor = mat.color ? mat.color.clone() : new THREE.Color(0x74292d);
          if (obj.name) {
            parts[obj.name] = obj;
          }
          if (SHELL_PARTS.has(obj.name)) {
            const ghostWire = new THREE.Mesh(obj.geometry, xrayShellEdgeMat);
            ghostWire.name = `${obj.name}_XRayWire`;
            ghostWire.visible = false;
            ghostWire.raycast = () => {};
            obj.add(ghostWire);
            obj.userData.xrayWire = ghostWire;
            obj.renderOrder = 2;
          }
        }
      });

      if (parts.InnerChambers) {
        parts.InnerChambers.renderOrder = 1;
      }
      if (parts.HeartValves) {
        parts.HeartValves.renderOrder = 1;
      }
      if (parts.PlaqueDeposits) {
        parts.PlaqueDeposits.renderOrder = 3;
      }

      heartRoot.add(model);
      flowInstanced.scale.setScalar(scale);
      flowInstanced.position.copy(model.position);
      flowInstanced.visible = true;
      modelLoaded = true;

      if (statusEl) {
        statusEl.hidden = true;
      }
      applyViewMode(viewMode);
      updateHud();
    },
    undefined,
    () => {
      if (statusEl) {
        statusEl.textContent = 'Gagal memuat aset heart.glb.';
        statusEl.hidden = false;
      }
    }
  );

  function rebuildCallouts() {
    if (!svgOverlay || !calloutsContainer) {
      return;
    }
    svgOverlay.innerHTML = '';
    calloutsContainer.innerHTML = '';
    calloutRefs = [];

    if (!showLabels || !modelLoaded) {
      svgOverlay.hidden = true;
      calloutsContainer.hidden = true;
      return;
    }
    svgOverlay.hidden = false;
    calloutsContainer.hidden = false;

    const specs = viewMode === 'wireframe' ? XRAY_CALLOUTS : SOLID_CALLOUTS;
    const ns = 'http://www.w3.org/2000/svg';

    specs.forEach((spec) => {
      const partKey = spec.key === 'PlaqueDeposits' && state.vascularLoad < 0.14
        ? 'CoronaryArteries'
        : (spec.key === 'IschemicZone' && state.ischemiaSeverity < 0.25 ? 'LeftVentricle' : spec.key);

      const desc = describePart(partKey, state);

      const line = document.createElementNS(ns, 'polyline');
      line.setAttribute('class', 'heart3d-leader-line' + (selectedPart === partKey ? ' is-active' : ''));
      svgOverlay.appendChild(line);

      const dot = document.createElementNS(ns, 'circle');
      dot.setAttribute('r', '3.5');
      dot.setAttribute('class', `heart3d-leader-dot is-${desc.severity}`);
      svgOverlay.appendChild(dot);

      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `heart3d-callout is-${spec.side}` + (selectedPart === partKey ? ' is-selected' : '');
      btn.dataset.calloutPart = partKey;

      const titleSpan = document.createElement('span');
      titleSpan.className = 'heart3d-callout-title';
      const dotSpan = document.createElement('span');
      dotSpan.className = `heart3d-callout-dot is-${desc.severity}`;
      const textNode = document.createElement('span');
      textNode.textContent = desc.title;
      titleSpan.append(dotSpan, textNode);

      const subSpan = document.createElement('span');
      subSpan.className = 'heart3d-callout-sub';
      subSpan.textContent = desc.shortSub;

      btn.append(titleSpan, subSpan);
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        if (selectedPart === partKey) {
          selectedPart = null;
          formatPartTooltip(null);
        } else {
          selectedPart = partKey;
          formatPartTooltip(partKey);
        }
        rebuildCallouts();
      });

      calloutsContainer.appendChild(btn);
      calloutRefs.push({ spec, partKey, line, dot, btn });
    });

    updateCalloutPositions();
  }

  function updateCalloutPositions() {
    if (!showLabels || !modelLoaded || !calloutRefs.length) {
      return;
    }
    const wrap = canvas.parentElement;
    if (!wrap) {
      return;
    }
    const w = wrap.clientWidth || 400;
    const h = wrap.clientHeight || 490;
    const isNarrow = w < 440;
    const padX = isNarrow ? 8 : 12;

    if (svgOverlay) {
      svgOverlay.setAttribute('viewBox', `0 0 ${w} ${h}`);
    }

    calloutRefs.forEach((item) => {
      const { spec, partKey, line, dot, btn } = item;
      const targetMesh = parts[partKey] || parts.LeftVentricle;
      projVec.set(spec.anchor[0], spec.anchor[1], spec.anchor[2]);
      if (targetMesh) {
        targetMesh.localToWorld(projVec);
      } else {
        projVec.multiplyScalar(modelScale).add(modelOffset);
      }
      projVec.project(camera);

      const ax = (projVec.x * 0.5 + 0.5) * w;
      const ay = (-projVec.y * 0.5 + 0.5) * h;

      const labelY = clamp(spec.slotY * h, 26, h - (inspectBox && !inspectBox.hidden ? 156 : 36));
      const boxW = btn.offsetWidth || (isNarrow ? 116 : 154);

      let boxLeft;
      let edgeX;
      let elbowX;

      if (spec.side === 'left') {
        boxLeft = padX;
        edgeX = boxLeft + boxW;
        elbowX = Math.min(ax - 12, edgeX + 18);
        if (elbowX < edgeX + 6) elbowX = edgeX + 6;
      } else {
        boxLeft = w - padX - boxW;
        edgeX = boxLeft;
        elbowX = Math.max(ax + 12, edgeX - 18);
        if (elbowX > edgeX - 6) elbowX = edgeX - 6;
      }

      btn.style.left = `${Math.round(boxLeft)}px`;
      btn.style.top = `${Math.round(labelY - (btn.offsetHeight || 38) / 2)}px`;

      dot.setAttribute('cx', ax.toFixed(1));
      dot.setAttribute('cy', ay.toFixed(1));
      line.setAttribute(
        'points',
        `${ax.toFixed(1)},${ay.toFixed(1)} ${elbowX.toFixed(1)},${labelY.toFixed(1)} ${edgeX.toFixed(1)},${labelY.toFixed(1)}`
      );
    });
  }

  function applyViewMode(mode) {
    viewMode = mode === 'wireframe' ? 'wireframe' : 'solid';
    stage.querySelectorAll('[data-heart-mode]').forEach((btn) => {
      const active = btn.dataset.heartMode === viewMode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });

    const isXray = viewMode === 'wireframe';

    solidMaterials.forEach((solidMat, mesh) => {
      if (SHELL_PARTS.has(mesh.name)) {
        mesh.material = isXray ? xrayShellMat : solidMat;
        if (mesh.userData.xrayWire) {
          mesh.userData.xrayWire.visible = isXray;
        }
      } else if (mesh.name === 'CoronaryArteries') {
        mesh.material = isXray ? xrayVesselMat : solidMat;
      } else {
        mesh.material = solidMat;
      }
    });

    if (parts.InnerChambers) {
      parts.InnerChambers.visible = isXray;
    }
    if (parts.HeartValves) {
      parts.HeartValves.visible = isXray;
    }
    flowInstanced.visible = modelLoaded;
    updatePathologyVisuals();
    rebuildCallouts();
  }

  function updatePathologyVisuals() {
    if (!modelLoaded) {
      return;
    }
    const isXray = viewMode === 'wireframe';
    const vLoad = state.vascularLoad;
    const isch = state.ischemiaSeverity;
    const severity = clamp(state.avgProb * 0.55 + vLoad * 0.45, 0, 1);

    const shellHealthy = new THREE.Color(0x8592a6);
    const shellHeavy = new THREE.Color(0xa6747a);
    xrayShellMat.color.copy(shellHealthy).lerp(shellHeavy, severity);
    xrayShellEdgeMat.color.copy(shellHealthy).lerp(shellHeavy, severity * 0.85);

    if (parts.CoronaryArteries) {
      const mat = isXray ? xrayVesselMat : solidMaterials.get(parts.CoronaryArteries);
      if (mat) {
        const healthyCol = new THREE.Color(0x9a4246);
        const strainedCol = new THREE.Color(0xc48b5c);
        const blockedCol = new THREE.Color(0xd9484e);
        if (vLoad < 0.5) {
          mat.color.copy(healthyCol).lerp(strainedCol, vLoad * 2);
        } else {
          mat.color.copy(strainedCol).lerp(blockedCol, (vLoad - 0.5) * 2);
        }
      }
    }

    if (parts.PlaqueDeposits && solidMaterials.has(parts.PlaqueDeposits)) {
      const mat = solidMaterials.get(parts.PlaqueDeposits);
      const showPlaque = vLoad >= 0.14;
      parts.PlaqueDeposits.visible = showPlaque;
      if (showPlaque) {
        const intensity = clamp((vLoad - 0.14) / 0.86, 0, 1);
        mat.opacity = isXray ? (0.55 + intensity * 0.45) : (0.45 + intensity * 0.55);
        const earlyPlaque = new THREE.Color(0xbfa06a);
        const severePlaque = new THREE.Color(0xe6bf5a);
        mat.color.copy(earlyPlaque).lerp(severePlaque, intensity);
      }
    }

    if (parts.IschemicZone && solidMaterials.has(parts.IschemicZone)) {
      const mat = solidMaterials.get(parts.IschemicZone);
      const showIsch = isch >= 0.25;
      parts.IschemicZone.visible = showIsch;
      if (showIsch) {
        const strength = clamp((isch - 0.25) / 0.75, 0, 1);
        if (isXray) {
          mat.opacity = 0.26 + strength * 0.44;
          const xMild = new THREE.Color(0x8e4a52);
          const xSevere = new THREE.Color(0xb83746);
          mat.color.copy(xMild).lerp(xSevere, strength);
        } else {
          mat.opacity = 0.24 + strength * 0.68;
          const mildIsch = new THREE.Color(0x462134);
          const deepIsch = new THREE.Color(0x211126);
          mat.color.copy(mildIsch).lerp(deepIsch, strength);
        }
      }
    }

    if (parts.InnerChambers && solidMaterials.has(parts.InnerChambers)) {
      const mat = solidMaterials.get(parts.InnerChambers);
      const calmCol = new THREE.Color(0x3a7d76);
      const modCol = new THREE.Color(0x9e7442);
      const highCol = new THREE.Color(0x8f2230);
      if (severity < 0.45) {
        mat.color.copy(calmCol).lerp(modCol, severity / 0.45);
      } else {
        mat.color.copy(modCol).lerp(highCol, (severity - 0.45) / 0.55);
      }
      mat.opacity = 0.58 + severity * 0.34;
    }

    if (parts.HeartValves && solidMaterials.has(parts.HeartValves)) {
      const mat = solidMaterials.get(parts.HeartValves);
      const cleanValve = new THREE.Color(0xd8e0ee);
      const strainedValve = new THREE.Color(0xc96b5b);
      mat.color.copy(cleanValve).lerp(strainedValve, clamp(state.bpStrain * 0.65 + severity * 0.35, 0, 1));
    }

    if (parts.LeftVentricle && solidMaterials.has(parts.LeftVentricle)) {
      const mat = solidMaterials.get(parts.LeftVentricle);
      const baseCol = parts.LeftVentricle.userData.baseColor || new THREE.Color(0x75292e);
      const strainedLv = new THREE.Color(0x52202a);
      mat.color.copy(baseCol).lerp(strainedLv, isch * 0.72);
    }

    if (vLoad >= 0.55) {
      particleMat.color.setHex(0xd96469);
    } else if (vLoad >= 0.28) {
      particleMat.color.setHex(0xbfa06a);
    } else {
      particleMat.color.setHex(0xd8e0ee);
    }
  }

  function formatPartTooltip(partName) {
    if (!inspectBox) {
      return;
    }
    if (!partName || !showLabels) {
      inspectBox.hidden = true;
      updateCalloutPositions();
      return;
    }

    const desc = describePart(partName, state);
    const titleEl = inspectBox.querySelector('[data-inspect-title]');
    const badgeEl = inspectBox.querySelector('[data-inspect-badge]');
    const indEl = inspectBox.querySelector('[data-inspect-indication]');
    const roleEl = inspectBox.querySelector('[data-inspect-role]');
    const featsEl = inspectBox.querySelector('[data-inspect-features]');

    if (titleEl) titleEl.textContent = desc.title;
    if (badgeEl) {
      badgeEl.textContent = desc.badge;
      badgeEl.className = 'badge ' + (
        desc.severity === 'crimson' ? 'badge-high'
          : (desc.severity === 'amber' ? 'badge-warn' : 'badge-ok')
      );
    }
    if (indEl) indEl.textContent = desc.indication;
    if (roleEl) roleEl.textContent = desc.why;
    if (featsEl) featsEl.textContent = desc.featuresStr;

    inspectBox.hidden = false;
    updateCalloutPositions();
  }

  function renderFocusPreview(now) {
    if (!modelLoaded || !selectedPart || !inspectBox || inspectBox.hidden || !inspectCanvas || !inspectCtx) {
      return;
    }
    const focus = FOCUS_TARGETS[selectedPart] || FOCUS_TARGETS.LeftVentricle;
    const savedMats = new Map();
    const savedWireVis = new Map();
    const keepVisible = new Set([selectedPart]);
    if (selectedPart === 'PlaqueDeposits') {
      keepVisible.add('CoronaryArteries');
    } else if (selectedPart === 'IschemicZone') {
      keepVisible.add('LeftVentricle');
      keepVisible.add('CoronaryArteries');
    }

    const prevChamberVis = parts.InnerChambers ? parts.InnerChambers.visible : false;
    const prevValvesVis = parts.HeartValves ? parts.HeartValves.visible : false;
    if (selectedPart === 'InnerChambers' && parts.InnerChambers) {
      parts.InnerChambers.visible = true;
    }
    if (selectedPart === 'HeartValves' && parts.HeartValves) {
      parts.HeartValves.visible = true;
    }

    Object.keys(parts).forEach((name) => {
      const mesh = parts[name];
      savedMats.set(mesh, mesh.material);
      if (mesh.userData.xrayWire) {
        savedWireVis.set(mesh, mesh.userData.xrayWire.visible);
        mesh.userData.xrayWire.visible = false;
      }
      if (name === selectedPart) {
        const sm = solidMaterials.get(mesh);
        if (sm) {
          mesh.material = sm;
        }
      } else if (keepVisible.has(name)) {
        mesh.material = xrayShellMat;
      } else {
        mesh.material = dimFocusMat;
      }
    });

    const spin = Math.sin(now * 0.0014) * 0.18;
    const cVec = new THREE.Vector3(focus.center[0], focus.center[1], focus.center[2])
      .multiplyScalar(modelScale)
      .add(modelOffset);
    const oVec = new THREE.Vector3(focus.offset[0], focus.offset[1], focus.offset[2])
      .multiplyScalar(modelScale * 0.85);
    oVec.applyAxisAngle(new THREE.Vector3(0, 1, 0), spin);

    focusCamera.aspect = inspectCanvas.width / inspectCanvas.height;
    focusCamera.position.copy(cVec).add(oVec);
    focusCamera.lookAt(cVec);
    focusCamera.updateProjectionMatrix();

    const sizeVec = new THREE.Vector2();
    renderer.getDrawingBufferSize(sizeVec);
    const dpr = renderer.getPixelRatio() || 1;
    const cssW = sizeVec.x / dpr;
    const cssH = sizeVec.y / dpr;
    const vpCssW = Math.min(cssW, 180);
    const vpCssH = Math.min(cssH, 140);
    const vpW = Math.round(vpCssW * dpr);
    const vpH = Math.round(vpCssH * dpr);

    renderer.setScissorTest(true);
    renderer.setViewport(0, cssH - vpCssH, vpCssW, vpCssH);
    renderer.setScissor(0, cssH - vpCssH, vpCssW, vpCssH);
    renderer.render(scene, focusCamera);

    inspectCtx.clearRect(0, 0, inspectCanvas.width, inspectCanvas.height);
    inspectCtx.drawImage(canvas, 0, 0, vpW, vpH, 0, 0, inspectCanvas.width, inspectCanvas.height);

    renderer.setScissorTest(false);
    renderer.setViewport(0, 0, cssW, cssH);

    // Pulihkan material utama
    savedMats.forEach((mat, mesh) => {
      mesh.material = mat;
    });
    savedWireVis.forEach((vis, mesh) => {
      if (mesh.userData.xrayWire) {
        mesh.userData.xrayWire.visible = vis;
      }
    });
    if (parts.InnerChambers) parts.InnerChambers.visible = prevChamberVis;
    if (parts.HeartValves) parts.HeartValves.visible = prevValvesVis;
  }

  function updateHud() {
    const bpmEl = stage.querySelector('[data-heart-bpm]');
    const flowEl = stage.querySelector('[data-heart-flow]');
    const pressureEl = stage.querySelector('[data-heart-pressure]');

    if (bpmEl) {
      bpmEl.textContent = `${state.bpm} BPM`;
      bpmEl.classList.remove('is-sage', 'is-amber', 'is-crimson');
      if (state.riskLevel === 'high') {
        bpmEl.classList.add('is-crimson');
      } else if (state.riskLevel === 'moderate') {
        bpmEl.classList.add('is-amber');
      } else if (state.riskLevel === 'low') {
        bpmEl.classList.add('is-sage');
      }
    }

    if (flowEl) {
      const loadPct = Math.round(state.vascularLoad * 100);
      flowEl.textContent = `Beban Koroner ${loadPct}%`;
      flowEl.classList.remove('is-sage', 'is-amber', 'is-crimson');
      if (loadPct >= 55) {
        flowEl.classList.add('is-crimson');
      } else if (loadPct >= 28) {
        flowEl.classList.add('is-amber');
      } else {
        flowEl.classList.add('is-sage');
      }
    }

    if (pressureEl) {
      pressureEl.textContent = state.highBp ? 'Tensi Tinggi' : 'Tensi Normal';
      pressureEl.classList.remove('is-sage', 'is-amber', 'is-crimson');
      pressureEl.classList.add(state.highBp ? 'is-amber' : 'is-sage');
    }

    updatePathologyVisuals();
    rebuildCallouts();
    if (selectedPart) {
      formatPartTooltip(selectedPart);
    }
  }

  function resizeViewport() {
    const rect = canvas.parentElement ? canvas.parentElement.getBoundingClientRect() : canvas.getBoundingClientRect();
    const width = Math.max(240, Math.round(rect.width));
    const height = Math.max(260, Math.round(rect.height || 490));
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    updateCalloutPositions();
  }

  const resizeObserver = new ResizeObserver(() => resizeViewport());
  if (canvas.parentElement) {
    resizeObserver.observe(canvas.parentElement);
  }
  resizeViewport();

  const visObserver = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        isVisible = entry.isIntersecting;
      });
    },
    { threshold: 0.05 }
  );
  visObserver.observe(stage);

  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  let downPos = { x: 0, y: 0 };

  canvas.addEventListener('pointerdown', (e) => {
    downPos = { x: e.clientX, y: e.clientY };
  });

  canvas.addEventListener('pointerup', (e) => {
    const moved = Math.hypot(e.clientX - downPos.x, e.clientY - downPos.y);
    if (moved > 6 || !modelLoaded) {
      return;
    }
    const rect = canvas.getBoundingClientRect();
    pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointer, camera);

    const targets = Object.values(parts).filter((obj) => obj.visible);
    const hits = raycaster.intersectObjects(targets, false);
    if (hits.length > 0) {
      selectedPart = hits[0].object.userData.partName || hits[0].object.name;
      if (!showLabels) {
        setShowLabels(true);
      }
      formatPartTooltip(selectedPart);
      rebuildCallouts();
    } else {
      selectedPart = null;
      formatPartTooltip(null);
      rebuildCallouts();
    }
  });

  function setShowLabels(nextVal) {
    showLabels = !!nextVal;
    const labelBtn = stage.querySelector('[data-heart-labels]');
    if (labelBtn) {
      labelBtn.classList.toggle('is-active', showLabels);
      labelBtn.setAttribute('aria-pressed', showLabels ? 'true' : 'false');
    }
    if (!showLabels) {
      selectedPart = null;
      formatPartTooltip(null);
    }
    rebuildCallouts();
  }

  stage.querySelectorAll('[data-heart-mode]').forEach((btn) => {
    btn.addEventListener('click', () => applyViewMode(btn.dataset.heartMode));
  });

  const labelToggleBtn = stage.querySelector('[data-heart-labels]');
  if (labelToggleBtn) {
    labelToggleBtn.addEventListener('click', () => setShowLabels(!showLabels));
  }

  const resetBtn = stage.querySelector('[data-heart-reset]');
  if (resetBtn) {
    resetBtn.addEventListener('click', () => {
      camera.position.copy(DEFAULT_CAMERA_POS);
      controls.target.set(0, 0, 0);
      controls.autoRotate = true;
      controls.update();
      selectedPart = null;
      formatPartTooltip(null);
      rebuildCallouts();
    });
  }

  const closeInspectBtn = stage.querySelector('[data-inspect-close]');
  if (closeInspectBtn) {
    closeInspectBtn.addEventListener('click', () => {
      selectedPart = null;
      formatPartTooltip(null);
      rebuildCallouts();
    });
  }

  stage.querySelectorAll('[data-heart-compare]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.heartCompare;
      if (!simStates[target]) {
        return;
      }
      state = simStates[target];
      stage.querySelectorAll('[data-heart-compare]').forEach((b) => {
        const active = b.dataset.heartCompare === target;
        b.classList.toggle('is-active', active);
        b.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
      updateHud();
    });
  });

  function animate(now) {
    window.requestAnimationFrame(animate);
    const dt = clamp((now - lastTime) / 1000, 0, 0.08);
    lastTime = now;

    if (!isVisible || document.hidden || stage.closest('.tab-panel[hidden]')) {
      return;
    }

    const arrhythmiaMod = state.riskLevel === 'high'
      ? 1 + 0.07 * Math.sin(now * 0.0045)
      : 1;
    const beatsPerSec = (state.bpm / 60) * arrhythmiaMod;
    phase = (phase + dt * beatsPerSec) % 1;

    const vPulse = ventricularPulse(phase);
    const aPulse = atrialPulse(phase);
    const severity = clamp(state.avgProb * 0.55 + state.vascularLoad * 0.45, 0, 1);
    const ampScale = 0.052 + state.avgProb * 0.025;
    const hypertrophy = state.highBp ? 1.055 : (1.0 + severity * 0.025);
    const chamberCongestion = 0.92 + severity * 0.24;
    const ejectionEfficiency = 1.65 - severity * 0.85;

    if (parts.LeftVentricle) {
      const s = (1 - vPulse * ampScale * 1.15) * hypertrophy;
      parts.LeftVentricle.scale.set(s, (1 + vPulse * ampScale * 0.35) * hypertrophy, s);
    }
    if (parts.RightVentricle) {
      const s = (1 - vPulse * ampScale * 0.95) * (1 + severity * 0.03);
      parts.RightVentricle.scale.set(s, 1 + vPulse * ampScale * 0.25, s);
    }
    if (parts.CoronaryArteries) {
      const s = (1 - vPulse * ampScale * 1.08) * hypertrophy;
      parts.CoronaryArteries.scale.set(s, (1 + vPulse * ampScale * 0.30) * hypertrophy, s);
    }
    if (parts.IschemicZone && parts.IschemicZone.visible) {
      const s = (1 - vPulse * ampScale * 1.10) * hypertrophy;
      parts.IschemicZone.scale.set(s, (1 + vPulse * ampScale * 0.32) * hypertrophy, s);
    }
    if (parts.PlaqueDeposits && parts.PlaqueDeposits.visible) {
      // Skala identik dengan CoronaryArteries agar plak tidak pernah bergeser keluar pembuluh
      const s = (1 - vPulse * ampScale * 1.08) * hypertrophy;
      parts.PlaqueDeposits.scale.set(s, (1 + vPulse * ampScale * 0.30) * hypertrophy, s);
    }
    if (parts.InnerChambers && parts.InnerChambers.visible) {
      const s = (1 - vPulse * ampScale * ejectionEfficiency) * chamberCongestion;
      parts.InnerChambers.scale.set(s, (1 + vPulse * ampScale * 0.38 * ejectionEfficiency) * chamberCongestion, s);
    }
    if (parts.HeartValves && parts.HeartValves.visible) {
      const stiffness = 1 - severity * 0.45;
      const valveOpen = 1 + (aPulse * 0.16 - Math.max(0, vPulse) * 0.12) * stiffness;
      parts.HeartValves.scale.set(valveOpen, 1 + Math.abs(vPulse) * 0.28 * stiffness, valveOpen);
    }
    if (parts.Atria) {
      const s = (1 - aPulse * ampScale * 0.78) * (1 + severity * 0.04);
      parts.Atria.scale.set(s, s, s);
    }
    if (parts.AortaArch) {
      const aortaBase = state.highBp ? 1.04 : 1.0;
      const expand = (1 + Math.max(0, vPulse) * (0.025 + state.bpStrain * 0.045)) * aortaBase;
      parts.AortaArch.scale.set(expand, 1 + Math.max(0, vPulse) * 0.015, expand);
    }

    if (modelLoaded) {
      const flowOffset = ((now / 1000) * 0.34 * state.flowSpeed) % 1;
      const stenosis = clamp((state.vascularLoad - 0.25) / 0.75, 0, 1);
      let idx = 0;
      for (let c = 0; c < flowCurves.length; c += 1) {
        const curve = flowCurves[c];
        for (let p = 0; p < particlesPerPath; p += 1) {
          let u = (flowOffset + p / particlesPerPath + c * 0.17) % 1;
          if (stenosis > 0.05) {
            u = u < 0.42
              ? u * (1 - 0.30 * stenosis)
              : 0.42 * (1 - 0.30 * stenosis) + (u - 0.42) * (1 + 0.24 * stenosis);
            u = clamp(u, 0, 1);
          }
          curve.getPointAt(u, tempPos);
          const pulseShrink = (1 - vPulse * ampScale * 1.08) * hypertrophy;
          dummyObj.position.set(
            tempPos.x * pulseShrink,
            tempPos.y * (1 + vPulse * ampScale * 0.30) * hypertrophy,
            tempPos.z * pulseShrink
          );
          const distalAtten = u > 0.40 ? (1 - stenosis * 0.62) : (1 + stenosis * 0.22);
          const dotScale = (0.88 + Math.max(0, vPulse) * 0.32) * distalAtten;
          dummyObj.scale.setScalar(Math.max(0.28, dotScale));
          dummyObj.updateMatrix();
          flowInstanced.setMatrixAt(idx, dummyObj.matrix);
          idx += 1;
        }
      }
      flowInstanced.instanceMatrix.needsUpdate = true;
    }

    controls.update();
    renderFocusPreview(now);
    renderer.render(scene, camera);
    updateCalloutPositions();
  }

  window.requestAnimationFrame(animate);

  return {
    setScreeningState(payload, result) {
      state = computeClinicalMetrics(payload, result);
      updateHud();
    },
    setSimulationComparison(beforeResult, afterResult) {
      simStates.before = computeClinicalMetrics(beforeResult && beforeResult.input, beforeResult);
      simStates.after = computeClinicalMetrics(afterResult && afterResult.input, afterResult);
      state = simStates.after;

      const compareWrap = stage.querySelector('[data-heart-compare-wrap]');
      if (compareWrap) {
        compareWrap.hidden = false;
      }
      stage.querySelectorAll('[data-heart-compare]').forEach((btn) => {
        const active = btn.dataset.heartCompare === 'after';
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-pressed', active ? 'true' : 'false');
      });
      updateHud();
    },
    resetSimulationComparison(payload) {
      simStates = { before: null, after: null };
      state = computeClinicalMetrics(payload, null);
      const compareWrap = stage.querySelector('[data-heart-compare-wrap]');
      if (compareWrap) {
        compareWrap.hidden = true;
      }
      updateHud();
    },
    resize: resizeViewport
  };
}

const screeningViewport = createHeartViewport({
  stageId: 'heart3d-stage-screening',
  canvasId: 'heart3d-canvas-screening'
});

const simulatorViewport = createHeartViewport({
  stageId: 'heart3d-stage-simulator',
  canvasId: 'heart3d-canvas-simulator'
});

window.CardioHeart3D = {
  updateScreening(payload, result) {
    if (screeningViewport) {
      screeningViewport.setScreeningState(payload, result);
    }
  },
  updateSimulation(beforeResult, afterResult) {
    if (simulatorViewport) {
      simulatorViewport.setSimulationComparison(beforeResult, afterResult);
    }
  },
  resetSimulation(payload) {
    if (simulatorViewport) {
      simulatorViewport.resetSimulationComparison(payload);
    }
  },
  resizeAll() {
    if (screeningViewport) {
      screeningViewport.resize();
    }
    if (simulatorViewport) {
      simulatorViewport.resize();
    }
  }
};

if (window.__heart3dPending) {
  const pending = window.__heart3dPending;
  if (pending.screening) {
    window.CardioHeart3D.updateScreening(pending.screening.payload, pending.screening.result);
  }
  if (pending.simulationReset) {
    window.CardioHeart3D.resetSimulation(pending.simulationReset);
  }
}
