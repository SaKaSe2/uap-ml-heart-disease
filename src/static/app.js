(function () {
  'use strict';

  const MODEL_KEYS = ['xgboost', 'fnn', 'tabnet'];
  const MODEL_LABELS = { xgboost: 'XGBoost', fnn: 'FNN', tabnet: 'TabNet' };

  const CHART_COLORS = {
    xgboost: '#d8e0ee',
    fnn: '#8592a6',
    tabnet: '#4c5769',
    negative: '#6ba086',
    positive: '#bf6b6e',
    grid: '#22262f',
    text: '#8b93a2'
  };
  const METRIC_KEYS = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'pr_auc'];
  const METRIC_LABELS = {
    accuracy: 'Accuracy',
    precision: 'Precision',
    recall: 'Recall',
    f1_score: 'F1-Score',
    roc_auc: 'ROC-AUC',
    pr_auc: 'PR-AUC'
  };
  const BINARY_RISK_FEATURES = ['HighBP', 'HighChol', 'Smoker', 'Stroke', 'DiffWalk', 'PhysActivity'];
  const GEN_HLTH_CATEGORIES = [
    { value: 1, label: '1 · Sangat Baik' },
    { value: 2, label: '2 · Baik Sekali' },
    { value: 3, label: '3 · Baik' },
    { value: 4, label: '4 · Cukup' },
    { value: 5, label: '5 · Buruk' }
  ];
  const AGE_CATEGORIES = [
    { value: 1, label: '18-24' },
    { value: 2, label: '25-29' },
    { value: 3, label: '30-34' },
    { value: 4, label: '35-39' },
    { value: 5, label: '40-44' },
    { value: 6, label: '45-49' },
    { value: 7, label: '50-54' },
    { value: 8, label: '55-59' },
    { value: 9, label: '60-64' },
    { value: 10, label: '65-69' },
    { value: 11, label: '70-74' },
    { value: 12, label: '75-79' },
    { value: 13, label: '80+' }
  ];
  const DIABETES_CATEGORIES = [
    { value: 0, label: 'Tidak' },
    { value: 1, label: 'Pra-diabetes' },
    { value: 2, label: 'Diabetes' }
  ];

  let schema = [];
  let presets = {};
  let schemaByName = {};
  let featureLabels = {};
  let lastResult = null;
  let lastBaseline = null;
  let currentXaiModel = 'xgboost';
  let busy = false;
  let activeRunId = 0;
  let errorNotice = null;
  let xaiRafIds = new Set();
  let dashboardMetrics = null;
  let analyticsData = null;
  let analyticsMetricMode = 'optimal';
  let riskFactorMode = 'binary';
  let analyticsCharts = {};
  let revealObserver = null;
  let screeningHistory = [];
  let simBaseline = null;
  let simBaselineLabel = '';

  const gaugeState = {
    value: 0,
    countRaf: null,
    arcRaf: null
  };

  let ecgController = { setMode: function () {} };
  let simEcgController = { setMode: function () {} };

  function byId(id) {
    return document.getElementById(id);
  }

  function wait(ms) {
    return new Promise(function (resolve) {
      setTimeout(resolve, ms);
    });
  }

  function clamp(value, min, max) {
    return Math.min(max, Math.max(min, value));
  }

  function safeNumber(value, fallback) {
    const num = Number(value);
    return Number.isFinite(num) ? num : fallback;
  }

  function readDashboardData() {
    const el = byId('dashboard-data');
    let parsed = null;
    if (el) {
      try {
        parsed = JSON.parse(el.textContent || '{}');
      } catch (err) {
        parsed = null;
      }
    }
    if (!parsed || typeof parsed !== 'object') {
      parsed = {};
    }

    schema = Array.isArray(parsed.schema) ? parsed.schema : [];
    presets = parsed.presets && typeof parsed.presets === 'object' ? parsed.presets : {};
    dashboardMetrics = parsed.metrics && typeof parsed.metrics === 'object' ? parsed.metrics : null;
    featureLabels = parsed.feature_labels && typeof parsed.feature_labels === 'object' ? parsed.feature_labels : {};
    schemaByName = {};
    schema.forEach(function (feature) {
      if (feature && feature.name) {
        schemaByName[feature.name] = feature;
      }
    });
  }

  let countUpPlayed = false;

  function updateNavIndicator(activeBtn) {
    const indicator = byId('nav-indicator');
    if (!indicator) {
      return;
    }
    const target = activeBtn || document.querySelector('.tab-btn.is-active');
    if (!target) {
      indicator.style.width = '0px';
      return;
    }
    indicator.style.width = target.offsetWidth + 'px';
    indicator.style.transform = 'translateX(' + target.offsetLeft + 'px)';
  }

  function formatCountUpValue(value, decimals) {
    if (decimals > 0) {
      return value.toFixed(decimals);
    }
    return Math.round(value).toString().replace(/\B(?=(\d{3})+(?!\d))/g, '.');
  }

  function runCountUp(force) {
    if (countUpPlayed && !force) {
      return;
    }
    const nodes = Array.from(document.querySelectorAll('#panel-overview [data-countup]'));
    if (!nodes.length) {
      return;
    }
    countUpPlayed = true;
    const reducedMotion = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const duration = 680;

    nodes.forEach(function (el) {
      const target = safeNumber(el.dataset.countup, NaN);
      if (!Number.isFinite(target)) {
        return;
      }
      const decimals = Math.max(0, parseInt(el.dataset.decimals || '0', 10) || 0);
      if (reducedMotion) {
        el.textContent = formatCountUpValue(target, decimals);
        return;
      }
      const startTime = window.performance ? window.performance.now() : Date.now();
      function step(now) {
        const elapsed = (now || Date.now()) - startTime;
        const progress = clamp(elapsed / duration, 0, 1);
        const eased = 1 - Math.pow(1 - progress, 3);
        el.textContent = formatCountUpValue(target * eased, decimals);
        if (progress < 1) {
          window.requestAnimationFrame(step);
        } else {
          el.textContent = formatCountUpValue(target, decimals);
        }
      }
      window.requestAnimationFrame(step);
    });
  }

  function activateTab(tabKey) {
    const tabs = Array.from(document.querySelectorAll('.tab-btn[data-tab]'));
    const panels = Array.from(document.querySelectorAll('.tab-panel'));
    let activeBtn = null;

    tabs.forEach(function (btn) {
      const isActive = btn.dataset.tab === tabKey;
      btn.classList.toggle('is-active', isActive);
      btn.setAttribute('aria-selected', isActive ? 'true' : 'false');
      if (isActive) {
        activeBtn = btn;
      }
    });
    panels.forEach(function (panel) {
      const isActive = panel.id === 'panel-' + tabKey;
      panel.classList.toggle('is-active', isActive);
      panel.hidden = !isActive;
    });

    updateNavIndicator(activeBtn);
    markTabReveals(tabKey);
    if (tabKey === 'overview') {
      runCountUp(false);
    }
    if (tabKey === 'screening' || tabKey === 'simulator') {
      if (window.CardioHeart3D && typeof window.CardioHeart3D.resizeAll === 'function') {
        window.requestAnimationFrame(function () {
          window.CardioHeart3D.resizeAll();
        });
      }
    }
    if (tabKey === 'visualizations' || tabKey === 'metrics' || tabKey === 'xai') {
      handleAnalyticsTabShown();
    }
  }

  function initTabs() {
    const tabs = Array.from(document.querySelectorAll('.tab-btn[data-tab]'));

    tabs.forEach(function (btn) {
      btn.addEventListener('click', function () {
        activateTab(btn.dataset.tab);
      });
    });

    document.querySelectorAll('[data-jump-tab]').forEach(function (btn) {
      btn.addEventListener('click', function (event) {
        if (event) {
          event.preventDefault();
        }
        activateTab(btn.dataset.jumpTab);
        window.scrollTo({ top: 0, behavior: 'smooth' });
      });
    });

    window.addEventListener('resize', function () {
      updateNavIndicator();
    });

    const initial = tabs.find(function (btn) {
      return btn.classList.contains('is-active');
    }) || tabs[0];
    if (initial) {
      activateTab(initial.dataset.tab);
    }
    window.requestAnimationFrame(function () {
      updateNavIndicator();
    });
  }

  function flashField(el) {
    if (!el) {
      return;
    }
    el.classList.remove('field-updated');
    void el.offsetWidth;
    el.classList.add('field-updated');
    if (el._fieldUpdatedTimer) {
      window.clearTimeout(el._fieldUpdatedTimer);
    }
    el._fieldUpdatedTimer = window.setTimeout(function () {
      el.classList.remove('field-updated');
      el._fieldUpdatedTimer = null;
    }, 650);
  }

  function setFormField(name, value, flash) {
    const el = byId('field-' + name);
    if (!el) {
      return;
    }
    const nextValue = String(value);
    const changed = el.value !== nextValue;
    el.value = nextValue;
    el.classList.remove('invalid');
    if (flash && changed) {
      flashField(el);
    }
  }

  function whatIfElementsFor(name) {
    const els = [];
    const idEl = byId('whatif-field-' + name);
    if (idEl) {
      els.push(idEl);
    }
    document.querySelectorAll('[data-whatif="' + name + '"]').forEach(function (el) {
      if (els.indexOf(el) === -1) {
        els.push(el);
      }
    });
    return els;
  }

  function setWhatIfField(name, value, flash) {
    const els = whatIfElementsFor(name);
    els.forEach(function (el) {
      const nextValue = String(value);
      const changed = el.value !== nextValue;
      el.value = nextValue;
      el.classList.remove('invalid');
      if (flash && changed) {
        flashField(el);
      }
    });
    return els.length > 0;
  }

  function syncWhatIfValues(values, flash) {
    if (!values) {
      return;
    }
    document.querySelectorAll('[data-whatif]').forEach(function (el) {
      const name = el.dataset.whatif;
      if (Object.prototype.hasOwnProperty.call(values, name)) {
        setWhatIfField(name, values[name], flash);
      }
    });
    document.querySelectorAll('[id^="whatif-field-"]').forEach(function (el) {
      const name = el.id.slice('whatif-field-'.length);
      if (name && Object.prototype.hasOwnProperty.call(values, name)) {
        setWhatIfField(name, values[name], flash);
      }
    });
  }

  function applyPreset(name) {
    const values = presets[name];
    if (!values) {
      return;
    }
    Object.keys(values).forEach(function (key) {
      setFormField(key, values[key], true);
    });
    syncWhatIfValues(values, true);
    document.querySelectorAll('.btn-preset[data-preset]').forEach(function (btn) {
      btn.classList.toggle('is-active', btn.dataset.preset === name);
    });
    if (window.CardioHeart3D && typeof window.CardioHeart3D.updateScreening === 'function') {
      window.CardioHeart3D.updateScreening(values, null);
    } else {
      window.__heart3dPending = Object.assign(window.__heart3dPending || {}, {
        screening: { payload: values, result: null }
      });
    }
  }

  function initPresets() {
    const buttons = Array.from(document.querySelectorAll('.btn-preset[data-preset]'));
    buttons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        applyPreset(btn.dataset.preset);
      });
    });

    const names = Object.keys(presets);
    if (!names.length) {
      return;
    }

    let defaultName = names.indexOf('Risiko Menengah') !== -1 ? 'Risiko Menengah' : names[0];
    if (!presets[defaultName] && buttons.length) {
      defaultName = buttons[0].dataset.preset;
    }
    if (presets[defaultName]) {
      applyPreset(defaultName);
    }
  }

  function setMiniInvalid(el, isInvalid) {
    if (!el) {
      return;
    }
    el.classList.toggle('invalid', isInvalid);
    el.setAttribute('aria-invalid', isInvalid ? 'true' : 'false');
    el.style.borderColor = isInvalid ? '#bf6b6e' : '';
  }

  function initBmiCalculator() {
    const btn = byId('btn-calc-bmi');
    if (!btn) {
      return;
    }
    const heightEl = byId('bmi-height');
    const weightEl = byId('bmi-weight');
    const targetId = btn.dataset.bmiTarget || 'field-BMI';

    btn.addEventListener('click', function () {
      const heightRaw = heightEl ? String(heightEl.value).trim() : '';
      const weightRaw = weightEl ? String(weightEl.value).trim() : '';
      const height = Number(heightRaw);
      const weight = Number(weightRaw);
      const heightOk = heightRaw !== '' && Number.isFinite(height) && height > 0;
      const weightOk = weightRaw !== '' && Number.isFinite(weight) && weight > 0;

      setMiniInvalid(heightEl, !heightOk);
      setMiniInvalid(weightEl, !weightOk);

      if (!heightOk || !weightOk) {
        if (!heightOk && heightEl) {
          heightEl.focus();
        } else if (!weightOk && weightEl) {
          weightEl.focus();
        }
        return;
      }

      const bmi = weight / Math.pow(height / 100, 2);
      const rounded = Math.round(bmi * 10) / 10;
      const clamped = clamp(rounded, 12, 98);
      const target = byId(targetId);
      if (target) {
        target.value = clamped.toFixed(1);
        target.classList.remove('invalid');
        target.dispatchEvent(new Event('input', { bubbles: true }));
      }
    });
  }

  function ensureErrorNotice() {
    if (errorNotice && document.body.contains(errorNotice)) {
      return errorNotice;
    }
    const col = document.querySelector('.result-col');
    if (!col) {
      return null;
    }
    errorNotice = document.createElement('div');
    errorNotice.className = 'notice notice-error';
    errorNotice.id = 'screening-error';
    errorNotice.setAttribute('role', 'alert');
    errorNotice.hidden = true;
    col.prepend(errorNotice);
    return errorNotice;
  }

  function showError(message) {
    const text = message ? String(message) : 'Terjadi kesalahan.';
    const notice = ensureErrorNotice();
    if (notice) {
      notice.innerHTML = '';
      const strong = document.createElement('strong');
      strong.textContent = 'Terjadi kesalahan. ';
      notice.append(strong, document.createTextNode(text));
      notice.hidden = false;
    }
    const summary = byId('xai-summary');
    if (summary) {
      summary.textContent = 'Gagal memproses permintaan: ' + text;
    }
  }

  function clearError() {
    if (errorNotice) {
      errorNotice.hidden = true;
    }
  }

  function setButtonBusyState(buttonId, labelId, isBusy, busyText) {
    const btn = byId(buttonId);
    if (btn) {
      btn.disabled = isBusy;
      const icon = btn.querySelector('svg, i');
      if (icon) {
        icon.classList.toggle('is-spinning', isBusy);
      }
    }
    const label = byId(labelId);
    if (label) {
      if (isBusy) {
        if (typeof label.dataset.idleText === 'undefined') {
          label.dataset.idleText = label.textContent;
        }
        label.textContent = busyText;
      } else if (typeof label.dataset.idleText !== 'undefined') {
        label.textContent = label.dataset.idleText;
        delete label.dataset.idleText;
      }
    }
  }

  function setBusyUI(isBusy) {
    setButtonBusyState('btn-predict', 'btn-predict-label', isBusy, 'Memproses Skrining...');
    setButtonBusyState('btn-simulate', 'btn-simulate-label', isBusy, 'Menyimulasikan...');
    const col = document.querySelector('.result-col');
    if (col) {
      col.setAttribute('aria-busy', isBusy ? 'true' : 'false');
    }
  }

  function stepElements() {
    return Array.from(document.querySelectorAll('#sim-stepper .step'));
  }

  function resetStepper() {
    stepElements().forEach(function (el) {
      el.classList.remove('is-active', 'is-done');
    });
  }

  function setStepperStep(stepNumber) {
    stepElements().forEach(function (el, index) {
      const idx = Number(el.dataset.step) || (index + 1);
      el.classList.toggle('is-active', idx === stepNumber);
      el.classList.toggle('is-done', idx < stepNumber);
    });
  }

  function markStepperDone() {
    stepElements().forEach(function (el) {
      el.classList.remove('is-active');
      el.classList.add('is-done');
    });
  }

  function createEkgController(canvasId) {
    const canvas = byId(canvasId);
    if (!canvas) {
      return { setMode: function () {} };
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) {
      return { setMode: function () {} };
    }

    const MODES = {
      idle: { color: '#6ba086', bpm: 62, amp: 0.95 },
      low: { color: '#6ba086', bpm: 65, amp: 0.95 },
      moderate: { color: '#bfa06a', bpm: 88, amp: 1.05 },
      high: { color: '#bf6b6e', bpm: 120, amp: 1.2 },
      processing: { color: '#d8e0ee', bpm: 78, amp: 1.0 }
    };
    const BACKGROUND = '#13161b';
    const GRID_COLOR = '#22262f';
    const BEAT_SPACING = 112;
    const BASE_BPM = 65;

    let mode = 'idle';
    let currentBpm = MODES.idle.bpm;
    let currentAmp = MODES.idle.amp;
    let phase = 0;
    let lastTimestamp = 0;
    let cssWidth = 420;
    let cssHeight = 72;
    let dpr = 1;

    function ensureSize() {
      const rect = canvas.getBoundingClientRect();
      const width = Math.round(rect.width) || 420;
      const height = Math.round(rect.height) || 72;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      const pixelWidth = Math.max(1, Math.round(width * ratio));
      const pixelHeight = Math.max(1, Math.round(height * ratio));
      if (width !== cssWidth || height !== cssHeight || ratio !== dpr || canvas.width !== pixelWidth || canvas.height !== pixelHeight) {
        cssWidth = width;
        cssHeight = height;
        dpr = ratio;
        canvas.width = pixelWidth;
        canvas.height = pixelHeight;
      }
    }

    function waveValue(t) {
      let y = 0;
      y += 0.11 * Math.exp(-Math.pow((t - 0.17) / 0.030, 2));
      y -= 0.13 * Math.exp(-Math.pow((t - 0.285) / 0.012, 2));
      y += 1.00 * Math.exp(-Math.pow((t - 0.32) / 0.016, 2));
      y -= 0.24 * Math.exp(-Math.pow((t - 0.355) / 0.014, 2));
      y += 0.22 * Math.exp(-Math.pow((t - 0.55) / 0.055, 2));
      return y;
    }

    function draw(dt) {
      ensureSize();
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const width = cssWidth;
      const height = cssHeight;
      const config = MODES[mode] || MODES.idle;
      const easing = Math.min(1, Math.max(0, dt) * 0.004);
      currentBpm += (config.bpm - currentBpm) * easing;
      currentAmp += (config.amp - currentAmp) * easing;

      ctx.fillStyle = BACKGROUND;
      ctx.fillRect(0, 0, width, height);

      ctx.strokeStyle = GRID_COLOR;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let x = 28; x < width; x += 28) {
        const gx = Math.round(x) + 0.5;
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, height);
      }
      for (let y = 18; y < height; y += 18) {
        const gy = Math.round(y) + 0.5;
        ctx.moveTo(0, gy);
        ctx.lineTo(width, gy);
      }
      ctx.stroke();

      const pixelsPerSecond = 125 * (currentBpm / BASE_BPM);
      phase = (phase + (Math.max(0, dt) / 1000) * pixelsPerSecond) % BEAT_SPACING;

      const baseline = height * 0.6;
      const amplitude = height * 0.36 * currentAmp;

      ctx.strokeStyle = config.color;
      ctx.lineWidth = 2;
      ctx.lineJoin = 'round';
      ctx.lineCap = 'round';
      ctx.beginPath();
      for (let x = 0; x <= width; x += 1) {
        const shifted = (((x + phase) % BEAT_SPACING) + BEAT_SPACING) % BEAT_SPACING;
        const t = shifted / BEAT_SPACING;
        const y = baseline - waveValue(t) * amplitude;
        if (x === 0) {
          ctx.moveTo(x, y);
        } else {
          ctx.lineTo(x, y);
        }
      }
      ctx.stroke();
    }

    function frame(timestamp) {
      if (!lastTimestamp) {
        lastTimestamp = timestamp;
      }
      const dt = Math.min(timestamp - lastTimestamp, 100);
      lastTimestamp = timestamp;
      draw(dt);
      window.requestAnimationFrame(frame);
    }

    const controller = {
      setMode: function (nextMode) {
        if (MODES[nextMode]) {
          mode = nextMode;
        }
      }
    };

    window.requestAnimationFrame(frame);
    return controller;
  }

  function initEkg() {
    ecgController = createEkgController('ecg-canvas');
    simEcgController = createEkgController('sim-ecg-canvas');
  }

  function consensusProbability(consensus) {
    if (!consensus || typeof consensus !== 'object') {
      return 0;
    }
    const raw = consensus.avg_probability != null ? consensus.avg_probability : consensus.avg_prob;
    return clamp(safeNumber(raw, 0), 0, 1);
  }

  function riskClassFromConsensus(consensus, prob) {
    const level = consensus && typeof consensus.risk_level === 'string' ? consensus.risk_level.trim().toLowerCase() : '';
    if (level === 'tinggi' || level === 'high') {
      return 'high';
    }
    if (level === 'sedang' || level === 'moderate') {
      return 'moderate';
    }
    if (level === 'rendah' || level === 'low') {
      return 'low';
    }
    if (prob >= 0.55) {
      return 'high';
    }
    if (prob >= 0.30) {
      return 'moderate';
    }
    return 'low';
  }

  function riskLevelLabel(consensus) {
    if (consensus && typeof consensus.risk_level === 'string' && consensus.risk_level.trim() !== '') {
      return consensus.risk_level.trim();
    }
    const prob = consensusProbability(consensus);
    if (prob >= 0.55) {
      return 'Tinggi';
    }
    if (prob >= 0.30) {
      return 'Sedang';
    }
    return 'Rendah';
  }

  function restoreEcg() {
    if (lastResult && lastResult.consensus) {
      const prob = consensusProbability(lastResult.consensus);
      ecgController.setMode(riskClassFromConsensus(lastResult.consensus, prob));
    } else {
      ecgController.setMode('idle');
    }
  }

  function formatPercentValue(value) {
    const num = Number(value);
    return Number.isFinite(num) ? num.toFixed(1) + '%' : '—';
  }

  function formatClockTime(date) {
    const d = date instanceof Date ? date : new Date(date);
    if (Number.isNaN(d.getTime())) {
      return '--:--:--';
    }
    function pad(value) {
      return String(value).padStart(2, '0');
    }
    return pad(d.getHours()) + ':' + pad(d.getMinutes()) + ':' + pad(d.getSeconds());
  }

  function ageLabelFromValue(value) {
    const numeric = Number(value);
    const ageMeta = schemaByName.Age;
    if (Number.isFinite(numeric) && ageMeta && Array.isArray(ageMeta.options)) {
      const found = ageMeta.options.find(function (opt) {
        return opt && Number(opt.value) === numeric;
      });
      if (found && found.label) {
        return String(found.label).replace(/\s*th$/i, '');
      }
    }
    if (Number.isFinite(numeric)) {
      const fallback = AGE_CATEGORIES.find(function (item) {
        return item.value === numeric;
      });
      if (fallback) {
        return fallback.label;
      }
    }
    return value == null || value === '' ? '—' : String(value);
  }

  function profileSummary(values) {
    if (!values || typeof values !== 'object') {
      return '—';
    }
    const ageText = ageLabelFromValue(values.Age);
    const bmiRaw = safeNumber(values.BMI, NaN);
    const bmiText = Number.isFinite(bmiRaw) ? bmiRaw.toFixed(1) : '—';
    const bpRaw = safeNumber(values.HighBP, NaN);
    const bpText = !Number.isFinite(bpRaw) ? '—' : (bpRaw >= 1 ? 'Tinggi' : 'Normal');
    return 'Usia ' + ageText + ' · BMI ' + bmiText + ' · Tensi ' + bpText;
  }

  function updateSimBaselineInfo() {
    const infoEl = byId('sim-baseline-info');
    if (!infoEl) {
      return;
    }
    const prefix = simBaselineLabel ? simBaselineLabel + ' · ' : '';
    infoEl.textContent = 'Baseline: ' + prefix + profileSummary(simBaseline);
  }

  function markSimPresetActive(label) {
    document.querySelectorAll('[data-sim-preset]').forEach(function (btn) {
      const isActive = !!label && btn.dataset.simPreset === label;
      btn.classList.toggle('is-active', isActive);
      btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
    });
  }

  function setSimBaseline(values, label, options) {
    const opts = options || {};
    if (!values || typeof values !== 'object') {
      return;
    }
    simBaseline = Object.assign({}, values);
    simBaselineLabel = label ? String(label) : '';
    updateSimBaselineInfo();
    markSimPresetActive(opts.markPreset ? label : null);
    if (opts.syncFields) {
      syncWhatIfValues(simBaseline, !!opts.flash);
    }
  }

  function renderScreeningHistory() {
    const body = byId('screening-history-body');
    if (!body) {
      return;
    }
    body.innerHTML = '';
    if (!screeningHistory.length) {
      return;
    }
    screeningHistory.forEach(function (entry) {
      if (!entry || !entry.result) {
        return;
      }
      const result = entry.result;
      const models = result.models && typeof result.models === 'object' ? result.models : {};
      const consensus = result.consensus && typeof result.consensus === 'object' ? result.consensus : {};
      const row = document.createElement('tr');

      function appendCell(text) {
        const td = document.createElement('td');
        td.textContent = text;
        row.appendChild(td);
        return td;
      }

      appendCell(formatClockTime(entry.time));
      appendCell(profileSummary(entry.baseline || result.input));
      MODEL_KEYS.forEach(function (key) {
        appendCell(formatPercentValue(modelRiskPercent(models[key])));
      });
      appendCell(formatPercentValue(consensusProbability(consensus) * 100));

      const riskClass = riskClassFromConsensus(consensus, consensusProbability(consensus));
      const badgeInfo = {
        low: { cls: 'badge-ok', text: 'Risiko Rendah' },
        moderate: { cls: 'badge-warn', text: 'Risiko Sedang' },
        high: { cls: 'badge-high', text: 'Risiko Tinggi' }
      }[riskClass];
      const badgeCell = document.createElement('td');
      const badge = document.createElement('span');
      badge.className = 'badge ' + badgeInfo.cls;
      badge.textContent = badgeInfo.text;
      badgeCell.appendChild(badge);
      row.appendChild(badgeCell);

      const actionCell = document.createElement('td');
      const loadBtn = document.createElement('button');
      loadBtn.type = 'button';
      loadBtn.className = 'btn btn-small history-load-btn';
      loadBtn.textContent = 'Muat';
      loadBtn.addEventListener('click', function () {
        loadHistoryEntry(entry);
      });
      actionCell.appendChild(loadBtn);
      row.appendChild(actionCell);

      body.appendChild(row);
    });
  }

  function loadHistoryEntry(entry) {
    if (!entry || !entry.result) {
      return;
    }
    const baseline = entry.baseline && typeof entry.baseline === 'object'
      ? entry.baseline
      : (entry.result.input && typeof entry.result.input === 'object' ? entry.result.input : {});
    Object.keys(baseline).forEach(function (name) {
      setFormField(name, baseline[name], true);
    });
    syncWhatIfValues(baseline, true);
    document.querySelectorAll('.btn-preset[data-preset]').forEach(function (btn) {
      btn.classList.remove('is-active');
    });
    applyScreeningResult(entry.result, baseline, { skipHistory: true });
    activateTab('screening');
    window.requestAnimationFrame(function () {
      const target = byId('screening-form') || byId('panel-screening');
      if (target && typeof target.scrollIntoView === 'function') {
        target.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    });
  }

  function xgbShapMap(result) {
    const map = {};
    const list = result && result.explanations && Array.isArray(result.explanations.xgboost)
      ? result.explanations.xgboost
      : [];
    list.forEach(function (item) {
      if (!item || !item.feature) {
        return;
      }
      const meta = schemaByName[item.feature];
      map[item.feature] = {
        value: safeNumber(item.value, 0),
        label: item.label || (meta && meta.label) || item.feature
      };
    });
    return map;
  }

  function renderSimXaiDiffBars(before, after) {
    const container = byId('sim-xai-diff-bars');
    if (!container) {
      return;
    }
    container.innerHTML = '';
    const beforeMap = xgbShapMap(before);
    const afterMap = xgbShapMap(after);
    const features = [];
    Object.keys(afterMap).forEach(function (feature) {
      features.push(feature);
    });
    Object.keys(beforeMap).forEach(function (feature) {
      if (features.indexOf(feature) === -1) {
        features.push(feature);
      }
    });
    const diffs = features.map(function (feature) {
      const beforeEntry = beforeMap[feature] || { value: 0 };
      const afterEntry = afterMap[feature] || { value: 0 };
      return {
        feature: feature,
        label: afterEntry.label || beforeEntry.label || feature,
        diff: afterEntry.value - beforeEntry.value
      };
    }).filter(function (item) {
      return Math.abs(item.diff) > 0.000001;
    }).sort(function (a, b) {
      return Math.abs(b.diff) - Math.abs(a.diff);
    }).slice(0, 6);

    if (!diffs.length) {
      const empty = document.createElement('p');
      empty.className = 'xai-empty';
      empty.textContent = 'Belum ada perubahan kontribusi fitur XGBoost dari simulasi ini.';
      container.appendChild(empty);
      return;
    }

    const maxAbs = diffs.reduce(function (acc, item) {
      return Math.max(acc, Math.abs(item.diff));
    }, 0);

    diffs.forEach(function (item) {
      const isReduced = item.diff < 0;
      const color = isReduced ? '#6ba086' : '#bf6b6e';
      const row = document.createElement('div');
      row.className = 'xai-bar-row sim-xai-diff-row';

      const labelEl = document.createElement('span');
      labelEl.className = 'xai-bar-label';
      labelEl.textContent = item.label;
      labelEl.title = item.label + ' (' + item.feature + ')';

      const track = document.createElement('div');
      track.className = 'xai-bar-track';

      const fill = document.createElement('div');
      fill.className = 'xai-bar-fill';
      fill.style.position = 'absolute';
      fill.style.top = '0';
      fill.style.left = '0';
      fill.style.height = '100%';
      fill.style.backgroundColor = color;
      fill.style.borderRadius = '4px';
      fill.style.width = (maxAbs > 0 ? clamp((Math.abs(item.diff) / maxAbs) * 100, 0, 100) : 0).toFixed(1) + '%';
      track.appendChild(fill);

      const valueEl = document.createElement('span');
      valueEl.className = 'xai-bar-value';
      valueEl.textContent = (item.diff > 0 ? '+' : '') + item.diff.toFixed(3);
      valueEl.style.color = color;

      row.append(labelEl, track, valueEl);
      container.appendChild(row);
    });
  }

  function updateGauge(consensus, options) {
    const opts = options || {};
    const prob = consensusProbability(consensus);
    const percent = prob * 100;
    const riskClass = riskClassFromConsensus(consensus, prob);

    const wrap = byId('gauge-wrap');
    if (wrap) {
      wrap.classList.remove('risk-low', 'risk-moderate', 'risk-high');
      wrap.classList.add('risk-' + riskClass);
    }

    const badge = byId('risk-badge');
    if (badge) {
      const badgeInfo = {
        low: { cls: 'badge-ok', text: 'Risiko Rendah' },
        moderate: { cls: 'badge-warn', text: 'Risiko Sedang' },
        high: { cls: 'badge-high', text: 'Risiko Tinggi' }
      }[riskClass];
      badge.className = 'badge ' + badgeInfo.cls;
      badge.textContent = badgeInfo.text;
    }

    ecgController.setMode(riskClass);

    const arc = byId('gauge-arc');
    if (arc) {
      arc.setAttribute('stroke-dasharray', '100');
      if (opts.fromZero) {
        arc.style.transition = 'none';
        arc.style.strokeDashoffset = '100';
        void arc.getBoundingClientRect();
        arc.style.transition = '';
      }
      if (gaugeState.arcRaf) {
        window.cancelAnimationFrame(gaugeState.arcRaf);
      }
      gaugeState.arcRaf = window.requestAnimationFrame(function () {
        gaugeState.arcRaf = null;
        arc.style.strokeDashoffset = String(100 - percent);
      });
    }

    const percentEl = byId('gauge-percent');
    if (percentEl) {
      if (gaugeState.countRaf) {
        window.cancelAnimationFrame(gaugeState.countRaf);
        gaugeState.countRaf = null;
      }
      let startValue = gaugeState.value;
      if (opts.fromZero) {
        startValue = 0;
        gaugeState.value = 0;
        percentEl.textContent = '0%';
      }
      const targetValue = percent;
      const duration = 850;
      const startTime = performance.now();

      function tick(now) {
        const t = clamp((now - startTime) / duration, 0, 1);
        const eased = 1 - Math.pow(1 - t, 3);
        const current = startValue + (targetValue - startValue) * eased;
        gaugeState.value = current;
        percentEl.textContent = current.toFixed(1) + '%';
        if (t < 1) {
          gaugeState.countRaf = window.requestAnimationFrame(tick);
        } else {
          gaugeState.value = targetValue;
          percentEl.textContent = targetValue.toFixed(1) + '%';
          gaugeState.countRaf = null;
        }
      }

      gaugeState.countRaf = window.requestAnimationFrame(tick);
    }
  }

  function updateConsensus(result) {
    const models = result && result.models && typeof result.models === 'object' ? result.models : {};
    MODEL_KEYS.forEach(function (key) {
      const probEl = byId('model-prob-' + key);
      const badgeEl = byId('model-badge-' + key);
      const thresholdEl = byId('model-threshold-' + key);
      const barEl = byId('model-bar-' + key);
      const markerEl = byId('model-marker-' + key);
      const entry = models[key];

      if (entry && typeof entry === 'object') {
        const probability = safeNumber(entry.probability, NaN);
        const riskPercentRaw = safeNumber(entry.risk_percent, NaN);
        const riskPercent = Number.isFinite(riskPercentRaw)
          ? riskPercentRaw
          : (Number.isFinite(probability) ? probability * 100 : NaN);
        if (probEl) {
          probEl.textContent = Number.isFinite(riskPercent) ? riskPercent.toFixed(1) + '%' : '—';
        }

        const threshold = safeNumber(entry.threshold, NaN);
        const positive = typeof entry.positive_vote === 'boolean'
          ? entry.positive_vote
          : (Number.isFinite(probability) && Number.isFinite(threshold) ? probability >= threshold : false);

        if (badgeEl) {
          badgeEl.className = 'badge ' + (positive ? 'badge-high' : 'badge-ok');
          badgeEl.textContent = positive ? 'Berisiko' : 'Aman';
        }
        if (thresholdEl) {
          thresholdEl.textContent = Number.isFinite(threshold) ? threshold.toFixed(2) : '—';
        }
        if (barEl) {
          const barPercent = Number.isFinite(riskPercent) ? riskPercent : 0;
          barEl.style.width = barPercent.toFixed(1) + '%';
          barEl.setAttribute('aria-valuenow', barPercent.toFixed(1));
          barEl.classList.toggle('is-risk', positive);
          barEl.classList.toggle('is-safe', !positive);
        }
        if (markerEl) {
          const markerPos = Number.isFinite(threshold) ? clamp(threshold * 100, 0, 100) : 0;
          markerEl.style.left = markerPos.toFixed(1) + '%';
        }
      } else {
        if (probEl) {
          probEl.textContent = '—';
        }
        if (badgeEl) {
          badgeEl.className = 'badge badge-muted';
          badgeEl.textContent = '—';
        }
        if (thresholdEl) {
          thresholdEl.textContent = '—';
        }
        if (barEl) {
          barEl.style.width = '0.0%';
          barEl.setAttribute('aria-valuenow', '0.0');
          barEl.classList.remove('is-risk', 'is-safe');
        }
        if (markerEl) {
          markerEl.style.left = '0.0%';
        }
      }
    });

    const consensus = result && result.consensus && typeof result.consensus === 'object' ? result.consensus : {};
    const totalModels = safeNumber(consensus.total_models, Object.keys(models).length);
    const votes = safeNumber(consensus.high_risk_votes, 0);
    const votesEl = byId('consensus-votes');
    if (votesEl) {
      votesEl.textContent = votes + ' / ' + totalModels + ' model menyatakan risiko tinggi';
    }
  }

  function cancelXaiAnimations() {
    xaiRafIds.forEach(function (id) {
      window.cancelAnimationFrame(id);
    });
    xaiRafIds = new Set();
  }

  function animateBarWidth(fill, targetWidth, delay) {
    const duration = 560;
    const startAt = performance.now() + (delay || 0);

    function step(now) {
      if (now < startAt) {
        xaiRafIds.add(window.requestAnimationFrame(step));
        return;
      }
      const t = clamp((now - startAt) / duration, 0, 1);
      const eased = 1 - Math.pow(1 - t, 3);
      fill.style.width = (targetWidth * eased).toFixed(3) + '%';
      if (t < 1) {
        xaiRafIds.add(window.requestAnimationFrame(step));
      } else {
        fill.style.width = targetWidth + '%';
      }
    }

    xaiRafIds.add(window.requestAnimationFrame(step));
  }

  function formatXaiValue(value, isAttention) {
    if (isAttention) {
      return value.toFixed(1) + '%';
    }
    if (Math.abs(value) < 0.0005) {
      return '0.000';
    }
    return (value > 0 ? '+' : '') + value.toFixed(3);
  }

  function joinIndo(items) {
    if (!items.length) {
      return '';
    }
    if (items.length === 1) {
      return items[0];
    }
    if (items.length === 2) {
      return items[0] + ' dan ' + items[1];
    }
    return items.slice(0, -1).join(', ') + ', dan ' + items[items.length - 1];
  }

  function renderXai(modelKey) {
    currentXaiModel = modelKey;
    const modelLabel = MODEL_LABELS[modelKey] || modelKey;

    document.querySelectorAll('[data-xai-model]').forEach(function (btn) {
      const isActive = btn.dataset.xaiModel === modelKey;
      btn.classList.toggle('is-active', isActive);
      btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
    });

    const container = byId('xai-bars');
    const summaryEl = byId('xai-summary');
    cancelXaiAnimations();

    if (!container) {
      return;
    }
    container.innerHTML = '';

    const rawList = lastResult && lastResult.explanations && Array.isArray(lastResult.explanations[modelKey])
      ? lastResult.explanations[modelKey]
      : [];
    const items = rawList.slice(0, 8);

    if (!items.length) {
      const empty = document.createElement('p');
      empty.className = 'xai-empty';
      if (lastResult) {
        empty.textContent = 'Belum ada atribusi fitur untuk ' + modelLabel + '.';
        if (summaryEl) {
          summaryEl.textContent = 'Atribusi fitur ' + modelLabel + ' belum tersedia untuk pasien ini.';
        }
      } else {
        empty.textContent = 'Jalankan skrining untuk melihat faktor risiko yang paling memengaruhi prediksi.';
        if (summaryEl) {
          summaryEl.textContent = 'Jalankan skrining untuk melihat faktor risiko yang paling memengaruhi prediksi.';
        }
      }
      container.appendChild(empty);
      return;
    }

    const isAttention = modelKey === 'tabnet';
    const maxAbs = items.reduce(function (acc, item) {
      return Math.max(acc, Math.abs(safeNumber(item && item.value, 0)));
    }, 0);

    if (summaryEl) {
      const topThree = items.slice(0, 3).map(function (item) {
        const value = safeNumber(item && item.value, 0);
        const label = (item && (item.label || item.feature)) || 'Fitur';
        if (isAttention) {
          return label + ' (' + value.toFixed(1) + '%)';
        }
        let effect = 'netral';
        if (value > 0 || (item && item.direction === 'up')) {
          effect = 'mendorong risiko naik';
        } else if (value < 0 || (item && item.direction === 'down')) {
          effect = 'menurunkan risiko';
        }
        return label + ' (' + effect + ')';
      });
      summaryEl.textContent = 'Faktor dominan menurut ' + modelLabel + ': ' + joinIndo(topThree) + '.';
    }

    items.forEach(function (item, index) {
      const value = safeNumber(item && item.value, 0);
      const labelText = (item && (item.label || item.feature)) || ('Fitur ' + (index + 1));

      const row = document.createElement('div');
      row.className = 'xai-bar-row';

      const labelEl = document.createElement('span');
      labelEl.className = 'xai-bar-label';
      labelEl.textContent = labelText;
      labelEl.title = labelText;

      const track = document.createElement('div');
      track.className = 'xai-bar-track';

      const fill = document.createElement('div');
      fill.className = 'xai-bar-fill';
      fill.style.position = 'absolute';
      fill.style.top = '0';
      fill.style.left = '0';
      fill.style.height = '100%';
      fill.style.width = '0%';
      fill.style.transition = 'none';

      let targetWidth = 0;

      if (isAttention) {
        fill.classList.add('is-attention');
        targetWidth = maxAbs > 0 ? clamp((Math.abs(value) / maxAbs) * 100, 0, 100) : 0;
      } else {
        const isDown = (item && item.direction === 'down') || ((!item || item.direction !== 'up') && value < 0);
        targetWidth = maxAbs > 0 ? clamp((Math.abs(value) / maxAbs) * 50, 0, 50) : 0;
        if (isDown) {
          fill.classList.add('is-down');
          fill.style.left = '0';
          fill.style.marginLeft = (50 - targetWidth) + '%';
        } else {
          fill.classList.add('is-up');
          fill.style.left = '50%';
          fill.style.marginLeft = '0%';
        }
      }

      track.appendChild(fill);

      const valueEl = document.createElement('span');
      valueEl.className = 'xai-bar-value';
      valueEl.textContent = formatXaiValue(value, isAttention);

      row.append(labelEl, track, valueEl);
      container.appendChild(row);

      animateBarWidth(fill, targetWidth, index * 30);
    });
  }

  function initXaiSwitches() {
    document.querySelectorAll('[data-xai-model]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        renderXai(btn.dataset.xaiModel);
      });
    });
  }

  function resetWhatIfResult() {
    const empty = byId('whatif-empty');
    const comparison = byId('whatif-comparison');
    if (empty) {
      empty.hidden = false;
    }
    if (comparison) {
      comparison.hidden = true;
    }
  }

  function applyScreeningResult(result, payload, options) {
    const opts = options || {};
    lastResult = result;
    const source = result && result.input && typeof result.input === 'object' ? result.input : payload;
    lastBaseline = {};
    schema.forEach(function (feature) {
      if (!feature || !feature.name) {
        return;
      }
      if (source && Object.prototype.hasOwnProperty.call(source, feature.name)) {
        const numeric = Number(source[feature.name]);
        lastBaseline[feature.name] = Number.isFinite(numeric) ? numeric : source[feature.name];
      }
    });
    if (source && typeof source === 'object') {
      Object.keys(source).forEach(function (key) {
        if (!Object.prototype.hasOwnProperty.call(lastBaseline, key)) {
          lastBaseline[key] = source[key];
        }
      });
    }

    simBaseline = lastBaseline;
    simBaselineLabel = 'Hasil skrining';
    updateSimBaselineInfo();
    markSimPresetActive(null);
    syncWhatIfValues(simBaseline, false);

    if (!opts.skipHistory) {
      screeningHistory.unshift({
        time: new Date(),
        result: result,
        baseline: Object.assign({}, lastBaseline)
      });
      if (screeningHistory.length > 10) {
        screeningHistory.length = 10;
      }
      renderScreeningHistory();
    }

    updateGauge(result && result.consensus ? result.consensus : {}, { fromZero: true });
    updateConsensus(result);
    renderXai(currentXaiModel);
    if (window.CardioHeart3D && typeof window.CardioHeart3D.updateScreening === 'function') {
      window.CardioHeart3D.updateScreening(lastBaseline, result);
    }

    const whatIfSection = byId('whatif-section');
    if (whatIfSection) {
      syncWhatIfValues(lastBaseline);
      resetWhatIfResult();
      whatIfSection.hidden = false;
    }

    if (window.innerWidth <= 1024) {
      const resultCol = document.querySelector('.result-col');
      if (resultCol) {
        resultCol.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    }
  }

  function collectScreeningPayload() {
    const payload = {};
    const errors = [];
    const invalidEls = [];

    schema.forEach(function (feature) {
      if (!feature || !feature.name) {
        return;
      }
      const el = byId('field-' + feature.name);
      if (!el) {
        return;
      }
      const raw = String(el.value == null ? '' : el.value).trim();
      const isSelect = el.tagName === 'SELECT';
      const numeric = Number(raw);
      let error = '';

      if (!isSelect && raw === '') {
        error = (feature.label || feature.name) + ' wajib diisi.';
      } else if (raw === '' || !Number.isFinite(numeric)) {
        error = (feature.label || feature.name) + ' harus berupa angka.';
      } else {
        const min = safeNumber(feature.min, -Infinity);
        const max = safeNumber(feature.max, Infinity);
        if (numeric < min || numeric > max) {
          error = (feature.label || feature.name) + ' harus di antara ' + feature.min + ' dan ' + feature.max + '.';
        }
      }

      if (error) {
        errors.push(error);
        invalidEls.push(el);
        el.classList.add('invalid');
      } else {
        el.classList.remove('invalid');
        payload[feature.name] = numeric;
      }
    });

    return { payload: payload, errors: errors, invalidEls: invalidEls };
  }

  function collectWhatIfOverrides() {
    const overrides = {};
    const errors = [];
    const invalidEls = [];
    const fields = [];

    document.querySelectorAll('[data-whatif]').forEach(function (el) {
      fields.push({ el: el, name: el.dataset.whatif });
    });
    document.querySelectorAll('[id^="whatif-field-"]').forEach(function (el) {
      const name = el.id.slice('whatif-field-'.length);
      const exists = fields.some(function (item) {
        return item.el === el;
      });
      if (!exists && name) {
        fields.push({ el: el, name: name });
      }
    });

    fields.forEach(function (entry) {
      const el = entry.el;
      const name = entry.name;
      if (!name) {
        return;
      }
      const feature = schemaByName[name];
      const raw = String(el.value == null ? '' : el.value).trim();
      const numeric = Number(raw);

      if (raw === '' || !Number.isFinite(numeric)) {
        errors.push((feature && feature.label ? feature.label : name) + ' harus berupa angka.');
        el.classList.add('invalid');
        invalidEls.push(el);
        return;
      }
      if (feature) {
        const min = safeNumber(feature.min, -Infinity);
        const max = safeNumber(feature.max, Infinity);
        if (numeric < min || numeric > max) {
          errors.push((feature.label || name) + ' harus di antara ' + feature.min + ' dan ' + feature.max + '.');
          el.classList.add('invalid');
          invalidEls.push(el);
          return;
        }
      }
      el.classList.remove('invalid');
      overrides[name] = numeric;
    });

    return { overrides: overrides, errors: errors, invalidEls: invalidEls };
  }

  function modelRiskPercent(entry) {
    if (!entry || typeof entry !== 'object') {
      return NaN;
    }
    const probability = safeNumber(entry.probability, NaN);
    const riskPercentRaw = safeNumber(entry.risk_percent, NaN);
    if (Number.isFinite(riskPercentRaw)) {
      return riskPercentRaw;
    }
    return Number.isFinite(probability) ? probability * 100 : NaN;
  }

  function setDeltaClass(el, cls) {
    if (!el) {
      return;
    }
    el.classList.remove('delta-good', 'delta-bad', 'delta-neutral');
    el.classList.add(cls);
  }

  function renderWhatIfComparison(before, after, delta) {
    const empty = byId('whatif-empty');
    const comparison = byId('whatif-comparison');
    if (empty) {
      empty.hidden = true;
    }
    if (comparison) {
      comparison.hidden = false;
    }

    const beforeConsensus = before && before.consensus ? before.consensus : {};
    const afterConsensus = after && after.consensus ? after.consensus : {};
    const beforePct = consensusProbability(beforeConsensus) * 100;
    const afterPct = consensusProbability(afterConsensus) * 100;
    let deltaPct = safeNumber(delta && delta.avg_percent, NaN);
    if (!Number.isFinite(deltaPct)) {
      deltaPct = afterPct - beforePct;
    }
    const deltaDisplay = Math.abs(deltaPct) < 0.05 ? 0 : deltaPct;
    const deltaClass = deltaDisplay < 0 ? 'delta-good' : (deltaDisplay > 0 ? 'delta-bad' : 'delta-neutral');

    const beforeValueEl = byId('whatif-before-value');
    if (beforeValueEl) {
      beforeValueEl.textContent = beforePct.toFixed(1) + '%';
    }
    const afterValueEl = byId('whatif-after-value');
    if (afterValueEl) {
      afterValueEl.textContent = afterPct.toFixed(1) + '%';
    }
    const deltaValueEl = byId('whatif-delta-value');
    if (deltaValueEl) {
      deltaValueEl.textContent = (deltaDisplay > 0 ? '+' : '') + deltaDisplay.toFixed(1) + '%';
      setDeltaClass(deltaValueEl, deltaClass);
    }

    const beforeModels = before && before.models && typeof before.models === 'object' ? before.models : {};
    const afterModels = after && after.models && typeof after.models === 'object' ? after.models : {};
    const deltaParts = [];

    MODEL_KEYS.forEach(function (key) {
      const beforePctModel = modelRiskPercent(beforeModels[key]);
      const afterPctModel = modelRiskPercent(afterModels[key]);
      const hasBefore = Number.isFinite(beforePctModel);
      const hasAfter = Number.isFinite(afterPctModel);
      const dPct = hasBefore && hasAfter ? afterPctModel - beforePctModel : NaN;
      const roundedDelta = Number.isFinite(dPct) && Math.abs(dPct) >= 0.05 ? dPct : 0;

      const beforeBar = byId('whatif-before-' + key);
      if (beforeBar) {
        beforeBar.style.width = (hasBefore ? clamp(beforePctModel, 0, 100) : 0).toFixed(1) + '%';
      }
      const beforeText = byId('whatif-before-pct-' + key);
      if (beforeText) {
        beforeText.textContent = hasBefore ? beforePctModel.toFixed(1) + '%' : '—';
      }

      const afterBar = byId('whatif-after-' + key);
      if (afterBar) {
        afterBar.style.width = (hasAfter ? clamp(afterPctModel, 0, 100) : 0).toFixed(1) + '%';
        afterBar.classList.toggle('is-improved', Number.isFinite(dPct) && roundedDelta < 0);
        afterBar.classList.toggle('is-worsened', Number.isFinite(dPct) && roundedDelta > 0);
      }
      const afterText = byId('whatif-after-pct-' + key);
      if (afterText) {
        afterText.textContent = hasAfter ? afterPctModel.toFixed(1) + '%' : '—';
      }

      const deltaEl = byId('whatif-delta-' + key);
      if (deltaEl) {
        deltaEl.textContent = Number.isFinite(dPct)
          ? (roundedDelta > 0 ? '+' : '') + roundedDelta.toFixed(1) + '%'
          : '—';
        const modelDeltaClass = roundedDelta < 0 ? 'delta-good' : (roundedDelta > 0 ? 'delta-bad' : 'delta-neutral');
        setDeltaClass(deltaEl, modelDeltaClass);
      }

      if (Number.isFinite(dPct)) {
        deltaParts.push(MODEL_LABELS[key] + ' ' + (roundedDelta > 0 ? '+' : '') + roundedDelta.toFixed(1));
      }
    });

    let noteText = 'Tingkat risiko: ' + riskLevelLabel(beforeConsensus) + ' → ' + riskLevelLabel(afterConsensus) + '.';
    if (deltaParts.length) {
      noteText += ' Perubahan per model (poin persen): ' + deltaParts.join(', ') + '.';
    }
    const noteEl = byId('whatif-risk-note');
    if (noteEl) {
      noteEl.textContent = noteText;
    }
  }

  function applySimulation(data) {
    const before = data && data.before ? data.before : {};
    const after = data && data.after ? data.after : null;
    if (!after || !after.consensus) {
      throw new Error('Respons simulasi tidak lengkap.');
    }
    renderWhatIfComparison(before, after, data && data.delta ? data.delta : {});
    lastResult = after;
    updateGauge(after.consensus, { fromZero: false });
    updateConsensus(after);
    renderXai(currentXaiModel);
    const afterConsensus = after.consensus || {};
    simEcgController.setMode(riskClassFromConsensus(afterConsensus, consensusProbability(afterConsensus)));
    renderSimXaiDiffBars(before, after);
    if (window.CardioHeart3D && typeof window.CardioHeart3D.updateSimulation === 'function') {
      window.CardioHeart3D.updateSimulation(before, after);
    }
  }

  function setProgressUI(prefix, percent, stageText) {
    const panel = byId(prefix + '-progress');
    const stageEl = byId(prefix + '-progress-stage');
    const pctEl = byId(prefix + '-progress-pct');
    const trackEl = byId(prefix + '-progress-track');
    const fillEl = byId(prefix + '-progress-fill');
    const clamped = clamp(Math.round(safeNumber(percent, 0)), 0, 100);

    if (panel) {
      panel.hidden = false;
    }
    if (stageEl && stageText) {
      stageEl.textContent = stageText;
    }
    if (pctEl) {
      pctEl.textContent = clamped + '%';
    }
    if (trackEl) {
      trackEl.setAttribute('aria-valuenow', String(clamped));
    }
    if (fillEl) {
      fillEl.style.width = clamped + '%';
      fillEl.classList.toggle('is-complete', clamped >= 100);
    }
  }

  function hideProgressUI(prefix) {
    const panel = byId(prefix + '-progress');
    if (panel) {
      panel.hidden = true;
    }
  }

  async function streamJsonPost(streamUrl, fallbackUrl, payload, onProgress) {
    const response = await fetch(streamUrl, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'Accept': 'application/x-ndjson, application/json'
      },
      body: JSON.stringify(payload)
    });

    if (!response.ok) {
      if (response.status === 404 && fallbackUrl) {
        const fbRes = await fetch(fallbackUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
          body: JSON.stringify(payload)
        });
        const fbData = await fbRes.json().catch(function () { return {}; });
        if (!fbRes.ok) {
          throw new Error(fbData && fbData.error ? fbData.error : 'Permintaan gagal (status ' + fbRes.status + ').');
        }
        return fbData;
      }
      const errData = await response.json().catch(function () { return {}; });
      throw new Error(errData && errData.error ? errData.error : 'Permintaan gagal (status ' + response.status + ').');
    }

    if (!response.body || typeof response.body.getReader !== 'function') {
      const jsonData = await response.json().catch(function () { return {}; });
      return jsonData && jsonData.data ? jsonData.data : jsonData;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let finalData = null;

    while (true) {
      const chunk = await reader.read();
      if (chunk.done) {
        break;
      }
      buffer += decoder.decode(chunk.value, { stream: true });
      const lines = buffer.split('\n');
      buffer = lines.pop() || '';
      lines.forEach(function (line) {
        const trimmed = line.trim();
        if (!trimmed) {
          return;
        }
        let evt = null;
        try {
          evt = JSON.parse(trimmed);
        } catch (err) {
          return;
        }
        if (evt.type === 'progress' && typeof onProgress === 'function') {
          onProgress(evt.percent, evt.stage);
        } else if (evt.type === 'done') {
          finalData = evt.data;
        } else if (evt.type === 'error') {
          throw new Error(evt.error || 'Terjadi kesalahan saat memproses.');
        }
      });
    }

    if (buffer.trim()) {
      try {
        const lastEvt = JSON.parse(buffer.trim());
        if (lastEvt.type === 'progress' && typeof onProgress === 'function') {
          onProgress(lastEvt.percent, lastEvt.stage);
        } else if (lastEvt.type === 'done') {
          finalData = lastEvt.data;
        }
      } catch (err) {
        // Abaikan sisa buffer non-JSON
      }
    }

    if (!finalData) {
      throw new Error('Respons streaming tidak lengkap.');
    }
    return finalData;
  }

  async function handleSimulate() {
    if (busy) {
      return;
    }
    const baseline = simBaseline || lastBaseline;
    if (!baseline) {
      showError('Jalankan skrining terlebih dahulu sebelum simulasi.');
      return;
    }
    const collected = collectWhatIfOverrides();
    if (collected.errors.length) {
      showError(collected.errors.slice(0, 3).join(' '));
      if (collected.invalidEls.length) {
        collected.invalidEls[0].focus();
      }
      return;
    }

    busy = true;
    setBusyUI(true);
    clearError();
    ecgController.setMode('processing');
    simEcgController.setMode('processing');
    setProgressUI('sim', 4, 'Memvalidasi baseline & skenario...');

    try {
      const data = await streamJsonPost(
        '/api/simulate-stream',
        '/api/simulate',
        { baseline: baseline, overrides: collected.overrides },
        function (percent, stageText) {
          setProgressUI('sim', percent, stageText);
        }
      );
      setProgressUI('sim', 100, 'Simulasi selesai');
      applySimulation(data);
      clearError();
    } catch (err) {
      hideProgressUI('sim');
      showError(err && err.message ? err.message : 'Terjadi kesalahan saat simulasi.');
      restoreEcg();
      simEcgController.setMode('idle');
    } finally {
      busy = false;
      setBusyUI(false);
    }
  }

  async function handleScreeningSubmit(event) {
    if (event) {
      event.preventDefault();
    }
    if (busy) {
      return;
    }

    const collected = collectScreeningPayload();
    if (collected.errors.length) {
      showError(collected.errors.slice(0, 3).join(' '));
      if (collected.invalidEls.length) {
        collected.invalidEls[0].focus();
      }
      return;
    }

    busy = true;
    setBusyUI(true);
    clearError();
    resetWhatIfResult();
    const runId = ++activeRunId;
    resetStepper();
    setStepperStep(1);
    setProgressUI('screening', 4, 'Mengirim 21 fitur pasien...');
    ecgController.setMode('processing');

    try {
      const data = await streamJsonPost(
        '/api/predict-stream',
        '/api/predict',
        collected.payload,
        function (percent, stageText) {
          if (runId !== activeRunId) {
            return;
          }
          setProgressUI('screening', percent, stageText);
          if (percent >= 75) {
            setStepperStep(3);
          } else if (percent >= 20) {
            setStepperStep(2);
          } else {
            setStepperStep(1);
          }
        }
      );
      if (runId !== activeRunId) {
        return;
      }
      setProgressUI('screening', 100, 'Selesai · Konsensus & penjelasan XAI siap');
      applyScreeningResult(data, collected.payload);
      markStepperDone();
      clearError();
    } catch (err) {
      if (runId !== activeRunId) {
        return;
      }
      resetStepper();
      hideProgressUI('screening');
      restoreEcg();
      showError(err && err.message ? err.message : 'Terjadi kesalahan saat memproses prediksi.');
    } finally {
      if (runId === activeRunId) {
        busy = false;
        setBusyUI(false);
      }
    }
  }

  function readAnalyticsData() {
    const el = byId('analytics-data');
    let parsed = null;
    if (el) {
      try {
        parsed = JSON.parse(el.textContent || '{}');
      } catch (err) {
        parsed = null;
      }
    }
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
      analyticsData = parsed;
    } else if (dashboardMetrics && typeof dashboardMetrics === 'object') {
      analyticsData = dashboardMetrics;
    } else {
      analyticsData = {};
    }
    return analyticsData;
  }

  function normalizeMetricMode(value) {
    const raw = String(value == null ? 'optimal' : value).trim().toLowerCase();
    if (raw === 'default_05' || raw === 'default' || raw === 'default-05' || raw === '05' || raw === '0.5') {
      return 'default_05';
    }
    return 'optimal';
  }

  function getClassCounts(eda) {
    const source = eda && (eda.unique_class_counts || eda.raw_class_counts || eda.class_counts);
    if (Array.isArray(source)) {
      return [safeNumber(source[0], 0), safeNumber(source[1], 0)];
    }
    if (source && typeof source === 'object') {
      const zero = source['0'] != null ? source['0'] : (source.negative != null ? source.negative : source.neg);
      const one = source['1'] != null ? source['1'] : (source.positive != null ? source.positive : source.pos);
      return [safeNumber(zero, 0), safeNumber(one, 0)];
    }
    return [0, 0];
  }

  function getCorrelationEntries(eda) {
    const raw = eda && eda.top_correlations;
    let entries = [];
    if (Array.isArray(raw)) {
      entries = raw.map(function (item) {
        if (Array.isArray(item)) {
          return { label: String(item[0]), value: safeNumber(item[1], 0) };
        }
        if (item && typeof item === 'object') {
          const value = item.value != null ? item.value : item.correlation;
          return {
            label: String(item.feature || item.name || item.label || ''),
            value: safeNumber(value, 0)
          };
        }
        return { label: '', value: 0 };
      });
    } else if (raw && typeof raw === 'object') {
      entries = Object.keys(raw).map(function (key) {
        return { label: String(key), value: safeNumber(raw[key], 0) };
      });
    }
    return entries
      .filter(function (entry) {
        return entry.label !== '';
      })
      .sort(function (a, b) {
        return Math.abs(b.value) - Math.abs(a.value);
      })
      .slice(0, 10);
  }

  function getModelMetricsForMode(models, key, mode) {
    const entry = models && models[key];
    if (!entry || typeof entry !== 'object') {
      return {};
    }
    let raw = entry[mode];
    if (!raw || typeof raw !== 'object') {
      raw = entry.optimal || entry.default_05 || entry;
    }
    if (raw && raw.metrics && typeof raw.metrics === 'object') {
      return raw.metrics;
    }
    return raw && typeof raw === 'object' ? raw : {};
  }

  function baseBarOptions(extra) {
    const opts = extra || {};
    const options = {
      responsive: true,
      maintainAspectRatio: false,
      indexAxis: opts.indexAxis || 'x',
      plugins: {
        legend: {
          display: !opts.hideLegend,
          labels: {
            color: CHART_COLORS.text,
            boxWidth: 12,
            padding: 12
          }
        },
        tooltip: {
          backgroundColor: '#13161b',
          borderColor: CHART_COLORS.grid,
          borderWidth: 1,
          titleColor: '#eef0f4',
          bodyColor: CHART_COLORS.text
        }
      },
      scales: {
        x: {
          beginAtZero: true,
          grid: {
            color: CHART_COLORS.grid,
            display: opts.xGrid !== false
          },
          border: {
            color: CHART_COLORS.grid
          },
          ticks: {
            color: CHART_COLORS.text
          }
        },
        y: {
          beginAtZero: !!opts.yBeginAtZero,
          grid: {
            color: CHART_COLORS.grid,
            display: opts.yGrid !== false
          },
          border: {
            color: CHART_COLORS.grid
          },
          ticks: {
            color: CHART_COLORS.text
          }
        }
      }
    };

    if (opts.suggestedMax != null) {
      options.scales.y.suggestedMax = opts.suggestedMax;
    }
    if (opts.xTitle) {
      options.scales.x.title = { display: true, text: opts.xTitle, color: CHART_COLORS.text };
    }
    if (opts.yTitle) {
      options.scales.y.title = { display: true, text: opts.yTitle, color: CHART_COLORS.text };
    }
    if (opts.xTicksPrecision != null) {
      options.scales.x.ticks.precision = opts.xTicksPrecision;
    }
    if (opts.yTicksPrecision != null) {
      options.scales.y.ticks.precision = opts.yTicksPrecision;
    }
    return options;
  }

  function createAnalyticsChart(canvasId, config) {
    const canvas = byId(canvasId);
    if (!canvas) {
      return null;
    }
    const existing = analyticsCharts[canvasId];
    if (existing && typeof existing.destroy === 'function') {
      existing.destroy();
    }
    analyticsCharts[canvasId] = new window.Chart(canvas, config);
    return analyticsCharts[canvasId];
  }

  function getRiskRateEntry(riskRates, feature, value) {
    const raw = riskRates ? riskRates[feature] : null;
    if (Array.isArray(raw)) {
      const found = raw.find(function (item) {
        return item && Number(item.value) === Number(value);
      });
      if (found) {
        return found;
      }
      const indexed = raw[Number(value)];
      return indexed && typeof indexed === 'object' ? indexed : null;
    }
    if (raw && typeof raw === 'object') {
      const direct = raw[String(value)] != null ? raw[String(value)] : raw[value];
      if (direct && typeof direct === 'object') {
        return direct;
      }
      if (direct != null) {
        return { value: value, risk_pct: direct };
      }
    }
    return null;
  }

  function getRiskPct(riskRates, feature, value) {
    const entry = getRiskRateEntry(riskRates, feature, value);
    return entry ? safeNumber(entry.risk_pct, 0) : 0;
  }

  function normalizeShapPercentages(map) {
    const source = map && typeof map === 'object' ? map : {};
    let total = 0;
    Object.keys(source).forEach(function (feature) {
      const value = safeNumber(source[feature], 0);
      if (value > 0) {
        total += value;
      }
    });
    const normalized = {};
    Object.keys(source).forEach(function (feature) {
      const value = safeNumber(source[feature], 0);
      normalized[feature] = total > 0 ? (value / total) * 100 : 0;
    });
    return normalized;
  }

  function resolveTopFeatures(data, shap, normalizedShap) {
    let topFeatures = Array.isArray(data && data.top_features)
      ? data.top_features.slice(0, 10)
      : (Array.isArray(shap && shap.top_features) ? shap.top_features.slice(0, 10) : []);
    if (!topFeatures.length) {
      const totals = {};
      MODEL_KEYS.forEach(function (key) {
        const map = normalizedShap[key] || {};
        Object.keys(map).forEach(function (feature) {
          totals[feature] = (totals[feature] || 0) + map[feature];
        });
      });
      topFeatures = Object.keys(totals)
        .sort(function (a, b) {
          return totals[b] - totals[a];
        })
        .slice(0, 10);
    }
    return topFeatures.map(function (feature) {
      return String(feature);
    }).slice(0, 10);
  }

  function renderXaiRankingTable(normalizedShapParam, normalizedAttentionParam, topFeaturesParam) {
    const body = byId('xai-ranking-body');
    if (!body) {
      return;
    }
    if (!analyticsData) {
      readAnalyticsData();
    }
    const rawData = analyticsData && typeof analyticsData === 'object' ? analyticsData : {};
    const data = rawData.models
      ? rawData
      : (rawData.metrics && typeof rawData.metrics === 'object' ? rawData.metrics : rawData);
    const shap = data.shap_global && typeof data.shap_global === 'object' ? data.shap_global : {};

    const normalizedShap = normalizedShapParam || {};
    if (!normalizedShapParam) {
      MODEL_KEYS.forEach(function (key) {
        normalizedShap[key] = normalizeShapPercentages(shap[key]);
      });
    }
    const normalizedAttention = normalizedAttentionParam || normalizeShapPercentages(shap.tabnet_attention);
    const topFeatures = topFeaturesParam || resolveTopFeatures(data, shap, normalizedShap);

    body.innerHTML = '';
    if (!topFeatures.length) {
      const emptyRow = document.createElement('tr');
      const emptyCell = document.createElement('td');
      emptyCell.colSpan = 7;
      emptyCell.textContent = 'Data peringkat fitur global belum tersedia.';
      emptyRow.appendChild(emptyCell);
      body.appendChild(emptyRow);
      return;
    }

    topFeatures.slice(0, 10).forEach(function (feature, rankIdx) {
      const meta = schemaByName[feature];
      const label = featureLabels[feature] || (meta && meta.label ? meta.label : feature);
      const row = document.createElement('tr');
      const cells = [
        String(rankIdx + 1),
        feature,
        label,
        formatPercentValue(normalizedShap.xgboost ? normalizedShap.xgboost[feature] : NaN),
        formatPercentValue(normalizedShap.fnn ? normalizedShap.fnn[feature] : NaN),
        formatPercentValue(normalizedShap.tabnet ? normalizedShap.tabnet[feature] : NaN),
        formatPercentValue(normalizedAttention[feature])
      ];
      cells.forEach(function (text, index) {
        const td = document.createElement('td');
        if (index === 1) {
          const strong = document.createElement('strong');
          strong.textContent = text;
          td.appendChild(strong);
        } else {
          td.textContent = text;
        }
        row.appendChild(td);
      });
      body.appendChild(row);
    });
  }

  function renderRiskFactorChart(mode) {
    const validModes = ['binary', 'Age', 'GenHlth', 'Diabetes'];
    riskFactorMode = validModes.indexOf(mode) !== -1 ? mode : 'binary';

    document.querySelectorAll('[data-risk-factor]').forEach(function (btn) {
      const isActive = btn.dataset.riskFactor === riskFactorMode;
      btn.classList.toggle('is-active', isActive);
      btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
    });

    if (!byId('chart-risk-factors') || !window.Chart) {
      return null;
    }

    if (!analyticsData) {
      readAnalyticsData();
    }
    const riskRates = analyticsData && analyticsData.dataset && typeof analyticsData.dataset === 'object'
      ? (analyticsData.dataset.risk_rates || {})
      : {};

    if (riskFactorMode === 'Age') {
      return createAnalyticsChart('chart-risk-factors', {
        type: 'bar',
        data: {
          labels: AGE_CATEGORIES.map(function (item) {
            return item.label;
          }),
          datasets: [{
            label: 'Kasus Positif (%)',
            data: AGE_CATEGORIES.map(function (item) {
              return getRiskPct(riskRates, 'Age', item.value);
            }),
            backgroundColor: '#bf6b6e',
            borderColor: '#bf6b6e',
            borderWidth: 1,
            borderRadius: 5,
            maxBarThickness: 34
          }]
        },
        options: baseBarOptions({
          yBeginAtZero: true,
          xGrid: false,
          hideLegend: true,
          yTitle: '% Kasus Positif',
          xTitle: 'Kelompok Usia',
          yTicksPrecision: 1
        })
      });
    }

    if (riskFactorMode === 'Diabetes') {
      const diabetesColors = ['#6ba086', '#bfa06a', '#bf6b6e'];
      return createAnalyticsChart('chart-risk-factors', {
        type: 'bar',
        data: {
          labels: DIABETES_CATEGORIES.map(function (item) {
            return item.label;
          }),
          datasets: [{
            label: 'Kasus Positif (%)',
            data: DIABETES_CATEGORIES.map(function (item) {
              return getRiskPct(riskRates, 'Diabetes', item.value);
            }),
            backgroundColor: diabetesColors,
            borderColor: diabetesColors,
            borderWidth: 1,
            borderRadius: 6,
            maxBarThickness: 64
          }]
        },
        options: baseBarOptions({
          yBeginAtZero: true,
          xGrid: false,
          hideLegend: true,
          yTitle: '% Kasus Positif',
          xTitle: 'Status Diabetes',
          yTicksPrecision: 1
        })
      });
    }

    if (riskFactorMode === 'GenHlth') {
      return createAnalyticsChart('chart-risk-factors', {
        type: 'bar',
        data: {
          labels: GEN_HLTH_CATEGORIES.map(function (item) {
            return item.label;
          }),
          datasets: [{
            label: 'Kasus Positif (%)',
            data: GEN_HLTH_CATEGORIES.map(function (item) {
              return getRiskPct(riskRates, 'GenHlth', item.value);
            }),
            backgroundColor: '#bf6b6e',
            borderColor: '#bf6b6e',
            borderWidth: 1,
            borderRadius: 6,
            maxBarThickness: 54
          }]
        },
        options: baseBarOptions({
          yBeginAtZero: true,
          xGrid: false,
          hideLegend: true,
          yTitle: '% Kasus Positif',
          xTitle: 'Kesehatan Umum',
          yTicksPrecision: 1
        })
      });
    }

    return createAnalyticsChart('chart-risk-factors', {
      type: 'bar',
      data: {
        labels: BINARY_RISK_FEATURES,
        datasets: [
          {
            label: 'Tidak (0)',
            data: BINARY_RISK_FEATURES.map(function (feature) {
              return getRiskPct(riskRates, feature, 0);
            }),
            backgroundColor: '#4c5769',
            borderColor: '#4c5769',
            borderWidth: 1,
            borderRadius: 5,
            maxBarThickness: 28
          },
          {
            label: 'Ya (1)',
            data: BINARY_RISK_FEATURES.map(function (feature) {
              return getRiskPct(riskRates, feature, 1);
            }),
            backgroundColor: '#bf6b6e',
            borderColor: '#bf6b6e',
            borderWidth: 1,
            borderRadius: 5,
            maxBarThickness: 28
          }
        ]
      },
      options: baseBarOptions({
        yBeginAtZero: true,
        xGrid: false,
        yTitle: '% Kasus Positif',
        yTicksPrecision: 1
      })
    });
  }

  function renderAnalyticsCharts(metricMode) {
    const mode = normalizeMetricMode(metricMode == null ? analyticsMetricMode : metricMode);
    analyticsMetricMode = mode;

    document.querySelectorAll('[data-metric-mode]').forEach(function (btn) {
      const isActive = normalizeMetricMode(btn.dataset.metricMode) === mode;
      btn.classList.toggle('is-active', isActive);
      btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
    });

    if (!analyticsData) {
      readAnalyticsData();
    }
    const rawData = analyticsData && typeof analyticsData === 'object' ? analyticsData : {};
    const data = rawData.models
      ? rawData
      : (rawData.metrics && typeof rawData.metrics === 'object' ? rawData.metrics : rawData);
    const eda = data.eda && typeof data.eda === 'object' ? data.eda : {};
    const models = data.models && typeof data.models === 'object' ? data.models : {};

    const noteEl = byId('metric-mode-note');
    if (noteEl) {
      if (mode === 'default_05') {
        noteEl.textContent = 'Metrik ditampilkan pada threshold default 0.50 untuk semua model.';
      } else {
        const thresholdParts = MODEL_KEYS.filter(function (key) {
          const entry = models[key];
          return entry && Number.isFinite(safeNumber(entry.best_threshold, NaN));
        }).map(function (key) {
          return MODEL_LABELS[key] + ' ' + safeNumber(models[key].best_threshold, 0).toFixed(2);
        });
        noteEl.textContent = 'Metrik ditampilkan pada threshold optimal per model' +
          (thresholdParts.length ? ' (' + thresholdParts.join(', ') + ')' : '') + '.';
      }
    }

    renderXaiRankingTable();

    if (!window.Chart) {
      return;
    }

    const classCounts = getClassCounts(eda);
    if (byId('chart-eda-class')) createAnalyticsChart('chart-eda-class', {
      type: 'bar',
      data: {
        labels: ['Kelas 0 (Negatif)', 'Kelas 1 (Positif)'],
        datasets: [{
          label: 'Jumlah Sampel',
          data: classCounts,
          backgroundColor: [CHART_COLORS.negative, CHART_COLORS.positive],
          borderColor: [CHART_COLORS.negative, CHART_COLORS.positive],
          borderWidth: 1,
          borderRadius: 6,
          maxBarThickness: 64
        }]
      },
      options: baseBarOptions({
        yBeginAtZero: true,
        xGrid: false,
        hideLegend: true,
        yTicksPrecision: 0
      })
    });

    const corrEntries = getCorrelationEntries(eda);
    const corrColors = corrEntries.map(function (entry) {
      return entry.value >= 0 ? CHART_COLORS.positive : CHART_COLORS.negative;
    });
    if (byId('chart-eda-corr')) createAnalyticsChart('chart-eda-corr', {
      type: 'bar',
      data: {
        labels: corrEntries.map(function (entry) {
          return entry.label;
        }),
        datasets: [{
          label: 'Korelasi dengan target',
          data: corrEntries.map(function (entry) {
            return entry.value;
          }),
          backgroundColor: corrColors,
          borderColor: corrColors,
          borderWidth: 1,
          borderRadius: 4,
          maxBarThickness: 22
        }]
      },
      options: baseBarOptions({
        indexAxis: 'y',
        yGrid: false,
        hideLegend: true,
        xTitle: 'Korelasi Pearson'
      })
    });

    const metricDatasets = MODEL_KEYS.map(function (key) {
      const metrics = getModelMetricsForMode(models, key, mode);
      return {
        label: MODEL_LABELS[key],
        data: METRIC_KEYS.map(function (metricKey) {
          return safeNumber(metrics[metricKey], 0);
        }),
        backgroundColor: CHART_COLORS[key],
        borderColor: CHART_COLORS[key],
        borderWidth: 1,
        borderRadius: 5,
        maxBarThickness: 26
      };
    });
    if (byId('chart-model-metrics')) createAnalyticsChart('chart-model-metrics', {
      type: 'bar',
      data: {
        labels: METRIC_KEYS.map(function (metricKey) {
          return METRIC_LABELS[metricKey];
        }),
        datasets: metricDatasets
      },
      options: baseBarOptions({
        yBeginAtZero: true,
        suggestedMax: 1,
        xGrid: false,
        yTicksPrecision: 2
      })
    });

    const trainTimes = MODEL_KEYS.map(function (key) {
      const entry = models[key] && typeof models[key] === 'object' ? models[key] : {};
      return safeNumber(entry.train_seconds, 0);
    });
    const modelColors = MODEL_KEYS.map(function (key) {
      return CHART_COLORS[key];
    });
    if (byId('chart-train-time')) createAnalyticsChart('chart-train-time', {
      type: 'bar',
      data: {
        labels: MODEL_KEYS.map(function (key) {
          return MODEL_LABELS[key];
        }),
        datasets: [{
          label: 'Waktu Latih (detik)',
          data: trainTimes,
          backgroundColor: modelColors,
          borderColor: modelColors,
          borderWidth: 1,
          borderRadius: 5,
          maxBarThickness: 34
        }]
      },
      options: baseBarOptions({
        indexAxis: 'y',
        yGrid: false,
        hideLegend: true,
        xTitle: 'Detik'
      })
    });

    const shap = data.shap_global && typeof data.shap_global === 'object' ? data.shap_global : {};
    const normalizedShap = {};
    MODEL_KEYS.forEach(function (key) {
      normalizedShap[key] = normalizeShapPercentages(shap[key]);
    });
    const normalizedAttention = normalizeShapPercentages(shap.tabnet_attention);
    const topFeatures = resolveTopFeatures(data, shap, normalizedShap);

    const shapDatasets = MODEL_KEYS.map(function (key) {
      return {
        label: MODEL_LABELS[key],
        data: topFeatures.map(function (feature) {
          return safeNumber(normalizedShap[key] && normalizedShap[key][feature], 0);
        }),
        backgroundColor: CHART_COLORS[key],
        borderColor: CHART_COLORS[key],
        borderWidth: 1,
        borderRadius: 4,
        maxBarThickness: 16
      };
    });
    if (byId('chart-global-shap')) createAnalyticsChart('chart-global-shap', {
      type: 'bar',
      data: {
        labels: topFeatures,
        datasets: shapDatasets
      },
      options: baseBarOptions({
        indexAxis: 'y',
        yGrid: false,
        xTitle: 'Kontribusi SHAP (%)'
      })
    });

    if (byId('chart-tabnet-attention')) createAnalyticsChart('chart-tabnet-attention', {
      type: 'bar',
      data: {
        labels: topFeatures,
        datasets: [
          {
            label: 'TabNet Attention (%)',
            data: topFeatures.map(function (feature) {
              return safeNumber(normalizedAttention[feature], 0);
            }),
            backgroundColor: '#d8e0ee',
            borderColor: '#d8e0ee',
            borderWidth: 1,
            borderRadius: 4,
            maxBarThickness: 14
          },
          {
            label: 'TabNet SHAP (%)',
            data: topFeatures.map(function (feature) {
              return safeNumber(normalizedShap.tabnet && normalizedShap.tabnet[feature], 0);
            }),
            backgroundColor: '#8592a6',
            borderColor: '#8592a6',
            borderWidth: 1,
            borderRadius: 4,
            maxBarThickness: 14
          }
        ]
      },
      options: baseBarOptions({
        indexAxis: 'y',
        yGrid: false,
        xTitle: 'Kontribusi (%)'
      })
    });

    const datasetSummary = analyticsData && analyticsData.dataset && typeof analyticsData.dataset === 'object'
      ? analyticsData.dataset
      : (data.dataset && typeof data.dataset === 'object' ? data.dataset : {});
    const bmiDistribution = Array.isArray(datasetSummary.bmi_distribution)
      ? datasetSummary.bmi_distribution
      : [];
    if (byId('chart-bmi-dist') && bmiDistribution.length) {
      const bmiColors = ['#4c5769', '#6ba086', '#8592a6', '#bfa06a', '#bf6b6e'];
      const bmiBarColors = bmiDistribution.map(function (item, index) {
        return bmiColors[index] || '#bf6b6e';
      });
      createAnalyticsChart('chart-bmi-dist', {
        type: 'bar',
        data: {
          labels: bmiDistribution.map(function (item) {
            return item && item.label ? String(item.label) : '';
          }),
          datasets: [{
            label: 'Risiko Penyakit Jantung (%)',
            data: bmiDistribution.map(function (item) {
              return safeNumber(item && item.risk_pct, 0);
            }),
            backgroundColor: bmiBarColors,
            borderColor: bmiBarColors,
            borderWidth: 1,
            borderRadius: 6,
            maxBarThickness: 56
          }]
        },
        options: baseBarOptions({
          yBeginAtZero: true,
          xGrid: false,
          hideLegend: true,
          yTitle: '% Risiko Penyakit Jantung',
          xTitle: 'Kategori BMI (WHO)',
          yTicksPrecision: 1
        })
      });
    }

    renderRiskFactorChart(riskFactorMode);
  }

  function handleAnalyticsTabShown() {
    renderAnalyticsCharts(analyticsMetricMode);
    window.requestAnimationFrame(function () {
      Object.keys(analyticsCharts).forEach(function (key) {
        const chart = analyticsCharts[key];
        if (chart && typeof chart.resize === 'function') {
          chart.resize();
        }
      });
    });
  }

  function initAnalyticsControls() {
    document.querySelectorAll('[data-metric-mode]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        renderAnalyticsCharts(btn.dataset.metricMode);
      });
    });

    document.querySelectorAll('[data-risk-factor]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        renderRiskFactorChart(btn.dataset.riskFactor);
        const chart = analyticsCharts['chart-risk-factors'];
        if (chart && typeof chart.resize === 'function') {
          chart.resize();
        }
      });
    });
  }

  function getSampleRows() {
    if (!analyticsData) {
      readAnalyticsData();
    }
    let rows = analyticsData && analyticsData.dataset && Array.isArray(analyticsData.dataset.sample_rows)
      ? analyticsData.dataset.sample_rows
      : null;
    if (!rows || !rows.length) {
      const el = byId('analytics-data');
      if (el) {
        try {
          const parsed = JSON.parse(el.textContent || '{}');
          if (parsed && parsed.dataset && Array.isArray(parsed.dataset.sample_rows)) {
            rows = parsed.dataset.sample_rows;
          }
        } catch (err) {
          rows = null;
        }
      }
    }
    return Array.isArray(rows) ? rows : [];
  }

  function initDatasetControls() {
    const filterButtons = Array.from(document.querySelectorAll('[data-sample-filter]'));
    const sampleBody = byId('dataset-sample-body');
    const noteEl = byId('sample-filter-note');
    const sampleSearch = byId('sample-search');
    let activeSampleFilter = 'all';

    function applySampleFilter(filter) {
      const normalized = filter === '1' || filter === '0' ? filter : 'all';
      activeSampleFilter = normalized;
      filterButtons.forEach(function (btn) {
        const isActive = (btn.dataset.sampleFilter || 'all') === normalized;
        btn.classList.toggle('is-active', isActive);
        btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
      });
      if (sampleBody) {
        const query = sampleSearch ? String(sampleSearch.value || '').trim().toLowerCase() : '';
        const rows = Array.from(sampleBody.querySelectorAll('tr[data-target]'));
        let visibleCount = 0;
        rows.forEach(function (row) {
          const targetMatch = normalized === 'all' || row.dataset.target === normalized;
          const searchMatch = !query || String(row.textContent || '').toLowerCase().indexOf(query) !== -1;
          const matches = targetMatch && searchMatch;
          row.hidden = !matches;
          if (matches) {
            visibleCount += 1;
          }
        });
        if (noteEl) {
          noteEl.textContent = 'Menampilkan ' + visibleCount + ' dari ' + rows.length + ' baris sampel' +
            (query ? ' (pencarian: "' + query + '")' : '') + '.';
        }
      }
    }

    filterButtons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        applySampleFilter(btn.dataset.sampleFilter);
      });
    });
    if (sampleSearch) {
      sampleSearch.addEventListener('input', function () {
        applySampleFilter(activeSampleFilter);
      });
    }
    applySampleFilter('all');

    const featureGroupButtons = Array.from(document.querySelectorAll('[data-feature-group]'));
    const featureTableBody = document.querySelector('#dataset-stats-table tbody');
    const featureGroupNote = byId('feature-group-note');
    const groupLabels = {
      all: 'Semua grup',
      klinis: 'Klinis',
      gaya_hidup: 'Gaya Hidup',
      demografi: 'Demografi'
    };

    function applyFeatureGroupFilter(group) {
      const validGroups = ['all', 'klinis', 'gaya_hidup', 'demografi'];
      const normalized = validGroups.indexOf(group) !== -1 ? group : 'all';
      featureGroupButtons.forEach(function (btn) {
        const isActive = (btn.dataset.featureGroup || 'all') === normalized;
        btn.classList.toggle('is-active', isActive);
        btn.setAttribute('aria-pressed', isActive ? 'true' : 'false');
      });
      const rows = featureTableBody
        ? Array.from(featureTableBody.querySelectorAll('tr[data-feature]'))
        : [];
      let visibleCount = 0;
      rows.forEach(function (row) {
        const featureName = row.dataset.feature;
        const meta = schemaByName[featureName];
        const rowGroup = (meta && meta.group) || row.dataset.group || '';
        const matches = normalized === 'all' || rowGroup === normalized;
        row.hidden = !matches;
        if (matches) {
          visibleCount += 1;
        }
      });
      if (featureGroupNote) {
        featureGroupNote.textContent = 'Menampilkan ' + visibleCount + ' dari ' + rows.length +
          ' fitur (' + (groupLabels[normalized] || groupLabels.all) + ').';
      }
    }

    featureGroupButtons.forEach(function (btn) {
      btn.addEventListener('click', function () {
        applyFeatureGroupFilter(btn.dataset.featureGroup);
      });
    });
    applyFeatureGroupFilter('all');

    document.querySelectorAll('[data-load-sample]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        const index = Number(btn.dataset.loadSample);
        if (!Number.isFinite(index) || index < 0) {
          return;
        }
        const rows = getSampleRows();
        const row = rows[index];
        if (!row || typeof row !== 'object') {
          return;
        }
        Object.keys(row).forEach(function (name) {
          setFormField(name, row[name], true);
        });
        syncWhatIfValues(row, true);
        document.querySelectorAll('.btn-preset[data-preset]').forEach(function (presetBtn) {
          presetBtn.classList.remove('is-active');
        });
        activateTab('screening');
        window.requestAnimationFrame(function () {
          const target = byId('screening-form') || byId('panel-screening');
          if (target && typeof target.scrollIntoView === 'function') {
            target.scrollIntoView({ behavior: 'smooth', block: 'start' });
          }
        });
      });
    });
  }

  function initSimulator() {
    const presetNames = Object.keys(presets);
    const initialName = presets['Risiko Tinggi']
      ? 'Risiko Tinggi'
      : (presets['Risiko Menengah'] ? 'Risiko Menengah' : (presetNames[0] || ''));
    if (initialName && presets[initialName]) {
      setSimBaseline(presets[initialName], initialName, { markPreset: true, syncFields: true });
      if (window.CardioHeart3D && typeof window.CardioHeart3D.resetSimulation === 'function') {
        window.CardioHeart3D.resetSimulation(presets[initialName]);
      } else {
        window.__heart3dPending = Object.assign(window.__heart3dPending || {}, {
          simulationReset: presets[initialName]
        });
      }
    } else {
      updateSimBaselineInfo();
    }

    document.querySelectorAll('[data-sim-preset]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        const name = btn.dataset.simPreset;
        const values = presets[name];
        if (!values) {
          return;
        }
        setSimBaseline(values, name, { markPreset: true, syncFields: true, flash: true });
        if (window.CardioHeart3D && typeof window.CardioHeart3D.resetSimulation === 'function') {
          window.CardioHeart3D.resetSimulation(values);
        }
      });
    });

    document.querySelectorAll('[data-sim-scenario]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        const scenario = btn.dataset.simScenario;
        if (scenario === 'reset') {
          if (simBaseline) {
            syncWhatIfValues(simBaseline, true);
          }
          return;
        }
        let changes = null;
        if (scenario === 'quit-smoke-active') {
          changes = { Smoker: 0, PhysActivity: 1, Fruits: 1, Veggies: 1 };
        } else if (scenario === 'ideal-bmi') {
          changes = { BMI: 23.0 };
        } else if (scenario === 'control-bp-chol') {
          changes = { HighBP: 0, HighChol: 0 };
        }
        if (!changes) {
          return;
        }
        Object.keys(changes).forEach(function (name) {
          setWhatIfField(name, changes[name], true);
        });
      });
    });

    const simulatorPanel = byId('panel-simulator');
    if (simulatorPanel) {
      simulatorPanel.addEventListener('input', function (event) {
        if (event.target && event.target.classList) {
          event.target.classList.remove('invalid');
        }
      });
      simulatorPanel.addEventListener('change', function (event) {
        if (event.target && event.target.classList) {
          event.target.classList.remove('invalid');
        }
      });
    }
  }

  function initScreeningHistoryControls() {
    const clearHistoryBtn = byId('btn-clear-history');
    if (clearHistoryBtn) {
      clearHistoryBtn.addEventListener('click', function () {
        screeningHistory = [];
        renderScreeningHistory();
      });
    }
    renderScreeningHistory();
  }

  function markTabReveals(tabKey) {
    const panel = byId('panel-' + tabKey);
    if (!panel) {
      return;
    }
    panel.querySelectorAll('.reveal').forEach(function (el) {
      el.classList.add('is-visible');
      if (revealObserver && typeof revealObserver.unobserve === 'function') {
        revealObserver.unobserve(el);
      }
    });
  }

  function initScrollReveal() {
    const items = Array.from(document.querySelectorAll('.reveal'));
    if (!items.length) {
      return;
    }
    if (!('IntersectionObserver' in window)) {
      items.forEach(function (el) {
        el.classList.add('is-visible');
      });
      return;
    }
    revealObserver = new IntersectionObserver(function (entries, observer) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add('is-visible');
          observer.unobserve(entry.target);
        }
      });
    }, {
      threshold: 0.12,
      rootMargin: '0px 0px -40px 0px'
    });
    items.forEach(function (el) {
      if (el.classList.contains('is-visible')) {
        return;
      }
      revealObserver.observe(el);
    });
  }

  function initScrollUX() {
    const progress = byId('scroll-progress');
    const backTop = byId('btn-back-top');

    function updateScrollUI() {
      const scrollTop = window.scrollY || document.documentElement.scrollTop || 0;
      const maxScroll = Math.max(0, (document.documentElement.scrollHeight || 0) - window.innerHeight);
      const pct = maxScroll > 0 ? clamp((scrollTop / maxScroll) * 100, 0, 100) : 0;
      if (progress) {
        progress.style.width = pct.toFixed(1) + '%';
      }
      if (backTop) {
        backTop.hidden = scrollTop < 280;
      }
    }

    window.addEventListener('scroll', updateScrollUI, { passive: true });
    window.addEventListener('resize', updateScrollUI);
    if (backTop) {
      backTop.addEventListener('click', function () {
        window.scrollTo({ top: 0, behavior: 'smooth' });
      });
    }
    updateScrollUI();
  }

  function initPlotModal() {
    const modal = byId('plot-modal');
    if (!modal) {
      return;
    }
    const modalImg = byId('plot-modal-img');
    const modalCaption = byId('plot-modal-caption');

    function openPlotModal(src, captionText) {
      if (!src) {
        return;
      }
      if (modalImg) {
        modalImg.src = src;
        modalImg.alt = captionText || 'Plot analitik';
      }
      if (modalCaption) {
        modalCaption.textContent = captionText || '';
      }
      modal.hidden = false;
    }

    function closePlotModal() {
      modal.hidden = true;
    }

    document.querySelectorAll('[data-plot-trigger]').forEach(function (trigger) {
      const figure = trigger.closest('.plot-figure[data-plot-src]');
      if (!figure) {
        return;
      }
      trigger.addEventListener('click', function (event) {
        if (event) {
          event.preventDefault();
        }
        const figcaption = figure.querySelector('figcaption');
        const captionText = figure.dataset.plotCaption || figure.dataset.plotTitle ||
          trigger.dataset.plotCaption || (figcaption ? figcaption.textContent.trim() : '') ||
          trigger.getAttribute('aria-label') || '';
        openPlotModal(figure.dataset.plotSrc, captionText);
      });
    });

    const closeBtn = byId('plot-modal-close');
    if (closeBtn) {
      closeBtn.addEventListener('click', closePlotModal);
    }
    document.querySelectorAll('[data-plot-close]').forEach(function (el) {
      el.addEventListener('click', closePlotModal);
    });
    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && !modal.hidden) {
        closePlotModal();
      }
    });
  }

  function initForm() {
    const form = byId('screening-form');
    if (form) {
      form.addEventListener('submit', handleScreeningSubmit);
      form.addEventListener('input', function (event) {
        if (event.target && event.target.classList) {
          event.target.classList.remove('invalid');
        }
      });
      form.addEventListener('change', function (event) {
        if (event.target && event.target.classList) {
          event.target.classList.remove('invalid');
        }
      });
    }

    const whatIfSection = byId('whatif-section');
    if (whatIfSection) {
      whatIfSection.addEventListener('input', function (event) {
        if (event.target && event.target.classList) {
          event.target.classList.remove('invalid');
        }
      });
      whatIfSection.addEventListener('change', function (event) {
        if (event.target && event.target.classList) {
          event.target.classList.remove('invalid');
        }
      });
    }

    const simulateBtn = byId('btn-simulate');
    if (simulateBtn) {
      simulateBtn.addEventListener('click', handleSimulate);
    }
  }

  function initHelpPopovers() {
    function setHelpOpen(targetId, isOpen) {
      const box = byId(targetId);
      const toggleBtn = document.querySelector('[data-help-toggle="' + targetId + '"]');
      if (box) {
        box.hidden = !isOpen;
      }
      if (toggleBtn) {
        toggleBtn.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
      }
    }

    document.querySelectorAll('[data-help-toggle]').forEach(function (btn) {
      btn.addEventListener('click', function (event) {
        event.stopPropagation();
        const targetId = btn.dataset.helpToggle;
        const box = byId(targetId);
        if (!box) {
          return;
        }
        setHelpOpen(targetId, box.hidden);
      });
    });

    document.querySelectorAll('[data-help-close]').forEach(function (btn) {
      btn.addEventListener('click', function () {
        setHelpOpen(btn.dataset.helpClose, false);
      });
    });

    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape') {
        document.querySelectorAll('.heart-help-popover').forEach(function (box) {
          if (!box.hidden) {
            setHelpOpen(box.id, false);
          }
        });
      }
    });
  }

  function init() {
    if (window.lucide) {
      window.lucide.createIcons();
    }
    readDashboardData();
    readAnalyticsData();
    renderXaiRankingTable();
    initTabs();
    initPresets();
    initSimulator();
    initScreeningHistoryControls();
    initBmiCalculator();
    initForm();
    initXaiSwitches();
    initHelpPopovers();
    initScrollUX();
    initScrollReveal();
    initAnalyticsControls();
    initDatasetControls();
    initPlotModal();
    initEkg();
    renderXai(currentXaiModel);

    const activePanel = document.querySelector('.tab-panel.is-active');
    if (activePanel && (activePanel.id === 'panel-visualizations' || activePanel.id === 'panel-metrics' || activePanel.id === 'panel-xai')) {
      renderAnalyticsCharts(analyticsMetricMode);
    }

    window.addEventListener('load', function () {
      updateNavIndicator();
      const panel = document.querySelector('.tab-panel.is-active');
      if (panel && (panel.id === 'panel-visualizations' || panel.id === 'panel-metrics' || panel.id === 'panel-xai') && window.Chart) {
        handleAnalyticsTabShown();
      }
    });
  }

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', init);
  } else {
    init();
  }
})();
