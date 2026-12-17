/* CSI 跌倒检测演示系统 · 前端交互 */
(() => {
  "use strict";

  const CLASS_CN = {
    "lie down": "躺下",
    "fall": "跌倒",
    "walk": "走路",
    "pickup": "捡起",
    "run": "跑步",
    "sit down": "坐下",
    "stand up": "站起",
  };

  const state = {
    samples: [],
    model: { single: "lenet", batch: "lenet", stream: "lenet" },
    selectedSample: null,
    file: null,
    seq: [],
    batchIds: new Set(),
    lastEventId: null,
    streamEventId: null,
    batchRows: [],
    metricsLoaded: false,
  };

  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const pct = (v, d = 1) => (v === null || v === undefined ? "—" : (v * 100).toFixed(d) + "%");
  const cnOf = (name) => CLASS_CN[name] || name || "—";
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

  async function api(url, options) {
    const res = await fetch(url, options);
    let data = null;
    try {
      data = await res.json();
    } catch (e) {
      data = {};
    }
    if (!res.ok) throw new Error(data.error || `请求失败（${res.status}）`);
    return data;
  }

  function toast(msg, type = "info") {
    let box = $("#toast");
    if (!box) {
      box = document.createElement("div");
      box.id = "toast";
      document.body.appendChild(box);
    }
    box.textContent = msg;
    box.className = `toast show ${type}`;
    clearTimeout(box._t);
    box._t = setTimeout(() => (box.className = "toast"), 2600);
  }

  /* ---------------------------------------------------------- 颜色 --- */

  const RAMP = [
    [37, 99, 235],
    [14, 165, 233],
    [34, 197, 94],
    [250, 204, 21],
    [239, 68, 68],
  ];

  function rampColor(v) {
    const t = Math.min(0.9999, Math.max(0, v)) * (RAMP.length - 1);
    const i = Math.floor(t);
    const f = t - i;
    const a = RAMP[i];
    const b = RAMP[Math.min(i + 1, RAMP.length - 1)];
    return `rgb(${Math.round(a[0] + (b[0] - a[0]) * f)},${Math.round(
      a[1] + (b[1] - a[1]) * f
    )},${Math.round(a[2] + (b[2] - a[2]) * f)})`;
  }

  function prepCanvas(canvas, w, h) {
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    return { ctx, w, h };
  }

  /* ---------------------------------------------------------- 页签 --- */

  function switchTab(name) {
    $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    $$(".pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${name}`));
    if (name === "model") loadMetrics();
    if (name === "events") loadEvents();
  }

  /* ---------------------------------------------------------- 初始化 --- */

  async function init() {
    $$(".tab").forEach((t) => t.addEventListener("click", () => switchTab(t.dataset.tab)));

    bindSegmented("#model-seg-single", "single");
    bindSegmented("#model-seg-batch", "batch");

    bindSingleInput();
    bindBatch();
    bindStream();
    bindEvents();

    await loadSamples();
    await loadHealth();
    loadSelftest();
    updateEventBadge();

    $("#btn-predict").addEventListener("click", runPredict);
    $("#btn-compare").addEventListener("click", runCompare);
    $("#btn-ack").addEventListener("click", ackCurrent);
    $("#btn-ignore").addEventListener("click", () => {
      $("#alert-panel").hidden = true;
      toast("已忽略本次告警（记录仍在）");
    });
  }

  function bindSegmented(sel, scope) {
    $$(".seg", $(sel)).forEach((b) => {
      b.addEventListener("click", () => {
        $$(".seg", $(sel)).forEach((x) => x.classList.toggle("active", x === b));
        state.model[scope] = b.dataset.model;
      });
    });
  }

  async function loadHealth() {
    try {
      const h = await api("/api/health");
      const chip = $("#sys-chip");
      chip.className = "sys-chip ok";
      const dev = h.device === "cpu" ? "CPU" : h.device.toUpperCase();
      $("#sys-text").textContent = `${dev} · ${h.samples} 个样本 · 服务正常`;
      $("#foot-device").textContent = `${dev} · torch ${h.torch}`;
    } catch (e) {
      $("#sys-chip").className = "sys-chip bad";
      $("#sys-text").textContent = "后端未连接";
    }
  }

  async function loadSamples() {
    const data = await api("/api/samples");
    state.samples = data.samples || [];
    renderSampleGrid();
    renderBatchPicker();
    renderSeqPicker();
    $("#batch-count").textContent = `0 / ${state.samples.length}`;
  }

  /* ---------------------------------------------------------- 单样本 --- */

  function renderSampleGrid() {
    const grid = $("#sample-grid");
    grid.innerHTML = "";
    state.samples.forEach((s) => {
      const b = document.createElement("button");
      b.className = `sample-chip${s.class_name === "fall" ? " is-fall" : ""}`;
      b.dataset.id = s.id;
      b.innerHTML = `<span class="sc-cn">${cnOf(s.class_name)}</span><span class="sc-id">${s.id}</span>`;
      b.addEventListener("click", () => selectSample(s.id));
      grid.appendChild(b);
    });
  }

  function selectSample(id) {
    state.selectedSample = id;
    state.file = null;
    $("#file-input").value = "";
    $("#file-chosen").hidden = true;
    $$(".sample-chip").forEach((c) => c.classList.toggle("active", c.dataset.id === id));
    const s = state.samples.find((x) => x.id === id);
    $("#single-sample-name").textContent = s ? `${cnOf(s.class_name)} · ${s.id}` : "未选择";
  }

  function bindSingleInput() {
    const drop = $("#dropzone");
    const input = $("#file-input");

    input.addEventListener("change", () => {
      if (input.files && input.files[0]) setFile(input.files[0]);
    });

    ["dragenter", "dragover"].forEach((ev) =>
      drop.addEventListener(ev, (e) => {
        e.preventDefault();
        drop.classList.add("dragover");
      })
    );
    ["dragleave", "drop"].forEach((ev) =>
      drop.addEventListener(ev, (e) => {
        e.preventDefault();
        drop.classList.remove("dragover");
      })
    );
    drop.addEventListener("drop", (e) => {
      const f = e.dataTransfer?.files?.[0];
      if (f) setFile(f);
    });
  }

  function setFile(f) {
    state.file = f;
    state.selectedSample = null;
    $$(".sample-chip").forEach((c) => c.classList.remove("active"));
    $("#single-sample-name").textContent = "使用上传文件";
    const box = $("#file-chosen");
    box.hidden = false;
    box.textContent = `已选择：${f.name}（${(f.size / 1024).toFixed(1)} KB）`;
  }

  function buildForm(modelName) {
    const fd = new FormData();
    fd.append("model", modelName);
    if (state.selectedSample) fd.append("sample_id", state.selectedSample);
    if (state.file) fd.append("file", state.file);
    return fd;
  }

  async function runPredict() {
    if (!state.selectedSample && !state.file) {
      toast("请先选择一个示例样本或上传文件", "warn");
      return;
    }
    const btn = $("#btn-predict");
    btn.disabled = true;
    btn.textContent = "判定中…";
    try {
      const r = await api("/api/predict", { method: "POST", body: buildForm(state.model.single) });
      renderResult(r);
      if (r.is_fall) {
        state.lastEventId = r.event?.id || null;
        updateEventBadge();
      }
    } catch (e) {
      toast(e.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "开始判定";
    }
  }

  function renderResult(r) {
    $("#result-empty").hidden = true;
    $("#result-body").hidden = false;
    $("#compare-panel").hidden = true;

    const hero = $("#hero");
    hero.classList.toggle("fall", r.is_fall);
    $("#hero-icon").textContent = r.is_fall ? "!" : "✓";
    $("#hero-tag").textContent = r.is_fall ? "跌倒告警" : "识别完成";
    $("#hero-title").textContent = r.is_fall ? "检测到跌倒" : "正常活动";
    $("#hero-sub").textContent = `动作类型：${cnOf(r.predicted)} · 置信度 ${pct(r.confidence)}`;
    $("#hero-pill").textContent = r.is_fall ? "危险" : "正常";

    $("#kpi-class").textContent = cnOf(r.predicted);
    $("#kpi-conf").textContent = pct(r.confidence);
    $("#kpi-time").textContent = r.latency_ms ? `${r.latency_ms.toFixed(1)} ms` : "—";
    $("#kpi-true").textContent = r.true_label ? cnOf(r.true_label) : "—";
    $("#score-cap").textContent = `${r.model === "lenet" ? "LeNetCNN" : "MobileLiteCNN"} · argmax`;

    const list = $("#score-list");
    list.innerHTML = "";
    const top = r.predicted_idx;
    r.scores.forEach((s, i) => {
      const row = document.createElement("div");
      row.className = `score-row${i === top ? " top" : ""}${i === top && r.is_fall ? " is-fall" : ""}`;
      row.innerHTML = `
        <span class="score-name">${cnOf(s.class)}</span>
        <span class="score-bar"><span class="score-fill" style="width:${
          s.prob > 0.004 ? Math.max(s.prob * 100, 1.5) : 0
        }%"></span></span>
        <span class="score-val">${(s.prob * 100).toFixed(1)}%</span>`;
      list.appendChild(row);
    });

    drawHeatmap(r.heatmap);

    const ranked = [...r.scores].sort((a, b) => b.prob - a.prob);
    $("#sf-fall").textContent = r.fall_prob !== undefined ? pct(r.fall_prob) : "—";
    $("#sf-gap").textContent =
      ranked.length > 1 ? ((ranked[0].prob - ranked[1].prob) * 100).toFixed(1) + " pt" : "—";

    const panel = $("#alert-panel");
    panel.hidden = !r.is_fall;
    if (r.is_fall) {
      $("#alert-time").textContent = r.event ? r.event.time : "";
    }
  }

  function drawHeatmap(matrix) {
    const canvas = $("#heatmap");
    if (!matrix || !matrix.length) return;
    const { ctx, w, h } = prepCanvas(canvas, 880, 560);
    const pad = { l: 78, r: 24, t: 10, b: 42 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const rows = matrix.length;
    const cols = matrix[0].length;
    const cw = pw / cols;
    const chh = ph / rows;

    let min = Infinity;
    let max = -Infinity;
    matrix.forEach((row) =>
      row.forEach((v) => {
        if (v < min) min = v;
        if (v > max) max = v;
      })
    );
    const span = max - min || 1;

    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        ctx.fillStyle = rampColor((matrix[r][c] - min) / span);
        ctx.fillRect(pad.l + c * cw, pad.t + r * chh, cw + 0.8, chh + 0.8);
      }
    }

    ctx.strokeStyle = "rgba(17,24,39,.18)";
    ctx.lineWidth = 1;
    ctx.strokeRect(pad.l, pad.t, pw, ph);

    ctx.fillStyle = "#8b96a8";
    ctx.font = "18px 'Segoe UI', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    // v2 修正：矩阵本身是「行=时间帧(125)、列=子载波(90)」，横轴应标子载波、纵轴标时间
    for (let sc = 0; sc <= 90; sc += 18) {
      const x = pad.l + (sc / 90) * pw;
      ctx.fillText(String(sc), x, pad.t + ph + 8);
    }

    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let t = 0; t <= 250; t += 50) {
      const y = pad.t + (t / 250) * ph;
      ctx.fillText(String(t), pad.l - 10, y);
    }
    ctx.save();
    ctx.translate(15, pad.t + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("时间帧", 0, 0);
    ctx.restore();

    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("子载波", pad.l + pw / 2, pad.t + ph + 26);
  }

  async function ackCurrent() {
    if (!state.lastEventId) {
      $("#alert-panel").hidden = true;
      return;
    }
    try {
      await api(`/api/events/${state.lastEventId}/ack`, { method: "POST" });
      toast("已标记处置完成");
      $("#alert-panel").hidden = true;
      updateEventBadge();
    } catch (e) {
      toast(e.message, "error");
    }
  }

  async function runCompare() {
    if (!state.selectedSample && !state.file) {
      toast("请先选择一个示例样本或上传文件", "warn");
      return;
    }
    const btn = $("#btn-compare");
    btn.disabled = true;
    btn.textContent = "对比中…";
    try {
      const data = await api("/api/compare", { method: "POST", body: buildForm("lenet") });
      renderCompare(data);
    } catch (e) {
      toast(e.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "双模型对比";
    }
  }

  function renderCompare(data) {
    $("#result-empty").hidden = true;
    $("#result-body").hidden = false;
    $("#alert-panel").hidden = true;
    $("#compare-panel").hidden = false;

    const grid = $("#compare-grid");
    grid.innerHTML = "";
    ["lenet", "mobilelite"].forEach((key) => {
      const r = data.results[key];
      const cell = document.createElement("div");
      cell.className = "compare-cell";
      const hit = r.true_label ? (r.predicted === r.true_label ? "与真实标签一致" : "与真实标签不符") : "";
      cell.innerHTML = `
        <h4>${key === "lenet" ? "LeNetCNN" : "MobileLiteCNN"}</h4>
        <div class="cc-main" style="color:${r.is_fall ? "#e5484d" : "#16a34a"}">${cnOf(r.predicted)}</div>
        <div class="cc-sub">置信度 ${pct(r.confidence)} · 耗时 ${r.latency_ms ? r.latency_ms.toFixed(1) + " ms" : "—"}</div>
        <div class="cc-sub">${hit}</div>`;
      grid.appendChild(cell);
    });
    $("#hero-tag").textContent = "双模型对比";
    $("#hero-title").textContent = "对比完成";
    $("#hero-sub").textContent = `样本：${data.source}${data.true_cn ? " · 真实标签：" + data.true_cn : ""}`;
    $("#hero-pill").textContent = "对比";
    $("#hero").classList.remove("fall");
    $("#hero-icon").textContent = "⇄";
  }

  /* ---------------------------------------------------------- 批量 --- */

  function renderBatchPicker() {
    const box = $("#batch-picker");
    box.innerHTML = "";
    state.samples.forEach((s) => {
      const b = document.createElement("button");
      b.className = "pick";
      b.dataset.id = s.id;
      b.innerHTML = `${cnOf(s.class_name)}<span class="pill">${s.id}</span>`;
      b.addEventListener("click", () => {
        if (state.batchIds.has(s.id)) state.batchIds.delete(s.id);
        else state.batchIds.add(s.id);
        b.classList.toggle("active", state.batchIds.has(s.id));
        $("#batch-count").textContent = `${state.batchIds.size} / ${state.samples.length}`;
      });
      box.appendChild(b);
    });
  }

  function bindBatch() {
    $("#btn-batch-all").addEventListener("click", () => {
      const all = state.batchIds.size === state.samples.length;
      state.batchIds.clear();
      if (!all) state.samples.forEach((s) => state.batchIds.add(s.id));
      $$("#batch-picker .pick").forEach((p) =>
        p.classList.toggle("active", state.batchIds.has(p.dataset.id))
      );
      $("#batch-count").textContent = `${state.batchIds.size} / ${state.samples.length}`;
    });

    $("#btn-batch").addEventListener("click", runBatch);
    $("#btn-batch-csv").addEventListener("click", exportBatchCsv);
  }

  async function runBatch() {
    if (!state.batchIds.size) {
      toast("请至少选择一个样本", "warn");
      return;
    }
    const btn = $("#btn-batch");
    btn.disabled = true;
    btn.textContent = "检测中…";
    try {
      const fd = new FormData();
      fd.append("model", state.model.batch);
      fd.append("sample_ids", Array.from(state.batchIds).join(","));
      const data = await api("/api/predict-batch", { method: "POST", body: fd });
      renderBatch(data);
      updateEventBadge();
    } catch (e) {
      toast(e.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "开始批量检测";
    }
  }

  function renderBatch(data) {
    state.batchRows = data.rows;
    const s = data.summary;
    $("#batch-stats").hidden = false;
    $("#bs-total").textContent = s.total;
    $("#bs-correct").textContent = s.labeled ? `${s.correct} / ${s.labeled}` : "—";
    $("#bs-acc").textContent = s.accuracy === null ? "—" : pct(s.accuracy);
    $("#bs-fall").textContent = s.fall_total ? `${s.fall_hit} / ${s.fall_total}` : "无跌倒样本";
    $("#bs-time").textContent = `${s.elapsed_ms.toFixed(0)} ms`;

    const tbody = $("#batch-table tbody");
    tbody.innerHTML = "";
    data.rows.forEach((r, i) => {
      const tr = document.createElement("tr");
      let verdict = `<span class="tag muted">无标签</span>`;
      if (r.is_correct === true) verdict = `<span class="tag ok">正确</span>`;
      if (r.is_correct === false) verdict = `<span class="tag bad">误判</span>`;
      const predStyle = r.is_fall ? "color:#e5484d;font-weight:600" : "";
      tr.innerHTML = `
        <td>${i + 1}</td>
        <td>${r.source}</td>
        <td>${r.true_cn || "—"}</td>
        <td style="${predStyle}">${r.predicted_cn}</td>
        <td>${pct(r.confidence)}</td>
        <td>${verdict}</td>`;
      tbody.appendChild(tr);
    });
    $("#batch-result-card").hidden = false;
  }

  function exportBatchCsv() {
    if (!state.batchRows.length) return toast("还没有结果可导出", "warn");
    const lines = [["序号", "样本", "真实标签", "预测结果", "置信度", "是否正确"]];
    state.batchRows.forEach((r, i) => {
      lines.push([
        i + 1,
        r.source,
        r.true_cn || "",
        r.predicted_cn,
        (r.confidence * 100).toFixed(2) + "%",
        r.is_correct === null ? "" : r.is_correct ? "正确" : "误判",
      ]);
    });
    downloadCsv(lines, "batch_result.csv");
  }

  function downloadCsv(lines, filename) {
    const text = "\ufeff" + lines.map((l) => l.map(csvCell).join(",")).join("\r\n");
    const blob = new Blob([text], { type: "text/csv;charset=utf-8" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  const csvCell = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;

  /* ---------------------------------------------------------- 连续监测 --- */

  function renderSeqPicker() {
    const box = $("#seq-picker");
    box.innerHTML = "";
    state.samples.forEach((s) => {
      const b = document.createElement("button");
      b.className = "seq-item";
      b.dataset.id = s.id;
      b.innerHTML = `<span class="seq-order">+</span><span>${cnOf(s.class_name)}</span>`;
      b.addEventListener("click", () => toggleSeq(s.id));
      box.appendChild(b);
    });
  }

  function toggleSeq(id) {
    const idx = state.seq.indexOf(id);
    if (idx >= 0) state.seq.splice(idx, 1);
    else {
      if (state.seq.length >= 6) {
        toast("最多拼接 6 段信号", "warn");
        return;
      }
      state.seq.push(id);
    }
    updateSeqUI();
  }

  function updateSeqUI() {
    $$("#seq-picker .seq-item").forEach((b) => {
      const i = state.seq.indexOf(b.dataset.id);
      b.classList.toggle("active", i >= 0);
      $(".seq-order", b).textContent = i >= 0 ? String(i + 1) : "+";
    });
    $("#seq-count").textContent = state.seq.length
      ? `${state.seq.length} 段 · ${state.seq.length * 250} 帧`
      : "未选择";
  }

  function setSeqByClasses(classes) {
    const used = new Set();
    const ids = [];
    classes.forEach((c) => {
      const s = state.samples.find((x) => x.class_name === c && !used.has(x.id));
      if (s) {
        used.add(s.id);
        ids.push(s.id);
      }
    });
    state.seq = ids;
    updateSeqUI();
  }

  function bindStream() {
    $$(".preset").forEach((b) =>
      b.addEventListener("click", () => setSeqByClasses(b.dataset.preset.split(",")))
    );

    $("#k-range").addEventListener("input", (e) => {
      $("#k-val").textContent = e.target.value;
    });
    $("#th-range").addEventListener("input", (e) => {
      $("#th-val").textContent = Number(e.target.value).toFixed(2);
    });

    $("#btn-stream").addEventListener("click", runStream);
    $("#btn-stream-clear").addEventListener("click", clearStream);
    $("#btn-stream-ack").addEventListener("click", async () => {
      if (state.streamEventId) {
        try {
          await api(`/api/events/${state.streamEventId}/ack`, { method: "POST" });
          toast("已标记处置完成");
          updateEventBadge();
        } catch (e) {
          toast(e.message, "error");
        }
      }
      $("#stream-alert").hidden = true;
    });
  }

  async function runStream() {
    if (state.seq.length < 2) {
      toast("请至少选择 2 段信号拼接", "warn");
      return;
    }
    const btn = $("#btn-stream");
    btn.disabled = true;
    btn.textContent = "推理中…";
    try {
      const body = {
        sample_ids: state.seq,
        model: "lenet",
        stride: Number($("#stride-select").value),
        k: Number($("#k-range").value),
        threshold: Number($("#th-range").value),
      };
      const data = await api("/api/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      renderStream(data);
      updateEventBadge();
    } catch (e) {
      toast(e.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "开始模拟监测";
    }
  }

  function renderStream(data) {
    const banner = $("#stream-alert");
    if (data.alert) {
      state.streamEventId = data.alert.event?.id || null;
      banner.hidden = false;
      $("#stream-alert-title").textContent = `检测到${data.alert.predicted_cn}，连续 ${
        data.alert.streak
      } 个窗口命中`;
      $("#stream-alert-sub").textContent = `触发于第 ${data.alert.window_index + 1} 个窗口（信号第 ${
        data.alert.at_frame
      } 帧）· 置信度 ${pct(data.alert.confidence)}`;
    } else {
      state.streamEventId = null;
      banner.hidden = true;
    }

    $("#stream-meta").textContent = `${
      data.model === "lenet" ? "LeNetCNN" : "MobileLiteCNN"
    } · ${data.segments.length} 段 · ${data.total_frames} 帧 · ${
      data.windows.length
    } 个窗口 · 耗时 ${data.elapsed_ms.toFixed(0)} ms`;
    $("#window-meta").textContent = `K=${data.k} · 阈值 ${data.threshold.toFixed(2)}`;

    drawStreamChart(data);

    const tbody = $("#window-table tbody");
    tbody.innerHTML = "";
    data.windows.forEach((w) => {
      const tr = document.createElement("tr");
      const alertRow =
        data.alert && w.index === data.alert.window_index
          ? "background:#fdf0f0"
          : "";
      tr.style.cssText = alertRow;
      tr.innerHTML = `
        <td>${w.index + 1}</td>
        <td>${w.start}–${w.end}</td>
        <td style="${w.is_fall ? "color:#e5484d;font-weight:600" : ""}">${w.predicted_cn}</td>
        <td>${pct(w.confidence)}</td>
        <td>${(w.fall_prob * 100).toFixed(1)}%</td>
        <td>${w.streak ? `<span class="tag ${
          w.streak >= data.k ? "bad" : "warn"
        }">${w.streak}</span>` : "—"}</td>`;
      tbody.appendChild(tr);
    });
  }

  function drawStreamChart(data) {
    const canvas = $("#stream-chart");
    const { ctx, w, h } = prepCanvas(canvas, 1000, 380);
    const pad = { l: 44, r: 14, t: 14, b: 34 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const total = data.total_frames;
    const mid = (win) => (win.start + 250 / 2) / total;

    // 网格
    ctx.strokeStyle = "#eef2f9";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#9aa4b8";
    ctx.font = "11px 'Segoe UI', system-ui, sans-serif";
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    for (let i = 0; i <= 4; i++) {
      const y = pad.t + (ph * i) / 4;
      ctx.beginPath();
      ctx.moveTo(pad.l, y);
      ctx.lineTo(pad.l + pw, y);
      ctx.stroke();
      ctx.fillText(((1 - i / 4) * 100).toFixed(0) + "%", pad.l - 8, y);
    }

    // 片段边界
    ctx.strokeStyle = "#c9d4e8";
    ctx.setLineDash([3, 4]);
    for (let s = 1; s < data.segments.length; s++) {
      const x = pad.l + (s * 250) / total * pw;
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + ph);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // 阈值线
    ctx.strokeStyle = "rgba(229,72,77,.45)";
    ctx.setLineDash([6, 5]);
    const ty = pad.t + ph * (1 - data.threshold);
    ctx.beginPath();
    ctx.moveTo(pad.l, ty);
    ctx.lineTo(pad.l + pw, ty);
    ctx.stroke();
    ctx.setLineDash([]);

    // 概率曲线 + 渐变填充
    const pts = data.windows.map((win) => ({
      x: pad.l + mid(win) * pw,
      y: pad.t + ph * (1 - Math.min(1, win.fall_prob)),
      fall: win.is_fall,
    }));

    const grad = ctx.createLinearGradient(0, pad.t, 0, pad.t + ph);
    grad.addColorStop(0, "rgba(37,99,235,.22)");
    grad.addColorStop(1, "rgba(37,99,235,.02)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pad.t + ph);
    pts.forEach((p) => ctx.lineTo(p.x, p.y));
    ctx.lineTo(pts[pts.length - 1].x, pad.t + ph);
    ctx.closePath();
    ctx.fill();

    ctx.strokeStyle = "#2563eb";
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.stroke();

    // 点
    pts.forEach((p) => {
      ctx.beginPath();
      ctx.arc(p.x, p.y, p.fall ? 3.4 : 2.2, 0, Math.PI * 2);
      ctx.fillStyle = p.fall ? "#e5484d" : "#2563eb";
      ctx.fill();
    });

    // 触发点
    if (data.alert) {
      const win = data.windows[data.alert.window_index];
      const x = pad.l + mid(win) * pw;
      const y = pad.t + ph * (1 - Math.min(1, win.fall_prob));
      ctx.strokeStyle = "#e5484d";
      ctx.lineWidth = 1.4;
      ctx.setLineDash([2, 3]);
      ctx.beginPath();
      ctx.moveTo(x, pad.t);
      ctx.lineTo(x, pad.t + ph);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#e5484d";
      ctx.beginPath();
      ctx.arc(x, y, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = "#e5484d";
      ctx.font = "600 11px 'Segoe UI', system-ui, sans-serif";
      ctx.textAlign = x > w - 120 ? "right" : "left";
      ctx.textBaseline = "top";
      ctx.fillText("触发告警", x + (x > w - 120 ? -10 : 10), Math.min(y + 12, pad.t + ph - 16));
    }

    // X 轴
    ctx.fillStyle = "#9aa4b8";
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.font = "11px 'Segoe UI', system-ui, sans-serif";
    for (let i = 0; i <= 4; i++) {
      const x = pad.l + (pw * i) / 4;
      ctx.fillText(String(Math.round((total * i) / 4)), x, pad.t + ph + 8);
    }
    ctx.textAlign = "right";
    ctx.fillText("帧", pad.l + pw, pad.t + ph + 24);
  }

  function clearStream() {
    $("#stream-alert").hidden = true;
    $("#stream-meta").textContent = "尚未运行";
    $("#window-meta").textContent = "—";
    $("#window-table tbody").innerHTML =
      '<tr class="placeholder"><td colspan="6">运行后逐窗列出判定结果</td></tr>';
    const { ctx, w, h } = prepCanvas($("#stream-chart"), 1000, 380);
    ctx.fillStyle = "#c8d2e4";
    ctx.font = "13px 'Segoe UI', system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText("尚未运行连续监测", w / 2, h / 2);
  }

  /* ---------------------------------------------------------- 模型能力 --- */

  async function loadMetrics() {
    if (state.metricsLoaded) return;
    try {
      const data = await api("/api/metrics");
      state.metricsLoaded = true;
      $("#model-meta").textContent = `测试集 ${data.models.lenet?.samples || 0} 个样本 · 生成于 ${data.generated_at}`;
      renderModelCards(data);
    } catch (e) {
      $("#model-cards").innerHTML = `<div class="empty-state small"><h3>指标不可用</h3><p>${e.message}</p></div>`;
    }
  }

  function renderModelCards(data) {
    const grid = $("#model-cards");
    grid.innerHTML = "";
    ["lenet", "mobilelite"].forEach((key) => {
      const m = data.models[key];
      if (!m) return;
      const card = document.createElement("div");
      card.className = "card model-card";

      const f1Rows = m.per_class
        .map((c) => {
          const hi = c.class === "fall" ? " hi" : "";
          return `<div class="f1-row${hi}">
            <span>${c.cn}</span>
            <span class="f1-bar"><span class="f1-fill" style="width:${Math.max(c.f1 * 100, 1)}%"></span></span>
            <span class="f1-val">${(c.f1 * 100).toFixed(1)}</span>
          </div>`;
        })
        .join("");

      card.innerHTML = `
        <div class="mc-head">
          <h3>${m.name}</h3>
          <span class="mc-params">参数量 ${m.params.toLocaleString()} · 单样本 ${m.latency_ms.toFixed(1)} ms</span>
        </div>
        <div class="mc-stats">
          <div class="mc-stat hl"><span>整体准确率</span><b>${pct(m.accuracy, 2)}</b></div>
          <div class="mc-stat"><span>跌倒召回率</span><b>${pct(m.fall.fall_recall, 1)}</b></div>
          <div class="mc-stat"><span>跌倒精确率</span><b>${pct(m.fall.fall_precision, 1)}</b></div>
          <div class="mc-stat risk"><span>误报率</span><b>${pct(m.fall.false_alarm_rate, 1)}</b></div>
        </div>
        <div class="mc-section-title">各类别 F1（0–100）</div>
        <div class="f1-list">${f1Rows}</div>
        <div class="mc-section-title">混淆矩阵（行=真实，列=预测）</div>
        <div class="cm-wrap"><canvas class="cm-canvas" id="cm-${key}" width="520" height="430"></canvas></div>`;
      grid.appendChild(card);
      drawConfusion($(`#cm-${key}`), m.confusion, data.classes);
    });
  }

  function drawConfusion(canvas, matrix, classes) {
    const { ctx, w, h } = prepCanvas(canvas, 520, 448);
    const pad = { l: 78, r: 12, t: 12, b: 64 };
    const pw = w - pad.l - pad.r;
    const ph = h - pad.t - pad.b;
    const n = matrix.length;
    const cw = pw / n;
    const chh = ph / n;

    let max = 0;
    matrix.forEach((row) => row.forEach((v) => (max = Math.max(max, v))));

    for (let r = 0; r < n; r++) {
      for (let c = 0; c < n; c++) {
        const v = matrix[r][c];
        const ratio = max ? v / max : 0;
        const diag = r === c;
        let fill;
        if (v === 0) fill = "#fbfcfe";
        else if (diag) fill = `rgba(37,99,235,${0.18 + ratio * 0.72})`;
        else fill = `rgba(229,72,77,${0.14 + ratio * 0.6})`;
        ctx.fillStyle = fill;
        ctx.fillRect(pad.l + c * cw, pad.t + r * chh, cw - 1.5, chh - 1.5);
        if (v) {
          ctx.fillStyle = ratio > 0.55 ? "#fff" : "#374151";
          ctx.font = "600 11px 'Segoe UI', system-ui, sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(String(v), pad.l + c * cw + cw / 2, pad.t + r * chh + chh / 2);
        }
      }
    }

    ctx.fillStyle = "#6b7280";
    ctx.font = "11px 'Segoe UI', system-ui, sans-serif";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    classes.forEach((cls, r) => {
      ctx.fillText(cls.cn, pad.l - 8, pad.t + r * chh + chh / 2);
    });

    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    classes.forEach((cls, c) => {
      ctx.save();
      ctx.translate(pad.l + c * cw + cw / 2, pad.t + ph + 8);
      ctx.rotate(-Math.PI / 4);
      ctx.font = "11px 'Segoe UI', system-ui, sans-serif";
      ctx.fillText(cls.cn, 0, 0);
      ctx.restore();
    });
  }

  /* ---------------------------------------------------------- 告警记录 --- */

  async function updateEventBadge() {
    try {
      const data = await api("/api/events");
      const badge = $("#event-badge");
      badge.textContent = data.pending;
      badge.hidden = data.pending === 0;
      badge.style.display = data.pending ? "inline-block" : "none";
    } catch (e) {
      /* 忽略 */
    }
  }

  function bindEvents() {
    $("#btn-events-refresh").addEventListener("click", loadEvents);
    $("#btn-events-export").addEventListener("click", () => {
      window.location.href = "/api/events/export";
    });
    $("#btn-events-clear").addEventListener("click", async () => {
      if (!confirm("确定清空全部告警记录？")) return;
      try {
        await api("/api/events/clear", { method: "POST" });
        toast("已清空告警记录");
        loadEvents();
        updateEventBadge();
      } catch (e) {
        toast(e.message, "error");
      }
    });
  }

  async function loadEvents() {
    try {
      const data = await api("/api/events");
      const badge = $("#event-badge");
      badge.textContent = data.pending;
      badge.hidden = data.pending === 0;
      badge.style.display = data.pending ? "inline-block" : "none";
      $("#events-summary").innerHTML = data.total
        ? `共 <b>${data.total}</b> 条记录，其中 <b>${data.pending}</b> 条待处置。单样本判定、批量检测、连续监测产生的告警都会记录。`
        : "单样本判定、批量检测、连续监测中产生的跌倒告警都会记录在这里。";

      const tbody = $("#events-table tbody");
      if (!data.events.length) {
        tbody.innerHTML =
          '<tr class="placeholder"><td colspan="8">暂无告警记录</td></tr>';
        return;
      }
      tbody.innerHTML = "";
      data.events.forEach((e) => {
        const tr = document.createElement("tr");
        const pending = e.status === "待处置";
        tr.innerHTML = `
          <td>${e.time}</td>
          <td>${e.source}</td>
          <td>${e.model_display}</td>
          <td><span class="tag fall">${e.predicted_cn || e.predicted}</span></td>
          <td>${pct(e.confidence)}</td>
          <td>${e.detail || "—"}</td>
          <td><span class="tag ${pending ? "warn" : "ok"}">${e.status}</span></td>
          <td>${pending ? `<button class="btn link" data-ack="${e.id}">确认处置</button>` : e.acked_at || "—"}</td>`;
        tbody.appendChild(tr);
      });
      $$("[data-ack]", tbody).forEach((b) =>
        b.addEventListener("click", async () => {
          try {
            await api(`/api/events/${b.dataset.ack}/ack`, { method: "POST" });
            toast("已标记处置完成");
            loadEvents();
            updateEventBadge();
          } catch (e) {
            toast(e.message, "error");
          }
        })
      );
    } catch (e) {
      toast(e.message, "error");
    }
  }

  /* ---------------------------------------------------------- 自测条 --- */

  const SELFTEST_SCOPE = {
    global: ["首页渲染", "运行状态", "感知层状态", "恢复演示数据"],
    single: [
      "单样本判定(lenet)",
      "单样本判定(mobilelite)",
      "上传文件判定",
      "双模型对比",
      "逐样本双模型对照",
    ],
    batch: ["批量检测(14条)"],
    stream: ["连续监测(默认)", "连续监测(门控开)"],
    model: ["模型元信息", "测试集指标", "指标与权重版本一致"],
    events: [
      "告警记录列表",
      "事件处置(确认)",
      "导出 CSV",
      "清空事件库",
      "清空后复查",
    ],
  };

  const ESC_MAP = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" };
  const escHtml = (t) =>
    String(t == null ? "" : t).replace(/[&<>"]/g, (c) => ESC_MAP[c]);

  function stChip(r) {
    if (!r) return "";
    const good = !!r["通过"];
    const title = r["方法"] + " " + r["路径"] + " · " + r["耗时ms"] + "ms · " + (r["关键结果"] || "");
    const cls = good ? "st-chip" : "st-chip bad";
    const tail = good ? "" : " 失败";
    return '<span class="' + cls + '" title="' + escHtml(title) + '"><i></i>' +
      escHtml(r["功能"]) + tail + "</span>";
  }

  async function loadSelftest() {
    let data;
    try {
      data = await api("/api/selftest");
    } catch (e) {
      const bar = $("#selfbar-summary");
      if (bar) bar.textContent = "暂无自测结果：" + e.message;
      return;
    }
    const rows = data["明细"] || [];
    const byName = {};
    rows.forEach((r) => (byName[r["功能"]] = r));
    const total = data["用例总数"] || rows.length;
    const passed = data["通过"] || 0;

    const bar = $("#selfbar-summary");
    if (bar) {
      const cls = passed === total ? "ok" : "bad";
      bar.innerHTML = '<b class="' + cls + '">' + passed + "/" + total + " 通过</b>";
    }
    const chips = $("#selfbar-chips");
    if (chips) {
      chips.innerHTML =
        SELFTEST_SCOPE.global.map((n) => stChip(byName[n])).join("") +
        '<span class="selfbar-time">' + escHtml(data["时间"] || "") + "</span>";
    }

    $$(".selftest-strip").forEach((strip) => {
      const names = SELFTEST_SCOPE[strip.dataset.scope] || [];
      const items = names.map((n) => byName[n]).filter(Boolean);
      const ok = items.filter((i) => i["通过"]).length;
      strip.innerHTML =
        '<span class="st-title">本页自测 ' + ok + "/" + items.length + " 通过</span>" +
        items.map(stChip).join("") +
        '<span class="st-hint">悬停看接口、耗时与返回</span>';
    });
  }

  /* ---------------------------------------------------------- 启动 --- */

  document.addEventListener("DOMContentLoaded", init);
})();
