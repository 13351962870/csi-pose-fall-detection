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
    model: { single: "fusion", batch: "fusion", stream: "fusion" },
    selectedSample: null,
    file: null,
    seq: [],
    batchIds: new Set(),
    lastEventId: null,
    streamEventId: null,
    batchRows: [],
    metricsLoaded: false,
    drillRegistered: false,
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

  /* 把「本页自测」条收到顶部同一条带里，页面少占一行高度 */
  function dockStrip() {
    const bar = $("#selfbar");
    const active = document.querySelector(".pane.active");
    if (!bar || !active) return;
    const strip = active.querySelector(".selftest-strip");
    if (!strip) return;
    $$(".selftest-strip").forEach((s) => {
      if (s !== strip && s.parentElement === bar) s.remove();
    });
    if (strip.parentElement !== bar) {
      strip.classList.add("inline");
      bar.appendChild(strip);
    }
  }

  function switchTab(name) {
    $$(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
    $$(".pane").forEach((p) => p.classList.toggle("active", p.id === `pane-${name}`));
    if (name === "model") loadMetrics();
    if (name === "events") loadEvents();
    if (name === "room") { loadRoomLink(); loadDevices(); }
    setTimeout(dockStrip, 400);
  }

  /* ---------------------------------------------------------- 初始化 --- */

  async function init() {
    $$(".tab").forEach((t) => t.addEventListener("click", () => switchTab(t.dataset.tab)));

    bindSegmented("#model-seg-single", "single");

    bindSingleInput();
    bindBatch();
    bindStream();
    bindEvents();
    bindRoom();
    const judgeBtn = $("#btn-judge-all");
    if (judgeBtn) judgeBtn.addEventListener("click", runJudgeAll);
    $$(".rv-btn").forEach((b) =>
      b.addEventListener("click", () => switchRoomView(b.dataset.view))
    );
    $$(".jstep").forEach((b) =>
      b.addEventListener("click", () => switchStep(b.dataset.step))
    );

    await loadSamples();
    await loadHealth();
    loadSelftest();
    setTimeout(dockStrip, 900);
    updateEventBadge();

    $("#btn-predict").addEventListener("click", runPredict);
    $("#btn-compare").addEventListener("click", runCompare);
    $("#btn-ack").addEventListener("click", ackCurrent);
    $("#btn-ignore").addEventListener("click", () => {
      $("#alert-panel").hidden = true;
      toast("已忽略本次告警（记录仍在）");
    });

    // 支持 ?pane=room 直达某一页（演示/截图时免去手动点页签）
    const qs = new URLSearchParams(location.search);
    const paneParam = qs.get("pane");
    if (paneParam && $(`#pane-${paneParam}`)) switchTab(paneParam);
    // ?view=judge 直接落在判定台视图
    if (qs.get("view") === "judge") switchRoomView("judge");
    // ?auto=judge 进页面就自动跑一遍判定台三层（截图/彩排用）
    if (qs.get("auto") === "judge") setTimeout(() => runJudgeAll(), 500);
    // ?step=stg-seq 停在指定的判定层（截图/讲解定位用）
    const stepParam = qs.get("step");
    if (stepParam) {
      const wait = qs.get("auto") === "judge" ? 22000 : 300;
      setTimeout(() => switchStep(stepParam), wait);
    }
  }

  function bindSegmented(sel, scope) {
    const root = $(sel);
    if (!root) return;
    $$(".seg", root).forEach((b) => {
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
      btn.textContent = "只判这一个窗口";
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
    $("#score-cap").textContent = `${r.model === "fusion" ? "三流融合" : r.model === "lenet" ? "LeNetCNN" : "MobileLiteCNN"} · argmax`;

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
      selectAllBatch(state.batchIds.size !== state.samples.length);
    });

    $("#btn-batch").addEventListener("click", runBatch);
    $("#btn-batch-csv").addEventListener("click", exportBatchCsv);
  }

  // 整库勾选开关：判定台的「一键判定」和「全选」按钮共用
  function selectAllBatch(on) {
    state.batchIds.clear();
    if (on) state.samples.forEach((s) => state.batchIds.add(s.id));
    $$("#batch-picker .pick").forEach((p) =>
      p.classList.toggle("active", state.batchIds.has(p.dataset.id))
    );
    $("#batch-count").textContent = `${state.batchIds.size} / ${state.samples.length}`;
  }

  /* --------------------------------------------- 判定台：一次跑完三层 --- */

  function switchRoomView(name) {
    $$(".rv-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
    $$(".room-view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
  }

  function switchStep(id) {
    $$(".jstep").forEach((b) => b.classList.toggle("active", b.dataset.step === id));
    $$(".jstage").forEach((s) => s.classList.toggle("active", s.id === id));
  }

  function markStepDone(id) {
    const b = $(`.jstep[data-step="${id}"]`);
    if (b) b.classList.add("done");
  }

  async function runJudgeAll() {
    const btn = $("#btn-judge-all");
    const sum = $("#judge-summary");
    btn.disabled = true;
    btn.textContent = "全流程推理中…";
    switchRoomView("judge");
    $$(".jstep").forEach((b) => b.classList.remove("done"));
    switchStep("stg-window");
    if (sum) {
      sum.hidden = false;
      sum.innerHTML = "<span>正在跑：窗口级 → 序列级 → 整库级，三层共用当前模型…</span>";
    }
    try {
      // 01 窗口级：没选样本就取仿真此刻那一段
      if (!state.selectedSample && !state.file) {
        const seg = ROOM_SEGS[ROOM.seg] || ROOM_SEGS[0];
        selectSample(seg.sid);
      }
      await runPredict();
      markStepDone("stg-window");
      switchStep("stg-seq");

      // 02 序列级：没铺流就按仿真剧本铺
      if (state.seq.length < 2) {
        state.seq = ROOM_SEGS.map((s) => s.sid);
        updateSeqUI();
      }
      await runStream();
      markStepDone("stg-seq");
      switchStep("stg-set");

      // 03 整库级：没勾选就全选
      if (!state.batchIds.size) selectAllBatch(true);
      await runBatch();
      markStepDone("stg-set");

      renderJudgeSummary();
    } catch (e) {
      toast(e.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "一键判定（窗口 → 序列 → 整库）";
    }
  }

  function renderJudgeSummary() {
    const sum = $("#judge-summary");
    if (!sum) return;
    const cls = $("#kpi-class") ? $("#kpi-class").textContent : "—";
    const conf = $("#kpi-conf") ? $("#kpi-conf").textContent : "—";
    const meta = $("#stream-meta") ? $("#stream-meta").textContent : "—";
    const fired = !$("#stream-alert").hidden;
    const aTitle = $("#stream-alert-title") ? $("#stream-alert-title").textContent : "";
    const ok = $("#bs-correct") ? $("#bs-correct").textContent : "0";
    const acc = $("#bs-acc") ? $("#bs-acc").textContent : "—";
    sum.hidden = false;
    sum.innerHTML =
      `<span><em>01 窗口</em>判为 <b>${cls}</b> · ${conf}</span>` +
      `<span><em>02 序列</em>${meta}${fired ? ` · <b>${aTitle}</b>` : " · 未触发告警"}</span>` +
      `<span><em>03 整库</em>${ok} 正确 · <b>${acc}</b></span>`;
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
      fd.append("model", state.model.single);
      fd.append("sample_ids", Array.from(state.batchIds).join(","));
      const data = await api("/api/predict-batch", { method: "POST", body: fd });
      renderBatch(data);
      updateEventBadge();
    } catch (e) {
      toast(e.message, "error");
    } finally {
      btn.disabled = false;
      btn.textContent = "只跑选中的";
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
      const s =
        state.samples.find((x) => x.id === c) ||
        state.samples.find((x) => x.class_name === c && !used.has(x.id));
      if (s && !used.has(s.id)) {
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
    const seqBtn = $("#btn-room-seq");
    if (seqBtn) {
      seqBtn.addEventListener("click", async () => {
        state.seq = ROOM_SEGS.map((s) => s.sid);
        updateSeqUI();
        toast(`已按仿真剧本铺 ${state.seq.length} 段（约 24 s），开始滑窗判定`);
        await runStream();
      });
    }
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
        model: state.model.single,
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
      btn.textContent = "只跑这条流";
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
      data.model === "fusion" ? "三流融合" : data.model === "lenet" ? "LeNetCNN" : "MobileLiteCNN"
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
    ["fusion", "lenet", "mobilelite"].forEach((key) => {
      const m = data.models[key];
      if (!m) return;
      const card = document.createElement("div");
      card.className = "card model-card";

      const f1Rows = m.per_class
        .map((c) => {
          const hi = c.class === "fall" ? " hi" : "";
          return `<div class="f1-row${hi}">
            <span>${c.cn || cnOf(c.class)}</span>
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
      ctx.fillText(cnOf(typeof cls === "string" ? cls : cls.class), pad.l - 8, pad.t + r * chh + chh / 2);
    });

    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    classes.forEach((cls, c) => {
      ctx.save();
      ctx.translate(pad.l + c * cw + cw / 2, pad.t + ph + 8);
      ctx.rotate(-Math.PI / 4);
      ctx.font = "11px 'Segoe UI', system-ui, sans-serif";
      ctx.fillText(cnOf(typeof cls === "string" ? cls : cls.class), 0, 0);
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
    judge: [
      "单样本判定(lenet)",
      "单样本判定(mobilelite)",
      "上传文件判定",
      "双模型对比",
      "逐样本双模型对照",
      "批量检测(14条)",
      "连续监测(默认)",
      "连续监测(门控开)",
    ],
    room: ["房间场景推理", "下一步动作预测", "设备下发", "重放攻击拦截", "伪造注入拦截", "对抗扰动与防御"],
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

  /* ============================================================ 房间预警 */

  const ROOM_SEGS = [
    { act: "walk", sid: "walk_1", cn: "走路", dur: 3.6, from: [1.6, 7.0], to: [3.7, 5.5] },
    { act: "sit down", sid: "sit_down_0", cn: "坐下", dur: 3.4, from: [3.7, 5.5], to: [2.6, 3.0], sit: true },
    { act: "stand up", sid: "stand_up_1", cn: "站起", dur: 2.8, from: [2.6, 3.0], to: [2.8, 3.3] },
    { act: "walk", sid: "walk_0", cn: "走路", dur: 3.2, from: [2.8, 3.3], to: [6.0, 4.7] },
    { act: "pickup", sid: "pickup_1", cn: "捡起", dur: 2.6, from: [6.0, 4.7], to: [6.0, 4.7], crouch: true },
    { act: "walk", sid: "walk_1", cn: "走路", dur: 2.4, from: [6.0, 4.7], to: [7.7, 5.7] },
    { act: "fall", sid: "fall_1", cn: "跌倒", dur: 2.6, from: [7.7, 5.7], to: [7.75, 5.75], fall: true },
    { act: "lie down", sid: "lie_down_0", cn: "躺下", dur: 3.6, from: [7.75, 5.75], to: [7.75, 5.75], lie: true },
  ];

  const ROOM = {
    seg: 0, t0: 0, playing: false, raf: 0, lastCall: 0, riskTicks: 0,
    alerted: false, alarmFired: false, r: null, ready: false, speed: 1,
    TW: 64, TH: 32, OX: 520, OY: 176,
    lastFrame: 0, segStart: 0,
  };

  function segProgress() {
    const seg = ROOM_SEGS[ROOM.seg];
    if (!seg) return 0;
    if (!ROOM.playing) return ROOM.seg === 0 ? 0 : 1;
    return Math.min(1, (performance.now() - ROOM.segStart) / (seg.dur * 1000 / (ROOM.speed || 2)));
  }

  const roomIso = (x, y, z = 0) => ({
    x: ROOM.OX + (x - y) * ROOM.TW / 2,
    y: ROOM.OY + (x + y) * ROOM.TH / 2 - z,
  });

  function roomPoly(ctx, pts, fill, stroke) {
    ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.closePath();
    if (fill) { ctx.fillStyle = fill; ctx.fill(); }
    if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
  }

  function roomBox(ctx, x1, y1, x2, y2, h, top, left, right) {
    const a = roomIso(x1, y1), b = roomIso(x2, y1), c = roomIso(x2, y2), d = roomIso(x1, y2);
    roomPoly(ctx, [d, c, { x: c.x, y: c.y - h }, { x: d.x, y: d.y - h }], right || "#cfd8e8");
    roomPoly(ctx, [b, c, { x: c.x, y: c.y - h }, { x: b.x, y: b.y - h }], left || "#dde5f2");
    roomPoly(ctx, [
      { x: a.x, y: a.y - h }, { x: b.x, y: b.y - h },
      { x: c.x, y: c.y - h }, { x: d.x, y: d.y - h },
    ], top || "#eef3fb", "rgba(17,24,39,.08)");
  }

  function buildRoomBg() {
    const cv = document.createElement("canvas");
    cv.width = 1000; cv.height = 500;
    const ctx = cv.getContext("2d");
    const g = ctx.createLinearGradient(0, 0, 0, 500);
    g.addColorStop(0, "#f4f7fc"); g.addColorStop(1, "#e6ecf7");
    ctx.fillStyle = g; ctx.fillRect(0, 0, 1000, 500);

    // 地板（木纹格）
    for (let i = 0; i < 10; i++) {
      for (let j = 0; j < 8; j++) {
        const p1 = roomIso(i, j), p2 = roomIso(i + 1, j), p3 = roomIso(i + 1, j + 1), p4 = roomIso(i, j + 1);
        ctx.fillStyle = (i + j) % 2 ? "#f3e6d3" : "#f7ecdc";
        roomPoly(ctx, [p1, p2, p3, p4], ctx.fillStyle, "rgba(180,150,110,.14)");
      }
    }
    // 地毯
    const rug = [roomIso(2.5, 2.9), roomIso(6.6, 2.9), roomIso(6.6, 5.9), roomIso(2.5, 5.9)];
    roomPoly(ctx, rug, "#dfe8f7", "rgba(37,99,235,.16)");
    ctx.save();
    ctx.globalAlpha = 0.5; ctx.strokeStyle = "#c3d3ef"; ctx.lineWidth = 2;
    roomPoly(ctx, [roomIso(2.75, 3.15), roomIso(6.35, 3.15), roomIso(6.35, 5.65), roomIso(2.75, 5.65)], null, "#c3d3ef");
    ctx.restore();

    // 两面后墙
    const wallH = 168;
    roomPoly(ctx, [roomIso(0, 0), roomIso(10, 0), { x: roomIso(10, 0).x, y: roomIso(10, 0).y - wallH }, { x: roomIso(0, 0).x, y: roomIso(0, 0).y - wallH }], "#f6f1e8", "rgba(160,140,110,.2)");
    roomPoly(ctx, [roomIso(0, 0), roomIso(0, 8), { x: roomIso(0, 8).x, y: roomIso(0, 8).y - wallH }, { x: roomIso(0, 0).x, y: roomIso(0, 0).y - wallH }], "#efe8dc", "rgba(160,140,110,.2)");

    // 窗（后墙）
    const w1 = roomIso(6.2, 0), w2 = roomIso(8.4, 0);
    roomPoly(ctx, [{ x: w1.x, y: w1.y - 34 }, { x: w2.x, y: w2.y - 34 }, { x: w2.x, y: w2.y - 132 }, { x: w1.x, y: w1.y - 132 }], "#cfe5fb", "#b9cde4");
    ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo((w1.x + w2.x) / 2, w1.y - 34); ctx.lineTo((w1.x + w2.x) / 2, w1.y - 132); ctx.stroke();

    // 门（左墙）
    const d1 = roomIso(0, 6.1), d2 = roomIso(0, 7.5);
    roomPoly(ctx, [{ x: d1.x, y: d1.y }, { x: d2.x, y: d2.y }, { x: d2.x, y: d2.y - 128 }, { x: d1.x, y: d1.y - 128 }], "#e7dcc8", "#cbbda3");
    ctx.fillStyle = "#b9a886"; ctx.beginPath(); ctx.arc(d1.x + 6, d1.y - 62, 3, 0, 7); ctx.fill();

    // 沙发
    roomBox(ctx, 0.9, 0.9, 3.2, 2.1, 26, "#9db4dc", "#7f97c4", "#8ba4d0");
    roomBox(ctx, 0.9, 0.75, 3.2, 1.05, 56, "#a9bfe5", "#8ba2cc", "#97aed8");
    roomBox(ctx, 0.75, 0.9, 1.05, 2.1, 40, "#a9bfe5", "#8ba2cc", "#97aed8");
    roomBox(ctx, 3.05, 0.9, 3.35, 2.1, 40, "#a9bfe5", "#8ba2cc", "#97aed8");

    // 茶几
    roomBox(ctx, 3.8, 1.3, 5.2, 2.4, 22, "#e8d9c2", "#cbb79a", "#dccbb2");
    roomBox(ctx, 4.0, 1.5, 4.5, 1.9, 26, "#f3ece0", "#d9cdb9", "#e6dccb");

    // 电视柜 + 电视
    roomBox(ctx, 0.2, 3.2, 0.62, 6.2, 34, "#cfc2ad", "#b3a48c", "#c1b39b");
    const tv1 = roomIso(0.05, 3.8), tv2 = roomIso(0.05, 5.6);
    roomPoly(ctx, [{ x: tv1.x, y: tv1.y - 56 }, { x: tv2.x, y: tv2.y - 56 }, { x: tv2.x, y: tv2.y - 116 }, { x: tv1.x, y: tv1.y - 116 }], "#2b3441", "#1f2733");

    // 床
    roomBox(ctx, 6.9, 0.4, 9.7, 2.3, 30, "#cdd9ef", "#aebcd8", "#bccbe4");
    roomBox(ctx, 7.0, 0.5, 9.6, 1.1, 40, "#ffffff", "#e7ecf5", "#f1f4fa");
    roomBox(ctx, 6.6, 0.35, 6.95, 2.35, 62, "#b7a68f", "#9d8c76", "#a99980");

    // 绿植
    const pl = roomIso(9.2, 4.3);
    ctx.fillStyle = "#c7b39a"; ctx.fillRect(pl.x - 11, pl.y - 26, 22, 26);
    ctx.fillStyle = "#5f9e6a";
    [[-12, -46, 13], [10, -52, 15], [0, -66, 16]].forEach(([dx, dy, r]) => {
      ctx.beginPath(); ctx.arc(pl.x + dx, pl.y + dy, r, 0, 7); ctx.fill();
    });

    // 路由器小桌
    roomBox(ctx, 8.8, 6.2, 9.6, 7.0, 30, "#e4d6bf", "#c6b69c", "#d6c7ae");
    return cv;
  }

  function drawPerson(ctx, gx, gy, pose) {
    const p = roomIso(gx, gy);
    const scale = 0.86 + (gy / 8) * 0.16;
    ctx.save();
    ctx.translate(p.x, p.y);
    ctx.scale(scale, scale);

    // 落地阴影
    ctx.fillStyle = "rgba(17,24,39,.16)";
    ctx.beginPath(); ctx.ellipse(0, 0, 20, 8, 0, 0, 7); ctx.fill();

    const SKIN = "#f2c9a4", SHIRT = "#4f7cf7", PANTS = "#39445c", HAIR = "#2f2a28";
    const lw = 7;
    ctx.lineCap = "round"; ctx.lineJoin = "round";

    const lie = pose.lie || 0;        // 0 站立 … 1 完全躺平
    const crouch = pose.crouch || 0;  // 0 … 1 下蹲
    const swing = pose.swing || 0;    // 走路腿摆
    const hipDrop = 22 * crouch + 24 * (pose.sit ? 1 : 0) + lie * 14;
    const hipY = -54 + hipDrop;
    const torsoLen = 40;
    const lean = (pose.sit ? 6 : 0) + crouch * 38 + lie * 6;

    ctx.save();
    // 整体绕脚点旋转（跌倒/躺下）
    ctx.rotate(lie * 1.42);

    const hip = { x: 0, y: hipY };
    const neck = { x: hip.x + Math.sin(lean * Math.PI / 180) * torsoLen, y: hip.y - Math.cos(lean * Math.PI / 180) * torsoLen };

    // 腿
    const legs = pose.sit
      ? [[{ x: 6, y: hip.y }, { x: 20, y: hip.y + 6 }, { x: 22, y: 0 }], [{ x: -2, y: hip.y }, { x: 14, y: hip.y + 8 }, { x: 16, y: 0 }]]
      : crouch > 0.3
        ? [[{ x: 4, y: hip.y }, { x: 16, y: hip.y + 14 }, { x: 12, y: 0 }], [{ x: -4, y: hip.y }, { x: 8, y: hip.y + 16 }, { x: 4, y: 0 }]]
        : [[{ x: 3, y: hip.y }, { x: 3 + swing * 12, y: (hip.y) / 2 }, { x: swing * 16, y: 0 }],
           [{ x: -3, y: hip.y }, { x: -3 - swing * 12, y: (hip.y) / 2 }, { x: -swing * 16, y: 0 }]];
    legs.forEach((pts) => {
      ctx.beginPath();
      pts.forEach((q, i) => (i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y)));
      ctx.strokeStyle = PANTS; ctx.lineWidth = lw + 2; ctx.stroke();
    });

    // 躯干
    ctx.beginPath(); ctx.moveTo(hip.x, hip.y); ctx.lineTo(neck.x, neck.y);
    ctx.strokeStyle = SHIRT; ctx.lineWidth = 17; ctx.stroke();

    // 手臂
    const arms = pose.fall
      ? [[{ x: neck.x + 6, y: neck.y + 6 }, { x: neck.x + 26, y: neck.y - 8 }, { x: neck.x + 40, y: neck.y + 6 }],
         [{ x: neck.x - 6, y: neck.y + 6 }, { x: neck.x - 24, y: neck.y - 12 }, { x: neck.x - 38, y: neck.y + 2 }]]
      : [[{ x: neck.x + 5, y: neck.y + 4 }, { x: neck.x + 12 - swing * 10, y: neck.y + 24 }, { x: neck.x + 10 - swing * 18, y: neck.y + 42 }],
         [{ x: neck.x - 5, y: neck.y + 4 }, { x: neck.x - 12 + swing * 10, y: neck.y + 24 }, { x: neck.x - 10 + swing * 18, y: neck.y + 42 }]];
    arms.forEach((pts) => {
      ctx.beginPath();
      pts.forEach((q, i) => (i ? ctx.lineTo(q.x, q.y) : ctx.moveTo(q.x, q.y)));
      ctx.strokeStyle = SHIRT; ctx.lineWidth = 6; ctx.stroke();
    });

    // 头
    const head = { x: neck.x + 2, y: neck.y - 12 };
    ctx.beginPath(); ctx.arc(head.x, head.y, 11, 0, 7); ctx.fillStyle = SKIN; ctx.fill();
    ctx.beginPath(); ctx.arc(head.x - 1, head.y - 4, 11, Math.PI * 1.05, Math.PI * 1.95); ctx.fillStyle = HAIR; ctx.fill();

    ctx.restore();
    ctx.restore();
  }

  function drawRoomScene(bg, t) {
    const cv = $("#room-canvas");
    if (!cv) return;
    const ctx = cv.getContext("2d");
    if (!ROOM.ready) { ROOM.bg = buildRoomBg(); ROOM.ready = true; }
    ctx.clearRect(0, 0, cv.width, cv.height);
    ctx.drawImage(ROOM.bg, 0, 0);

    // 路由器的电磁波与链路
    const rt = roomIso(9.2, 6.6, 30);
    const recv = roomIso(0.45, 5.0, 40);
    ctx.save();
    ctx.setLineDash([5, 6]);
    ctx.strokeStyle = "rgba(37,99,235,.45)"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(rt.x, rt.y - 10); ctx.lineTo(recv.x, recv.y - 26); ctx.stroke();
    ctx.restore();

    const moving = ROOM.playing ? 1 : 0.35;
    for (let k = 0; k < 3; k++) {
      const ph = ((t / 1400) + k / 3) % 1;
      ctx.beginPath();
      ctx.ellipse(rt.x, rt.y - 6, 18 + ph * 58, 7 + ph * 22, 0, 0, 7);
      ctx.strokeStyle = `rgba(37,99,235,${(1 - ph) * 0.5 * moving})`;
      ctx.lineWidth = 2; ctx.stroke();
    }
    ctx.fillStyle = "#2563eb"; ctx.fillRect(rt.x - 9, rt.y - 22, 18, 12);

    // 人的位置与动作
    const seg = ROOM_SEGS[ROOM.seg] || ROOM_SEGS[0];
    const prog = segProgress();
    const gx = seg.from[0] + (seg.to[0] - seg.from[0]) * prog;
    const gy = seg.from[1] + (seg.to[1] - seg.from[1]) * prog;
    const tsec = t / 1000;
    const pose = {
      swing: seg.act === "walk" ? Math.sin(tsec * 6) : 0,
      sit: !!seg.sit && (prog > 0.45 || !ROOM.playing),
      crouch: seg.crouch ? Math.min(1, prog * 1.4) : 0,
      fall: !!seg.fall,
      lie: seg.lie ? 0.94 : (seg.fall ? Math.min(1, prog * 1.25) * 0.94 : 0),
    };
    if (seg.act === "fall") pose.swing = 0;

    // CSI 敏感区光晕
    const pp = roomIso(gx, gy);
    const halo = ctx.createRadialGradient(pp.x, pp.y - 40, 6, pp.x, pp.y - 40, 96);
    halo.addColorStop(0, "rgba(37,99,235,.18)");
    halo.addColorStop(1, "rgba(37,99,235,0)");
    ctx.fillStyle = halo;
    ctx.beginPath(); ctx.arc(pp.x, pp.y - 40, 96, 0, 7); ctx.fill();

    drawPerson(ctx, gx, gy, pose);

    // 左下角：链路标注
    ctx.fillStyle = "rgba(17,24,39,.55)";
    ctx.font = "12px -apple-system, 'Segoe UI', sans-serif";
    ctx.fillText("AP（发射）", rt.x - 26, rt.y + 24);
    ctx.fillText("接收端 · 3 天线", recv.x - 40, recv.y - 34);
  }

  function roomLoop(t) {
    drawRoomScene(null, t);
    if (ROOM.playing) {
      const seg = ROOM_SEGS[ROOM.seg];
      const prog = segProgress();

      if (t - ROOM.lastCall > 420) {
        ROOM.lastCall = t;
        roomStep(seg, prog);
      }
      if (prog >= 1) {
        ROOM.seg += 1;
        if (ROOM.seg >= ROOM_SEGS.length) {
          ROOM.seg = ROOM_SEGS.length - 1;
          ROOM.playing = false;
          $("#room-status").textContent = "剧本跑完：已完整走一遍「走路 → 坐下 → 站起 → 捡起 → 跌倒 → 躺下」";
          $("#room-play").textContent = "重新开始";
        } else {
          ROOM.segStart = performance.now();
        }
        renderRoomTrack();
      }
    }
    ROOM.raf = requestAnimationFrame(roomLoop);
  }

  async function roomStep(seg, prog) {
    try {
      const r = await api("/api/room/step", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_id: seg.sid, progress: Math.max(0.55, prog), model: "fusion" }),
      });
      renderRoomPanel(r, seg);
    } catch (e) { /* 单次失败不打断动画 */ }
  }

  function renderRoomPanel(r, seg) {
    ROOM.r = r;
    $("#room-chip-action").textContent = `当前动作：${seg.cn}（模型判 ${r.current.cn} ${(r.current.confidence * 100).toFixed(0)}%）`;
    $("#room-chip-obs").textContent = `观测：${(r.obs_seconds * 1000).toFixed(0)} ms · ${(r.progress * 100).toFixed(0)}%`;
    $("#room-meta").textContent = `${r.model} · 单次 ${r.latency_ms} ms`;

    $("#room-next-class").textContent = r.next.cn || "—";
    $("#room-next-prob").textContent = (r.next.prob * 100).toFixed(1) + "%";
    $("#room-next-cap").textContent = `模型后验 × 场景先验 · 窗口 ${r.obs_seconds}s`;
    $("#room-cur").textContent = `${r.current.cn} ${(r.current.confidence * 100).toFixed(1)}%`;

    const bars = $("#room-next-bars");
    bars.innerHTML = r.next.top3
      .map((x) => `<div class="nb-row ${x.class === "fall" ? "fall" : ""}">
        <span>${x.cn}</span>
        <div class="nb-track"><div class="nb-fill" style="width:${Math.max(2, x.prob * 100)}%"></div></div>
        <span class="nb-val">${(x.prob * 100).toFixed(1)}%</span>
      </div>`)
      .join("");

    // 告警一旦拉响就把风险卡锁在告警时的数值，不然老人躺下后风险回落到 3%，跟红色告警条打架
    const shownRisk = ROOM.alarmFired && typeof ROOM.alarmRisk === "number" ? ROOM.alarmRisk : r.risk;
    const shownLevel = ROOM.alarmFired ? "high" : r.level;
    const pctv = Math.round(shownRisk * 100);
    $("#room-risk-fill").style.width = pctv + "%";
    $("#room-risk-num").textContent = pctv + "%";
    const lv = $("#room-level");
    lv.className = "level-pill " + (shownLevel === "high" ? "high" : shownLevel === "watch" ? "watch" : "calm");
    lv.textContent = shownLevel === "high" ? "高危" : shownLevel === "watch" ? "关注" : "平稳";

    if (r.suggest_alert) ROOM.riskTicks += 1; else ROOM.riskTicks = 0;
    if (ROOM.riskTicks >= 2 && !ROOM.alarmFired) fireRoomAlarm(r, seg);
  }

  async function fireRoomAlarm(r, seg) {
    ROOM.alarmFired = true;
    ROOM.alarmRisk = r.risk;
    const box = $("#room-alarm");
    box.hidden = false;
    $("#room-alarm-sub").textContent = `风险 ${(r.risk * 100).toFixed(0)}%，当前判为「${r.current.cn}」，已按预案通知护士站、家属与走廊灯控`;
    try {
      const out = await api("/api/room/alert", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ sample_id: seg.sid, risk: r.risk, confidence: r.current.confidence }),
      });
      const d = out.deliveries || [];
      const ok = d.filter((x) => x.ok).length;
      $("#room-alarm-sub").textContent = `风险 ${(r.risk * 100).toFixed(0)}% · 已下发 ${ok}/${d.length} 台设备：${d.map((x) => `${x.device}${x.ok ? "✓" : "✗"}`).join("  ")}`;
      renderDevices(d);
      updateEventBadge();
    } catch (e) {
      $("#room-alarm-sub").textContent = "告警已记录，但设备下发失败：" + e.message;
    }
  }

  function renderRoomTrack() {
    const track = $("#room-track");
    if (!track) return;
    track.innerHTML = ROOM_SEGS.map((s, i) => {
      const cls = i === ROOM.seg && ROOM.playing ? "active" : i < ROOM.seg ? "done" : "";
      return `<span class="track-seg ${cls}"><i></i>${s.cn}</span>`;
    }).join("");
  }

  function bindRoom() {
    const play = $("#room-play");
    if (!play) return;
    renderRoomTrack();
    ROOM.raf = requestAnimationFrame(roomLoop);

    play.addEventListener("click", () => {
      if (ROOM.playing) return;
      ROOM.playing = true;
      ROOM.t0 = performance.now();
      ROOM.segStart = performance.now();
      ROOM.riskTicks = 0;
      ROOM.alarmFired = false;
      ROOM.alarmRisk = null;
      $("#room-alarm").hidden = true;
      $("#room-play").textContent = "运行中…";
      $("#room-status").textContent = "动画约放慢 14 倍，模型每个窗口仍是 250 帧 / 0.25 s";
      if (ROOM.seg >= ROOM_SEGS.length - 1) ROOM.seg = 0;
      renderRoomTrack();
    });

    $("#room-reset").addEventListener("click", () => {
      ROOM.playing = false; ROOM.seg = 0; ROOM.riskTicks = 0; ROOM.alarmFired = false; ROOM.alarmRisk = null;
      $("#room-alarm").hidden = true;
      $("#room-play").textContent = "开始仿真";
      $("#room-status").textContent = "已重置，点「开始仿真」重新走剧本";
      $("#room-next-class").textContent = "—"; $("#room-next-prob").textContent = "—";
      $("#room-risk-fill").style.width = "0%"; $("#room-risk-num").textContent = "0%";
      renderRoomTrack();
    });

    $("#room-speed").addEventListener("change", (e) => {
      const ratio = Number(e.target.value) / (ROOM.speed || 2);
      ROOM.speed = Number(e.target.value);
      const elapsed = performance.now() - ROOM.segStart;
      ROOM.segStart = performance.now() - elapsed * ratio;
    });

    $("#room-alarm-close").addEventListener("click", () => { $("#room-alarm").hidden = true; });
    $("#room-alarm-ack").addEventListener("click", async () => {
      $("#room-alarm").hidden = true;
      toast("已确认收到，本次处置进入告警记录");
      updateEventBadge();
    });
    $("#room-dev-test").addEventListener("click", async () => {
      try {
        const out = await api("/api/devices/test", { method: "POST" });
        renderDevices(out.deliveries);
        toast("测试告警已发出，看每台设备的状态");
      } catch (e) { toast(e.message, "error"); }
    });

    const caseBtn = $("#btn-room-case");
    if (caseBtn) {
      caseBtn.addEventListener("click", async () => {
        const seg = ROOM_SEGS[ROOM.seg] || ROOM_SEGS[0];
        selectSample(seg.sid);
        const blk = $("#stg-window");
        if (blk) blk.scrollIntoView({ behavior: "smooth", block: "start" });
        toast(`已锁定仿真当前窗口「${seg.cn} · ${seg.sid}」，按当前模型判定`);
        await runPredict();
      });
    }

    $$("[data-drill]").forEach((b) =>
      b.addEventListener("click", () => runDrill(b.dataset.drill, b))
    );

    loadRoomLink();
    loadDevices();
    $("#room-chip-src").textContent = "数据源：示例样本（可切实时接入）";
    // 每 2.5 秒问一次后端"有没有真实设备在推数"，页面上的数据源与 HUD 会自己变
    setInterval(() => {
      if (document.visibilityState === "visible") loadRoomLink();
    }, 2500);
  }

  function setHud(key, text, tone) {
    const el = $(`#hud-${key}`);
    if (!el) return;
    el.textContent = text;
    el.className = "hud-val" + (tone ? " " + tone : "");
  }

  async function loadRoomLink() {
    try {
      const w = await api("/api/wireless");
      const g = w.wireless;
      const rows = [
        ["频段 / 标准", `${g.band} · ${g.standard}`],
        ["带宽", `${g.bandwidth_mhz} MHz`],
        ["子载波 × 天线对", `${g.subcarriers} 组 × 3 = ${g.subcarrier_groups} 路`],
        ["每窗口帧数", `${g.packets_per_window} 帧 ≈ ${(g.window_seconds * 1000).toFixed(0)} ms`],
        ["网卡 / 场景", `${g.nic}`],
        ["推理输入", `${w.channels.length} 通道：${w.channels.join(" + ")}`],
        ["实时接入", w.live.mode === "live" ? `在线（${w.live.source || "udp"}，${w.live.frames} 帧）` : "离线（用示例样本）"],
        ["接入入口", `POST /api/ingest · X-API-Key`],
      ];
      $("#room-link-rows").innerHTML = rows
        .map(([k, v]) => `<div class="link-row"><span>${k}</span><b>${escHtml(String(v))}</b></div>`)
        .join("");
      $("#room-link-cap").textContent = g.band;
      setHud("link", `${g.band} · ${g.subcarriers} 组 × 3`, "ok");
      const chip = $("#room-chip-src");
      chip.textContent = w.live.mode === "live" ? `数据源：实时接入（${w.live.source || "udp"}）` : "数据源：示例样本（可切实时接入）";
      chip.classList.toggle("off", w.live.mode !== "live");
    } catch (e) { /* 忽略 */ }
  }

  async function loadDevices() {
    try {
      const d = await api("/api/devices");
      renderDevices(d.log && d.log.length ? d.log.slice(0, 4).map((x) => ({ ...x, _hist: true })) : [], d.devices);
    } catch (e) { /* 忽略 */ }
  }

  function renderDevices(deliveries, devices) {
    const ul = $("#room-dev-list");
    if (!ul) return;
    if (devices) {
      ul.innerHTML = devices
        .map((d) => `<li class="dev-item ${d.enabled ? "" : "bad"}" data-id="${d.id}">
          <span class="dot"></span><span class="dev-name">${escHtml(d.name)}</span>
          <span class="dev-meta">${d.enabled ? (d.kind === "http" ? "HTTP" : "MQTT") : "未启用"}</span>
        </li>`)
        .join("");
      return;
    }
    const items = $$("#room-dev-list .dev-item");
    deliveries.forEach((x) => {
      const li = items.find((el) => el.dataset.id === x.id);
      if (!li) return;
      li.classList.remove("ok", "bad", "wait");
      li.classList.add(x.ok ? "ok" : "bad");      li.querySelector(".dev-meta").textContent = x.ok ? `已送达 ${x.ms ?? 0} ms` : (x.status === "disabled" ? "未启用" : "失败");
    });
    const okN = deliveries.filter((x) => x.ok).length;
    setHud("dev", `${okN}/${deliveries.length} 台${okN === deliveries.length ? "全部送达" : "送达"}`,
      okN === deliveries.length ? "ok" : okN > 0 ? "warn" : "bad");
  }

  async function runDrill(kind, btn) {
    const out = $("#room-drill");
    out.innerHTML = "请求中…";
    btn.disabled = true;
    try {
      if (kind === "fgsm") {
        const r = await api("/api/security/attack", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sample_id: "fall_1", model: "fusion", eps: 0.2, steps: 10 }),
        });
        const a = r.attack;
        out.innerHTML = `对抗扰动（ε=${r.eps}, L∞=${r.linf}）：原判 <b>${cnOf(a.clean_pred)} ${(a.clean_conf * 100).toFixed(1)}%</b>
          → 扰动后 <b class="bad">${cnOf(a.adv_pred)} ${(a.adv_conf * 100).toFixed(1)}%</b>，${a.success ? "<b class='bad'>攻击成功</b>（跌倒被藏起来）" : "<b class='ok'>攻击未成功</b>"}。
          防御：3 帧平滑后判 <b>${cnOf(r.defense.smooth_pred)}</b>（${r.defense.smooth_recovered ? "<b class='ok'>已恢复</b>" : "未恢复"}），
          时间维粗糙度 ${r.defense.tamper.roughness}（参考 ${r.defense.tamper.reference}，${r.defense.tamper.ratio}×）→ ${r.defense.tamper.suspicious ? "<b class='ok'>识别到数据被改动</b>" : "未识别"}。`;
        setHud("sec", a.success ? "对抗扰动 · 已恢复" : "对抗扰动 · 已拦截", a.success ? "warn" : "ok");
        return;
      }
      // 服务刚启动时登记库是空的，先自动注册一批"本人窗口"，否则演练只会返回 unregistered
      if (!state.drillRegistered) {
        try {
          await api("/api/security/register", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
          state.drillRegistered = true;
        } catch (e) { /* 注册失败就让下面的 check 自己报 */ }
      }
      const r = await api("/api/security/check", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mode: kind, sample_id: kind === "replay" ? "walk_0" : "walk_1" }),
      });
      const map = { genuine: "通过（同一条链路）", replay: "重放", forged: "伪造" };
      setHud("sec", `${kind === "replay" ? "重放" : "伪造"}演练 · ${r.verdict === "genuine" ? "放行" : "已拒绝"}`,
        r.verdict === "genuine" ? "warn" : "ok");
      out.innerHTML = kind === "replay"
        ? `重放攻击：与注册窗口平均差 ${r.replay_diff ?? "—"}，指纹距离 ${r.distance ?? "—"} → 判定 <b class="bad">${map[r.verdict] || r.verdict}</b>。
           系统直接拒绝该窗口，不进入推理，也不会触发误报。`
        : `伪造注入：指纹距离 <b>${r.distance}</b>（阈值 ${r.threshold}）→ 判定 <b class="bad">${map[r.verdict] || r.verdict}</b>。
           原因：${escHtml(r.reason)}`;
    } catch (e) {
      out.textContent = "演练失败：" + e.message;
    } finally {
      btn.disabled = false;
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
