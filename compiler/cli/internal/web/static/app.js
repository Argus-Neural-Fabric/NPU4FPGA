(() => {
  const state = {
    lang: "zh-CN",
    catalogs: {},
    schema: null,
    target: null,
    params: {},
    showAdvanced: false,
    uploadMode: false,
    lastInspect: null,
    lastAnalysis: null,
    lastBundleDir: "",
  };

  const t = (key, fallback = key, vars = null) => {
    const cat = state.catalogs[state.lang] || {};
    const en = state.catalogs["en-US"] || {};
    let s = cat[key] || en[key] || fallback;
    if (vars) {
      for (const [k, v] of Object.entries(vars)) {
        s = s.replaceAll(`{${k}}`, String(v));
      }
    }
    return s;
  };

  const $ = (id) => document.getElementById(id);

  const escHtml = (s) => String(s ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");

  function applyI18n() {
    document.documentElement.lang = state.lang;
    document.querySelectorAll("[data-i18n]").forEach((el) => {
      el.textContent = t(el.dataset.i18n, el.textContent);
    });
    renderParams();
    if (state.lastInspect) renderInspectSummary(state.lastInspect);
    if (state.lastAnalysis) renderAnalysis(state.lastAnalysis);
    if (state.schema) {
      $("meta-badge").textContent = `${t("app.core_version")}: v${state.schema.core_version} · ${t("app.schema_version")}: ${state.schema.schema_version}`;
    }
    $("btn-toggle-adv").textContent = t(state.showAdvanced ? "btn.hide_advanced" : "btn.show_advanced");
  }

  function setStatus(key, cls = "status-ready", customText = null) {
    const pill = $("status-pill");
    pill.className = `status-pill ${cls}`;
    pill.textContent = customText || t(key);
  }

  function logLine(msg) {
    const box = $("log-output");
    const ts = new Date().toLocaleTimeString();
    box.textContent += `[${ts}] ${msg}\n`;
    box.scrollTop = box.scrollHeight;
  }

  function switchTab(tabId) {
    document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
    document.querySelectorAll(".panel").forEach((p) => p.classList.toggle("active", p.id === `panel-${tabId}`));
  }

  function selectTarget(id) {
    state.target = state.schema.targets.find((x) => x.id === id) || state.schema.targets[0];
    state.params = {};
    for (const p of state.target.params) state.params[p.id] = p.default;
    const chips = $("ops-chips");
    chips.innerHTML = "";
    for (const op of state.target.supported_ops) {
      const span = document.createElement("span");
      span.className = "chip";
      span.textContent = op;
      chips.appendChild(span);
    }
    renderParams();
  }

  function renderParams() {
    const box = $("params-container");
    if (!state.target) return;
    box.innerHTML = "";
    for (const p of state.target.params) {
      if (p.advanced && !state.showAdvanced) continue;
      const item = document.createElement("div");
      item.className = "param-item";

      const row = document.createElement("div");
      row.className = "param-row";
      const title = document.createElement("span");
      title.className = "param-title";
      title.textContent = t(p.label_key, p.default_label);
      row.appendChild(title);

      if (p.type === "bool") {
        const chk = document.createElement("input");
        chk.type = "checkbox";
        chk.checked = !!state.params[p.id];
        chk.onchange = () => { state.params[p.id] = chk.checked; };
        row.appendChild(chk);
      } else if (p.type === "enum") {
        const sel = document.createElement("select");
        sel.className = "select-compact";
        for (const ch of p.choices || []) {
          const opt = document.createElement("option");
          opt.value = ch.value;
          opt.textContent = t(ch.label_key, ch.value);
          if (state.params[p.id] === ch.value) opt.selected = true;
          sel.appendChild(opt);
        }
        sel.onchange = () => { state.params[p.id] = sel.value; };
        row.appendChild(sel);
      } else if (p.type === "number") {
        const inp = document.createElement("input");
        inp.type = "number";
        inp.className = "select-compact";
        inp.style.width = "100px";
        if (p.min !== undefined) inp.min = p.min;
        if (p.max !== undefined) inp.max = p.max;
        if (p.step !== undefined) inp.step = p.step;
        inp.value = state.params[p.id];
        inp.onchange = () => { state.params[p.id] = parseFloat(inp.value); };
        row.appendChild(inp);
      } else {
        const inp = document.createElement("input");
        inp.type = "text";
        inp.className = "input-full";
        inp.style.marginTop = "6px";
        inp.value = state.params[p.id] || "";
        inp.oninput = () => { state.params[p.id] = inp.value; };
        item.appendChild(row);
        item.appendChild(inp);
        const desc = document.createElement("div");
        desc.className = "param-desc";
        desc.textContent = t(p.desc_key, p.default_desc);
        item.appendChild(desc);
        box.appendChild(item);
        continue;
      }

      item.appendChild(row);
      const desc = document.createElement("div");
      desc.className = "param-desc";
      desc.textContent = t(p.desc_key, p.default_desc);
      item.appendChild(desc);
      box.appendChild(item);
    }
  }

  function fmtBytes(b) {
    if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(2)} MiB`;
    if (b >= 1024) return `${(b / 1024).toFixed(1)} KiB`;
    return `${b} B`;
  }

  function barRow(label, used, cap, color, textOverride = null) {
    const pct = cap > 0 ? Math.min(100, (used / cap) * 100) : 0;
    const text = textOverride || `${pct.toFixed(1)}% (${fmtBytes(used)} / ${fmtBytes(cap)})`;
    return `<div class="bar-row">
      <div class="bar-meta"><span>${label}</span><span>${text}</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:${color}"></div></div>
    </div>`;
  }

  function renderAnalysis(a) {
    state.lastAnalysis = a;
    $("analysis-empty").classList.add("hidden");
    $("analysis-content").classList.remove("hidden");

    const comp = a.compute || {};
    const mem = a.memory || {};
    const ddr = a.ddr || {};
    const lat = a.latency || {};

    const lutSuffix = (mem.lut_loads || 0) > 0 ? ` (${mem.lut_loads} loads / ${mem.lut_unique || 0} unique)` : "";
    $("kpi-grid").innerHTML = `
      <div class="kpi"><div class="label">${t("metric.overlap_latency")}</div><div class="val">${(lat.overlap_ms || 0).toFixed(3)} ms</div><div class="sub">${(lat.overlap_fps || 0).toFixed(1)} FPS · ${(lat.speedup_vs_serial || 1).toFixed(2)}x</div></div>
      <div class="kpi"><div class="label">${t("metric.logical_macs")}</div><div class="val">${((comp.logical_macs || 0) / 1e6).toFixed(2)} M</div><div class="sub">${t("metric.halo_overhead")}: ${(comp.halo_overhead_pct || 0).toFixed(2)}%</div></div>
      <div class="kpi"><div class="label">${t("metric.total_traffic")}</div><div class="val">${fmtBytes(ddr.total_traffic_bytes || 0)}</div><div class="sub">${(ddr.ops_per_byte || 0).toFixed(1)} OPS/B</div></div>
      <div class="kpi"><div class="label">${t("metric.uram_used")}</div><div class="val">${mem.uram288_used || 0} / ${mem.uram288_total || 48}</div><div class="sub">${t("metric.lut_pages")}: ${mem.lut_pages_used || 0} / ${mem.lut_pages_capacity || 8}${lutSuffix}</div></div>
      <div class="kpi"><div class="label">${t("metric.num_instructions")}</div><div class="val">${comp.num_instructions || 0}</div><div class="sub">${t("metric.dma_overlap")}: ${(lat.dma_overlap_pct || 0).toFixed(1)}%</div></div>
    `;

    // Memory bars dynamically driven by target schema banks
    const memMap = {
      act_bank0: mem.act_bank0_peak_bytes || 0,
      act_bank1: mem.act_bank1_peak_bytes || 0,
      wgt_ping: mem.wgt_ping_peak_bytes || 0,
      wgt_pong: mem.wgt_pong_peak_bytes || 0,
    };
    const banks = (state.target && state.target.memory_banks) || [];
    $("memory-bars").innerHTML = banks.map((b) =>
      barRow(escHtml(t(b.label_key, b.default_label)), memMap[b.id] || 0, b.capacity_bytes, escHtml(b.color_hint || "#38bdf8"))
    ).join("") + barRow(escHtml(t("metric.lut_pages")), mem.lut_pages_used || 0, mem.lut_pages_capacity || 8, "#38bdf8",
      `${mem.lut_pages_used || 0} / ${mem.lut_pages_capacity || 8}${lutSuffix}`);

    const totDDR = ddr.total_traffic_bytes || 1;
    $("ddr-chart").innerHTML = [
      barRow(t("metric.act_rd"), ddr.act_rd_bytes || 0, totDDR, "#3b82f6"),
      barRow(t("metric.act_wr"), ddr.act_wr_bytes || 0, totDDR, "#10b981"),
      barRow(t("metric.wgt_rd"), ddr.wgt_rd_bytes || 0, totDDR, "#f59e0b"),
      barRow(t("metric.lut_rd"), ddr.lut_rd_bytes || 0, totDDR, "#a855f7"),
      `<div class="summary-grid" style="margin-top:8px">
         <div class="summary-kv">${t("metric.cma_alloc")}<b>${fmtBytes(ddr.cma_alloc_bytes || 0)}</b></div>
         <div class="summary-kv">${t("metric.ddr_file")}<b>${fmtBytes(ddr.ddr_file_size || 0)}</b></div>
       </div>`
    ].join("");

    const maxCyc = Math.max(lat.serial_cycles || 1, lat.overlap_cycles || 1);
    const qf = lat.queue_finish_cycles || {};
    $("latency-chart").innerHTML = [
      barRow(t("metric.serial_latency"), lat.serial_cycles || 0, maxCyc, "#64748b", `${(lat.serial_ms || 0).toFixed(3)} ms (${lat.serial_cycles || 0} cyc)`),
      barRow(t("metric.overlap_latency"), lat.overlap_cycles || 0, maxCyc, "#10b981", `${(lat.overlap_ms || 0).toFixed(3)} ms (${lat.overlap_cycles || 0} cyc)`),
      ...["LD", "ST", "CONV", "VEC"].map((q) =>
        barRow(`DAE ${q}`, qf[q] || 0, maxCyc, q === "CONV" ? "#38bdf8" : (q === "VEC" ? "#a855f7" : "#f59e0b"), `${qf[q] || 0} cyc`)
      ),
    ].join("");

    const opEntries = Object.entries(comp.op_counts || {}).sort((a, b) => b[1] - a[1]);
    const maxOp = opEntries.length ? opEntries[0][1] : 1;
    $("opcode-chart").innerHTML = opEntries.slice(0, 10).map(([k, v]) =>
      barRow(escHtml(k), v, maxOp, "#38bdf8", `${v}`)
    ).join("");

    const sched = a.schedule || [];
    if (sched.length) {
      $("schedule-card").classList.remove("hidden");
      const rows = sched.map((s) => `<tr>
        <td>${escHtml(s.type || "")}</td>
        <td>${escHtml(Array.isArray(s.layers) ? s.layers.join(",") : "-")}</td>
        <td>${escHtml(Array.isArray(s.out) ? s.out.join(", ") : (s.out || ""))}</td>
        <td><span class="chip">${escHtml(s.mode || "")}</span></td>
        <td>${escHtml(s.strips ?? "-")}</td>
        <td>${escHtml(s.r_step ?? "-")}</td>
        <td>${s.halo_overhead !== undefined ? (s.halo_overhead * 100).toFixed(2) + "%" : "-"}</td>
      </tr>`).join("");
      $("schedule-table").innerHTML = `<thead><tr>
        <th>${t("sched.col.type")}</th><th>${t("sched.col.layers")}</th><th>${t("sched.col.out")}</th>
        <th>${t("sched.col.mode")}</th><th>${t("sched.col.strips")}</th><th>${t("sched.col.step")}</th><th>${t("sched.col.halo")}</th>
      </tr></thead><tbody>${rows}</tbody>`;
    } else {
      $("schedule-card").classList.add("hidden");
    }
  }

  async function uploadFile(file, statusEl, targetFn) {
    const fd = new FormData();
    fd.append("file", file);
    const resp = await fetch("/api/upload", { method: "POST", body: fd });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "upload failed");
    statusEl.textContent = `${t("label.upload_ready")}: ${data.name} (${fmtBytes(data.size)})`;
    targetFn(data.path);
  }

  function renderInspectSummary(info) {
    state.lastInspect = info;
    const compat = info.compatibility || null;
    let compatHtml = "";
    if (compat) {
      const issues = compat.issues || [];
      if (compat.compatible && issues.length === 0) {
        compatHtml = `<div class="compat-banner compat-ok">✓ ${escHtml(t("compat.ok"))}</div>`;
      } else {
        const items = issues.map((it) => {
          const name = it.node_name || it.output || "";
          const head = `#${escHtml(it.node_index)} ${escHtml(it.op_type)}${name ? " (" + escHtml(name) + ")" : ""}`;
          const reason = escHtml(t(it.reason_key, it.detail || ""));
          const hint = it.hint_key ? escHtml(t(it.hint_key, "")) : "";
          return `<div class="compat-issue">
            <div class="compat-issue-head">✗ <b>${head}</b> — ${reason}</div>
            ${hint ? `<div class="compat-issue-hint">→ ${escHtml(t("compat.hint_prefix"))}: ${hint}</div>` : ""}
          </div>`;
        }).join("");
        compatHtml = `<div class="compat-banner compat-err">✗ ${escHtml(t("compat.fail_count", "", { count: issues.length }))}</div>
          <div class="compat-list">${items}</div>`;
      }
    }
    $("model-summary").innerHTML = `<div class="summary-grid">
      <div class="summary-kv">${escHtml(t("label.nodes"))}<b>${escHtml(info.node_count)}</b></div>
      <div class="summary-kv">${escHtml(t("label.params_count"))}<b>${escHtml(info.parameter_count)}</b></div>
      <div class="summary-kv">${escHtml(t("label.opset"))}<b>${escHtml(info.opset_version)}</b></div>
      <div class="summary-kv">${escHtml(t("label.suggested_pipeline"))}<b>${escHtml(info.suggested_pipeline)}</b></div>
    </div>${compatHtml}`;
  }

  async function runInspect() {
    const path = $("onnx-path").value.trim();
    if (!path) { setStatus("error.missing_onnx", "status-err"); return; }
    setStatus("status.inspecting", "status-busy");
    try {
      const resp = await fetch("/api/inspect", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ onnx_path: path }),
      });
      const info = await resp.json();
      if (!resp.ok) throw new Error(info.error || "inspect failed");
      renderInspectSummary(info);
      const compat = info.compatibility || {};
      if (compat.compatible === false) {
        setStatus("status.failed", "status-err", t("compat.fail_count", "", { count: compat.unsupported_count || (compat.issues || []).length }));
      } else {
        setStatus("status.ready", "status-ready");
      }
    } catch (e) {
      setStatus("status.failed", "status-err", t("error.generic", "", { msg: e.message }));
    }
  }

  async function runCompile() {
    const onnxPath = $("onnx-path").value.trim();
    const outDir = $("out-dir").value.trim();
    if (!onnxPath) { setStatus("error.missing_onnx", "status-err"); return; }
    switchTab("logs");
    $("log-output").textContent = "";
    $("progress-fill").style.width = "0%";
    $("progress-pct").textContent = "0%";
    setStatus("status.compiling", "status-busy");

    const resp = await fetch("/api/compile/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target: state.target ? state.target.id : "",
        onnx_path: onnxPath,
        out_dir: outDir,
        params: state.params,
      }),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop();
      for (const block of parts) {
        const lines = block.split("\n");
        let evName = "message";
        let dataLine = "";
        for (const l of lines) {
          if (l.startsWith("event:")) evName = l.slice(6).trim();
          else if (l.startsWith("data:")) dataLine += l.slice(5).trim();
        }
        if (!dataLine) continue;
        const payload = JSON.parse(dataLine);
        if (evName === "progress") {
          const pct = payload.percent || 0;
          $("progress-fill").style.width = `${pct}%`;
          $("progress-pct").textContent = `${pct}%`;
          logLine(`[${pct}%] ${t(payload.i18n_key, payload.stage)}`);
        } else if (evName === "error") {
          const msg = payload.code ? t(`diag.${payload.code}`, payload.message) : payload.message;
          logLine(msg);
          if (Array.isArray(payload.issues)) {
            for (const it of payload.issues) {
              const name = it.node_name || it.output || "";
              const head = `#${it.node_index} ${it.op_type}${name ? " (" + name + ")" : ""}`;
              logLine(`  ✗ ${head} — ${t(it.reason_key, it.detail || "")}`);
              if (it.hint_key) logLine(`    → ${t("compat.hint_prefix")}: ${t(it.hint_key, "")}`);
            }
          }
          setStatus("status.failed", "status-err", msg);
        } else if (evName === "result") {
          state.lastBundleDir = payload.bundle_dir || outDir;
          $("analyze-dir").value = state.lastBundleDir;
          if (payload.verify) {
            logLine(t("log.verify_summary", "", {
              ins: payload.verify.num_instructions,
              bytes: payload.verify.physical_bytes_checked,
              bad: payload.verify.total_mismatches,
            }));
          }
          setStatus("status.done", "status-done");
          if (payload.analysis) {
            renderAnalysis(payload.analysis);
            switchTab("analysis");
          }
        }
      }
    }
  }

  async function init() {
    const i18nResp = await fetch("/api/i18n");
    const i18nData = await i18nResp.json();
    state.lang = i18nData.active;
    state.catalogs = i18nData.catalogs;

    const langSel = $("lang-select");
    langSel.innerHTML = i18nData.available.map((code) => {
      const name = (state.catalogs[code] && state.catalogs[code]["app.lang_name"]) || code;
      return `<option value="${code}" ${code === state.lang ? "selected" : ""}>${name}</option>`;
    }).join("");
    langSel.onchange = async () => {
      state.lang = langSel.value;
      await fetch("/api/i18n", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ lang: state.lang }),
      });
      applyI18n();
    };

    const schResp = await fetch("/api/targets");
    state.schema = await schResp.json();
    const tSel = $("target-select");
    tSel.innerHTML = state.schema.targets.map((tg) => `<option value="${tg.id}">${tg.display_name}</option>`).join("");
    tSel.onchange = () => selectTarget(tSel.value);
    selectTarget(state.schema.targets[0].id);

    document.querySelectorAll(".tab").forEach((btn) => {
      btn.onclick = () => switchTab(btn.dataset.tab);
    });
    $("btn-toggle-adv").onclick = () => {
      state.showAdvanced = !state.showAdvanced;
      applyI18n();
    };
    $("mode-path").onclick = () => {
      $("mode-path").classList.add("active");
      $("mode-upload").classList.remove("active");
      $("input-path-box").classList.remove("hidden");
      $("input-upload-box").classList.add("hidden");
    };
    $("mode-upload").onclick = () => {
      $("mode-upload").classList.add("active");
      $("mode-path").classList.remove("active");
      $("input-upload-box").classList.remove("hidden");
      $("input-path-box").classList.add("hidden");
    };
    $("onnx-file").onchange = async (e) => {
      if (e.target.files[0]) await uploadFile(e.target.files[0], $("onnx-file-status"), (p) => { $("onnx-path").value = p; });
    };
    $("npy-file").onchange = async (e) => {
      if (e.target.files[0]) await uploadFile(e.target.files[0], $("npy-file-status"), (p) => { state.params["sample"] = p; renderParams(); });
    };
    $("btn-inspect").onclick = runInspect;
    $("btn-compile").onclick = runCompile;
    $("btn-analyze").onclick = async () => {
      const dir = $("analyze-dir").value.trim();
      if (!dir) return;
      const resp = await fetch("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ bundle_dir: dir }),
      });
      const data = await resp.json();
      if (resp.ok) { state.lastBundleDir = dir; renderAnalysis(data); }
      else setStatus("status.failed", "status-err", data.error);
    };
    $("btn-verify").onclick = async () => {
      const dir = $("analyze-dir").value.trim();
      if (!dir) return;
      setStatus("status.verifying", "status-busy");
      const resp = await fetch("/api/verify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ bundle_dir: dir }),
      });
      const data = await resp.json();
      if (data && data.passed) setStatus("status.verify_pass", "status-done");
      else setStatus("status.verify_fail", "status-err");
    };
    $("btn-download").onclick = () => {
      const dir = $("analyze-dir").value.trim() || state.lastBundleDir;
      if (dir) window.location.href = `/api/bundle/download?dir=${encodeURIComponent(dir)}`;
    };

    applyI18n();
  }

  init().catch((err) => console.error(err));
})();
