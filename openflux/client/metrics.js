// OpenFlux demo: live latency and load metrics.
//
// This connection (measured in the browser, no protocol changes):
//   processing lag  = audio sent so far − audio_window_end of the event just received
//                     (160 ms chunking + queueing + GPU + network: how far behind the server is)
//   word lag        = audio sent so far − end time of a newly shown last word
//                     (how late a word appears after it was spoken)
//   end-of-turn     = audio sent so far − where your voice last stopped, on EndOfTurn: what you
//                     wait. Voice = mic level 15 dB over the background noise (tracked here), and
//                     above -50 dBFS. (Not from the words' time stamps: the model emits words late.)
// Server (GET /stats about once a second): round time, GPU busy share, streams, memory.
const Metrics = (() => {
  const $ = (id) => document.getElementById(id);
  const HISTORY_S = 120; // chart window
  const conn = { sentSamples: 0, rate: 16000, lastWordEnd: null, proc: [], word: [], eot: [], floor: null, voiceEnd: null };
  const series = { round: [], lag: [] }; // [{t (ms since page load), v (ms)}]
  let budgetMs = 160;

  const pct = (xs, q) => {
    if (!xs.length) return null;
    const s = [...xs].sort((a, b) => a - b);
    return s[Math.min(s.length - 1, Math.max(0, Math.ceil((q / 100) * s.length) - 1))];
  };
  const ms = (v) => (v == null ? "–" : `${Math.round(v)} ms`);
  const recent = (xs) => xs.slice(-200);
  const sentSec = () => conn.sentSamples / conn.rate;

  function push(name, v) {
    const now = performance.now();
    const s = series[name];
    s.push({ t: now, v });
    while (s.length && s[0].t < now - HISTORY_S * 1000) s.shift();
  }

  // ---- this connection --------------------------------------------------------------------
  function reset(rate) {
    Object.assign(conn, { sentSamples: 0, rate, lastWordEnd: null, proc: [], word: [], eot: [], floor: null, voiceEnd: null });
    series.lag = [];
    renderConn();
    drawAll();
  }

  function onSent(samples, rms) {
    conn.sentSamples += samples;
    if (rms == null) return;
    // background noise: follow it down at once, up slowly (~1 dB/s), so speech doesn't raise it
    conn.floor = conn.floor == null ? rms : Math.min(rms, conn.floor * 1.0025);
    if (rms > Math.max(conn.floor * 5.6, 0.00316)) conn.voiceEnd = sentSec();
  }

  function onEvent(m) {
    if (m.type !== "TurnInfo") return;
    const sent = sentSec();
    const lag = 1000 * (sent - m.audio_window_end);
    conn.proc.push(lag);
    push("lag", lag);
    const last = m.words && m.words.length ? m.words[m.words.length - 1] : null;
    if (last && last.end !== conn.lastWordEnd) {
      conn.word.push(1000 * (sent - last.end));
      conn.lastWordEnd = last.end;
    }
    if (m.event === "EndOfTurn" && conn.voiceEnd != null)
      conn.eot.push({ ms: 1000 * (sent - conn.voiceEnd), trigger: m.trigger });
    if (m.event === "EndOfTurn") conn.lastWordEnd = null;
    conn.proc = recent(conn.proc);
    conn.word = recent(conn.word);
    renderConn();
  }

  function renderConn() {
    const p = recent(conn.proc), w = recent(conn.word);
    $("m-proc").textContent = ms(pct(p, 50));
    $("m-proc-sub").textContent = p.length ? `p95 ${ms(pct(p, 95))} · last ${ms(p[p.length - 1])}` : "speak to measure";
    $("m-word").textContent = ms(pct(w, 50));
    $("m-word-sub").textContent = w.length ? `p95 ${ms(pct(w, 95))} · ${w.length} words` : "speak to measure";
    const e = conn.eot;
    const last = e[e.length - 1];
    $("m-eot").textContent = last ? ms(last.ms) : "–";
    $("m-eot-sub").textContent = last
      ? `${last.trigger} · mean ${ms(e.reduce((a, x) => a + x.ms, 0) / e.length)} over ${e.length}`
      : "after your voice stops";
    $("m-sent").textContent = `${sentSec().toFixed(1)} s`;
  }

  // ---- server -----------------------------------------------------------------------------
  function status(p95) {
    if (p95 < budgetMs / 2) return ["ok", "OK"];
    if (p95 < budgetMs) return ["warn", "Busy"];
    return ["bad", "Behind"];
  }

  async function poll() {
    try {
      const key = (document.getElementById("apikey") || {}).value;
      const r = await fetch("/stats", { cache: "no-store",
                                        headers: key ? { Authorization: `Token ${key.trim()}` } : {} });
      const b = await r.json();
      if (!b.ready) { $("m-server-note").textContent = b.error ? `Not ready: ${b.error}` : "Models are loading…"; return; }
      const s = b.streams, g = b.gpu;
      budgetMs = s.round_budget_ms || 160;
      $("m-server-note").textContent =
        `${s.precision}${s.cuda_graphs ? " · CUDA graphs" : ""} · batches of up to ${s.max_batch}` +
        (g ? ` · ${g.name}` : "") + ` · last ${s.window_s} s`;
      $("m-streams").textContent = `${s.active} / ${s.max}`;
      $("m-streams-sub").textContent = `batch size ${s.recent_mean_batch_size || 0} (mean)`;
      $("m-round").textContent = s.recent_p95_round_ms ? ms(s.recent_p95_round_ms) : "idle";
      const [cls, label] = status(s.recent_p95_round_ms);
      const st = $("m-round-status");
      st.className = "status-pill " + (s.recent_p95_round_ms ? cls : "");
      st.textContent = s.recent_p95_round_ms ? label : "";
      $("m-round-sub").textContent = `p50 ${ms(s.recent_p50_round_ms)} · budget ${ms(budgetMs)}`;
      $("m-busy").textContent = `${Math.round(100 * s.busy)}%`;
      $("m-busy-sub").textContent = `${s.audio_x_realtime}× real time audio`;
      $("m-gpu").textContent = g ? `${(g.used_mb / 1024).toFixed(1)} GB` : "–";
      $("m-gpu-sub").textContent = g ? `of ${(g.total_mb / 1024).toFixed(1)} GB · ours ${(g.reserved_mb / 1024).toFixed(1)} GB` : "no GPU";
      const probs = s.errors + s.dropped_lagging + s.rejected_full;
      $("m-probs").textContent = String(probs);
      $("m-probs-sub").textContent = `${s.errors} errors · ${s.dropped_lagging} too far behind · ${s.rejected_full} at capacity`;
      push("round", s.recent_p95_round_ms || 0);
      drawAll();
    } catch (e) {
      $("m-server-note").textContent = "Server unreachable";
    }
  }

  // ---- charts: one series each, value vs. time, with hover readout ---------------------------
  function draw(svgId, data, { budget = null, label }) {
    const svg = $(svgId);
    const W = svg.clientWidth || 300, H = 110, L = 38, R = 8, T = 8, B = 18;
    const now = performance.now();
    const t0 = now - HISTORY_S * 1000;
    const maxV = Math.max(budget ? budget * 1.15 : 0, 50, ...data.map((d) => d.v)) * 1.05;
    const x = (t) => L + ((t - t0) / (HISTORY_S * 1000)) * (W - L - R);
    const y = (v) => T + (1 - v / maxV) * (H - T - B);
    const tick = maxV > 400 ? 200 : maxV > 200 ? 100 : 50;
    let out = "";
    for (let v = 0; v <= maxV; v += tick) {
      out += `<line class="grid" x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/>` +
             `<text class="axis" x="${L - 6}" y="${y(v) + 4}" text-anchor="end">${v}</text>`;
    }
    out += `<text class="axis" x="${L}" y="${H - 4}">−${HISTORY_S} s</text>` +
           `<text class="axis" x="${W - R}" y="${H - 4}" text-anchor="end">now</text>`;
    if (budget) {
      out += `<line class="budget" x1="${L}" x2="${W - R}" y1="${y(budget)}" y2="${y(budget)}"/>` +
             `<text class="axis" x="${L + 4}" y="${y(budget) - 4}">${budget} ms budget</text>`;
    }
    if (data.length > 1) {
      const pts = data.map((d) => `${x(d.t).toFixed(1)},${y(d.v).toFixed(1)}`).join(" ");
      out += `<polyline class="series" points="${pts}"/>`;
    } else if (!data.length) {
      out += `<text class="axis" x="${(L + W - R) / 2}" y="${H / 2}" text-anchor="middle">no data yet</text>`;
    }
    out += `<g class="hover" visibility="hidden"><line class="cross" y1="${T}" y2="${H - B}"/><circle r="4"/></g>`;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = out;
    svg.setAttribute("aria-label", `${label}: ${data.length ? Math.round(data[data.length - 1].v) + " ms now" : "no data"}`);
    svg._geom = { data, x, y };
  }

  function attachHover(svgId, tipId, unitLabel) {
    const svg = $(svgId), tip = $(tipId);
    svg.addEventListener("mousemove", (ev) => {
      const g = svg._geom;
      if (!g || !g.data.length) return;
      const r = svg.getBoundingClientRect();
      const px = ((ev.clientX - r.left) / r.width) * (svg.viewBox.baseVal.width || r.width);
      let best = g.data[0];
      for (const d of g.data) if (Math.abs(g.x(d.t) - px) < Math.abs(g.x(best.t) - px)) best = d;
      const h = svg.querySelector(".hover");
      h.setAttribute("visibility", "visible");
      h.querySelector("line").setAttribute("x1", g.x(best.t));
      h.querySelector("line").setAttribute("x2", g.x(best.t));
      h.querySelector("circle").setAttribute("cx", g.x(best.t));
      h.querySelector("circle").setAttribute("cy", g.y(best.v));
      tip.hidden = false;
      tip.textContent = `${Math.round(best.v)} ms ${unitLabel} · ${((performance.now() - best.t) / 1000).toFixed(0)} s ago`;
    });
    svg.addEventListener("mouseleave", () => {
      const h = svg.querySelector(".hover");
      if (h) h.setAttribute("visibility", "hidden");
      tip.hidden = true;
    });
  }

  function drawAll() {
    draw("chart-round", series.round, { budget: budgetMs, label: "Server round time p95" });
    draw("chart-lag", series.lag, { label: "Processing lag of this connection" });
  }

  attachHover("chart-round", "tip-round", "round p95");
  attachHover("chart-lag", "tip-lag", "processing lag");
  window.addEventListener("resize", drawAll);
  poll();
  setInterval(poll, 1000);
  setInterval(renderConn, 500);

  return { reset, onSent, onEvent };
})();
