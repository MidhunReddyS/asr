// OpenVox demo: plays pcm_24000 as it arrives, highlights characters from the alignment.
const $ = (id) => document.getElementById(id);
const RATE = 24000;
let audioCtx = null, playHead = 0, ws = null, abort = null, timers = [], t0 = 0, gaps = 0, audioS = 0, first = null;

function log(s) { const el = $("log"); el.textContent += s + "\n"; el.scrollTop = el.scrollHeight; }
function headers() { const k = $("key").value.trim(); return k ? { "xi-api-key": k } : {}; }

async function loadVoices() {
  try {
    const r = await fetch("/v1/voices", { headers: headers() });
    const j = await r.json();
    const sel = $("voice"); sel.innerHTML = "";
    for (const v of j.voices || []) {
      const o = document.createElement("option");
      o.value = v.voice_id; o.textContent = `${v.voice_id} (${v.labels.language}, ${v.labels.gender || "-"})`;
      sel.appendChild(o);
    }
    if ([...sel.options].some((o) => o.value === "af_heart")) sel.value = "af_heart";
    if (!sel.options.length) { log("model still loading..."); setTimeout(loadVoices, 2000); }
  } catch (e) { log("voices: " + e); setTimeout(loadVoices, 2000); }
}

function reset() {
  stop();
  audioCtx = audioCtx || new AudioContext({ sampleRate: RATE });
  audioCtx.resume();
  playHead = 0; gaps = 0; audioS = 0; first = null; t0 = performance.now();
  $("spoken").innerHTML = "";
  ["m-first", "m-audio", "m-gen", "m-gaps"].forEach((id) => ($(id).textContent = "–"));
  $("go").disabled = true; $("stop").disabled = false;
}

function stop() {
  if (ws) { try { ws.close(); } catch (e) {} ws = null; }
  if (abort) { abort.abort(); abort = null; }
  timers.forEach(clearTimeout); timers = [];
  if (audioCtx) { audioCtx.close(); audioCtx = null; }
  $("go").disabled = false; $("stop").disabled = true;
}

function done() {
  $("m-gen").textContent = ((performance.now() - t0) / 1000).toFixed(2);
  $("go").disabled = false;
}

// s16le bytes -> scheduled playback; returns the context time this audio starts at
function play(bytes) {
  const n = Math.floor(bytes.byteLength / 2);
  if (!n || !audioCtx) return null;
  const view = new DataView(bytes.buffer, bytes.byteOffset, n * 2);
  const buf = audioCtx.createBuffer(1, n, RATE);
  const ch = buf.getChannelData(0);
  for (let i = 0; i < n; i++) ch[i] = view.getInt16(i * 2, true) / 32768;
  const src = audioCtx.createBufferSource();
  src.buffer = buf; src.connect(audioCtx.destination);
  const now = audioCtx.currentTime;
  if (playHead && playHead < now - 0.02) gaps++;
  const at = Math.max(now + 0.03, playHead);
  src.start(at);
  playHead = at + n / RATE;
  audioS += n / RATE;
  if (first === null) { first = performance.now() - t0; $("m-first").textContent = first.toFixed(0); }
  $("m-audio").textContent = audioS.toFixed(2);
  $("m-gaps").textContent = gaps;
  return at;
}

function highlight(chars, startsMs, at) {
  const box = $("spoken");
  const spans = chars.map((c) => { const s = document.createElement("span"); s.textContent = c; box.appendChild(s); return s; });
  if (at === null || !audioCtx) return;
  const base = (at - audioCtx.currentTime) * 1000;
  spans.forEach((s, i) => {
    timers.push(setTimeout(() => s.classList.add("on"), base + startsMs[i]));
    timers.push(setTimeout(() => s.classList.remove("on"), base + startsMs[i] + 350));
  });
}

const b64 = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

async function speakHttp(text, voice, speed) {
  abort = new AbortController();
  const r = await fetch(`/v1/text-to-speech/${voice}/stream/with-timestamps?output_format=pcm_24000`, {
    method: "POST", signal: abort.signal, headers: { "content-type": "application/json", ...headers() },
    body: JSON.stringify({ text, model_id: "any", voice_settings: { speed } }),
  });
  if (!r.ok) { log(`HTTP ${r.status}: ${await r.text()}`); return done(); }
  const reader = r.body.getReader(); const dec = new TextDecoder(); let rest = "", odd = null;
  for (;;) {
    const { value, done: end } = await reader.read();
    if (end) break;
    rest += dec.decode(value, { stream: true });
    let i;
    while ((i = rest.indexOf("\n")) >= 0) {
      const line = rest.slice(0, i); rest = rest.slice(i + 1);
      if (!line.trim()) continue;
      const j = JSON.parse(line);
      const at = play(b64(j.audio_base64));
      const a = j.alignment;
      if (a) {
        const t = a.character_start_times_seconds; const off = t[0];
        highlight(a.characters, t.map((x) => (x - off) * 1000 + 0), at);
      }
    }
  }
  done();
}

function speakWs(text, voice, speed, cps) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/v1/text-to-speech/${voice}/stream-input?model_id=any&output_format=pcm_24000&auto_mode=true`);
  ws.onopen = () => {
    const key = $("key").value.trim();
    ws.send(JSON.stringify({ text: " ", voice_settings: { speed }, ...(key ? { xi_api_key: key } : {}) }));
    // pretend to be an LLM: a few characters at a time
    let i = 0; const step = 4, every = (1000 * step) / cps;
    const tick = () => {
      if (!ws || ws.readyState !== 1) return;
      if (i >= text.length) { ws.send(JSON.stringify({ text: "" })); return; }
      ws.send(JSON.stringify({ text: text.slice(i, i + step) })); i += step;
      timers.push(setTimeout(tick, every));
    };
    tick();
  };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.error) { log(`error ${m.error}: ${m.message}`); return; }
    if (m.audio) {
      const at = play(b64(m.audio));
      if (m.alignment) highlight(m.alignment.chars, m.alignment.charStartTimesMs, at);
    }
    if (m.isFinal) done();
  };
  ws.onclose = (e) => { if (e.code !== 1000) log(`socket closed ${e.code} ${e.reason || ""}`); };
}

$("go").onclick = () => {
  const text = $("text").value.trim(); if (!text) return;
  reset();
  const voice = $("voice").value, speed = parseFloat($("speed").value) || 1, cps = parseFloat($("cps").value) || 60;
  log(`${$("mode").value}: ${voice}, ${text.length} chars`);
  if ($("mode").value === "http") speakHttp(text, voice, speed).catch((e) => { if (e.name !== "AbortError") log(String(e)); done(); });
  else speakWs(text, voice, speed, cps);
};
$("stop").onclick = stop;
$("key").onchange = loadVoices;

async function pollStats() {
  try {
    const r = await fetch("/stats", { headers: headers() });
    if (r.ok) {
      const s = await r.json();
      $("m-load").textContent = `${s.streams} / ${Math.round((s.utilization || 0) * 100)}%`;
    }
  } catch (e) {}
  setTimeout(pollStats, 1500);
}
loadVoices(); pollStats();
