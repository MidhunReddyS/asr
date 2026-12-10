// OpenFlux browser demo: microphone -> /v2/listen -> Flux-style turn events.
const $ = (id) => document.getElementById(id);
let ws = null, ctx = null, stream = null, node = null;
let liveTurn = null; // DOM node of the turn in progress

function setStatus(text, cls = "") {
  $("status").textContent = text;
  $("dot").className = "dot " + cls;
}

function log(ev, text) {
  const div = document.createElement("div");
  div.className = "ev-" + ev;
  div.textContent = `${ev.padEnd(15)} ${text}`;
  $("log").prepend(div);
  while ($("log").childNodes.length > 300) $("log").lastChild.remove();
}

function setBar(id, value) {
  $(id).firstElementChild.style.width = `${Math.round(Math.min(1, value) * 100)}%`;
}

function turnNode(m) {
  if (!liveTurn) {
    const empty = $("turns").querySelector(".empty");
    if (empty) empty.remove();
    liveTurn = document.createElement("div");
    liveTurn.className = "turn live";
    liveTurn.innerHTML = '<div class="meta"></div><div class="text"></div>';
    $("turns").prepend(liveTurn);
  }
  liveTurn.querySelector(".text").textContent = m.transcript;
  liveTurn.querySelector(".meta").textContent =
    `turn ${m.turn_index} · ${m.audio_window_start.toFixed(2)}–${m.audio_window_end.toFixed(2)} s` +
    (m.language ? ` · ${m.language}` : "");
  return liveTurn;
}

function onMessage(m) {
  Metrics.onEvent(m);
  if (m.type === "Connected") { setStatus("Listening", "live"); return; }
  if (m.type === "Error") { setStatus(`${m.code}: ${m.description}`, "err"); log("Error", m.description); return; }
  if (m.type !== "TurnInfo") { log(m.type, JSON.stringify(m)); return; }

  const conf = m.end_of_turn_confidence;
  $("conf-val").textContent = conf.toFixed(2);
  setBar("conf-bar", conf);
  $("conf-bar").classList.toggle("hot", conf >= 0.6);

  if (m.event !== "Update") log(m.event, m.transcript || "");
  if (!m.transcript && m.event !== "EndOfTurn") return;
  const node = turnNode(m);
  node.classList.toggle("eager", m.event === "EagerEndOfTurn");
  if (m.event === "TurnResumed") node.classList.remove("eager");
  if (m.event === "EndOfTurn") {
    node.classList.remove("live", "eager");
    node.querySelector(".meta").textContent += ` · ${m.trigger}`;
    liveTurn = null;
  }
}

async function start() {
  if (!window.isSecureContext || !navigator.mediaDevices) {
    // Browsers only expose the microphone on https:// pages or http://localhost.
    setStatus("Microphone needs HTTPS or localhost: open this page over https://, or tunnel it " +
              "(ssh -L 8000:localhost:8000 user@server, then http://localhost:8000)", "err");
    return;
  }
  $("start").disabled = true;
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
  } catch (e) {
    setStatus("Microphone blocked: " + e.message, "err");
    $("start").disabled = false;
    return;
  }
  ctx = new AudioContext(); // device's own rate; the server resamples
  await ctx.audioWorklet.addModule("/client/pcm-worklet.js");
  const src = ctx.createMediaStreamSource(stream);
  node = new AudioWorkletNode(ctx, "pcm-capture");
  src.connect(node);

  const q = new URLSearchParams({ encoding: "linear16", sample_rate: String(ctx.sampleRate),
                                  eot_threshold: $("eot").value });
  if ($("eager").value) q.set("eager_eot_threshold", $("eager").value);
  if ($("lang").value.trim()) q.set("language_hint", $("lang").value.trim());
  const proto = location.protocol === "https:" ? "wss" : "ws";
  Metrics.reset(ctx.sampleRate);
  // Browsers can't set headers on a WebSocket: the key goes in the subprotocol, as with Deepgram.
  const key = $("apikey").value.trim();
  ws = key ? new WebSocket(`${proto}://${location.host}/v2/listen?${q}`, ["token", key])
           : new WebSocket(`${proto}://${location.host}/v2/listen?${q}`);
  ws.binaryType = "arraybuffer";
  setStatus("Connecting…");
  ws.onmessage = (e) => onMessage(JSON.parse(e.data));
  ws.onclose = () => { setStatus("Disconnected"); cleanup(); };
  ws.onerror = () => setStatus("Connection error", "err");
  node.port.onmessage = ({ data }) => {
    setBar("level-bar", data.peak * 1.5);
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(data.pcm);
      Metrics.onSent(data.pcm.byteLength / 2, data.rms);
    }
  };
  $("stop").disabled = false;
  $("force").disabled = false;
}

function stop() {
  // Stop capturing first: a stopped track still feeds silence into the worklet, which would
  // keep sending audio after CloseStream.
  if (node) { node.port.onmessage = null; node.disconnect(); }
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (ws && ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify({ type: "CloseStream" }));
  setStatus("Finishing…");
  $("stop").disabled = true;
}

function cleanup() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (ctx) ctx.close();
  ws = ctx = stream = node = null;
  liveTurn = null;
  setBar("level-bar", 0);
  $("start").disabled = false;
  $("stop").disabled = true;
  $("force").disabled = true;
}

$("start").onclick = start;
$("stop").onclick = stop;
$("force").onclick = () => ws && ws.send(JSON.stringify({ type: "ForceEndTurn" }));
