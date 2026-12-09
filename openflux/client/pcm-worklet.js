// AudioWorklet: microphone float32 -> int16 PCM packets (~20 ms) posted to the main thread.
class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super();
    this.packet = Math.round(sampleRate / 50); // 20 ms at the device's own rate
    this.buf = new Int16Array(this.packet);
    this.n = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    let peak = 0;
    this.sq = this.sq || 0;
    for (let i = 0; i < ch.length; i++) {
      const s = Math.max(-1, Math.min(1, ch[i]));
      peak = Math.max(peak, Math.abs(s));
      this.sq += s * s;
      this.buf[this.n++] = s < 0 ? s * 0x8000 : s * 0x7fff;
      if (this.n === this.packet) {
        const rms = Math.sqrt(this.sq / this.packet);
        this.sq = 0;
        this.port.postMessage({ pcm: this.buf.buffer, peak, rms }, [this.buf.buffer]);
        this.buf = new Int16Array(this.packet);
        this.n = 0;
        peak = 0;
      }
    }
    return true;
  }
}

registerProcessor("pcm-capture", PcmCapture);
