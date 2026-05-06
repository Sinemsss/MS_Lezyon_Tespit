// =====================================================
// NeuroSonic - Web Audio API ile lezyon sonifikasyon
// Her lezyon -> bir ses (oscillator + filtre + vibrato + envelope)
// =====================================================

const NeuroSound = (() => {

  let ctx = null;
  let masterGain = null;
  let analyser = null;
  let currentSound = null;
  let isPlaying = false;
  let animationId = null;
  let scheduledTimers = [];

  function ensureCtx() {
    if (!ctx) {
      ctx = new (window.AudioContext || window.webkitAudioContext)();
      masterGain = ctx.createGain();
      masterGain.gain.value = 0.6;

      analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;

      masterGain.connect(analyser);
      analyser.connect(ctx.destination);
    }
    if (ctx.state === "suspended") ctx.resume();
  }

  function load(soundData) {
    currentSound = soundData;
    if (!soundData || !soundData.voices || soundData.voices.length === 0) {
      drawIdle();
      return;
    }
    drawIdle();
  }

  function playOnce() {
    if (!currentSound || currentSound.voices.length === 0) return;
    ensureCtx();
    stopAll();
    isPlaying = true;

    const beatSec = 60.0 / currentSound.tempo_bpm;
    const chips = document.querySelectorAll(".voice-chip");

    currentSound.voices.forEach((v, i) => {
      const startTime = ctx.currentTime + i * beatSec * 0.45;
      scheduleVoice(v, startTime);

      const chip = chips[i];
      if (chip) {
        const t = setTimeout(() => chip.classList.add("playing"), i * beatSec * 0.45 * 1000);
        const t2 = setTimeout(() => chip.classList.remove("playing"),
                              (i * beatSec * 0.45 + v.length_sec) * 1000);
        scheduledTimers.push(t, t2);
      }
    });

    const totalDur = (currentSound.voices.length * beatSec * 0.45 +
                      currentSound.voices[currentSound.voices.length - 1].length_sec) * 1000;
    const tEnd = setTimeout(() => { isPlaying = false; }, totalDur + 200);
    scheduledTimers.push(tEnd);

    drawWaveform();
  }

  function scheduleVoice(v, startTime) {
    const osc = ctx.createOscillator();
    osc.type = v.wave;
    osc.frequency.value = v.freq;

    // Vibrato (LFO)
    let vibratoOsc = null, vibratoGain = null;
    if (v.vibrato_hz > 0.5) {
      vibratoOsc = ctx.createOscillator();
      vibratoOsc.frequency.value = v.vibrato_hz;
      vibratoGain = ctx.createGain();
      vibratoGain.gain.value = 4; // 4 Hz derinlik
      vibratoOsc.connect(vibratoGain);
      vibratoGain.connect(osc.frequency);
      vibratoOsc.start(startTime);
      vibratoOsc.stop(startTime + v.length_sec + 0.1);
    }

    // Low-pass filtre
    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.value = v.cutoff;
    filter.Q.value = 1.5;

    // Stereo pan
    const panner = ctx.createStereoPanner();
    panner.pan.value = v.pan;

    // ADSR envelope
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0, startTime);
    gain.gain.linearRampToValueAtTime(v.amp, startTime + 0.05);
    gain.gain.linearRampToValueAtTime(v.amp * 0.7, startTime + v.length_sec * 0.4);
    gain.gain.linearRampToValueAtTime(0, startTime + v.length_sec);

    osc.connect(filter).connect(panner).connect(gain).connect(masterGain);
    osc.start(startTime);
    osc.stop(startTime + v.length_sec + 0.1);
  }

  function stopAll() {
    isPlaying = false;
    scheduledTimers.forEach(t => clearTimeout(t));
    scheduledTimers = [];
    document.querySelectorAll(".voice-chip").forEach(c => c.classList.remove("playing"));
    if (animationId) {
      cancelAnimationFrame(animationId);
      animationId = null;
    }
    drawIdle();
  }

  // ====== Visualizasyon ======
  function drawWaveform() {
    const canvas = document.getElementById("soundCanvas");
    if (!canvas || !analyser) return;
    const ctx2d = canvas.getContext("2d");
    canvas.width = canvas.clientWidth;
    const W = canvas.width, H = canvas.height;
    const buf = new Uint8Array(analyser.frequencyBinCount);

    function frame() {
      analyser.getByteTimeDomainData(buf);
      ctx2d.fillStyle = "#0b1221";
      ctx2d.fillRect(0, 0, W, H);

      // Grid
      ctx2d.strokeStyle = "rgba(34,211,238,0.10)";
      ctx2d.lineWidth = 1;
      for (let x = 0; x < W; x += 40) {
        ctx2d.beginPath(); ctx2d.moveTo(x, 0); ctx2d.lineTo(x, H); ctx2d.stroke();
      }

      // Wave
      ctx2d.strokeStyle = "#22d3ee";
      ctx2d.lineWidth = 2;
      ctx2d.shadowBlur = 16;
      ctx2d.shadowColor = "#22d3ee";
      ctx2d.beginPath();
      const slice = W / buf.length;
      let x = 0;
      for (let i = 0; i < buf.length; i++) {
        const y = (buf[i] / 128.0) * (H / 2);
        if (i === 0) ctx2d.moveTo(x, y);
        else ctx2d.lineTo(x, y);
        x += slice;
      }
      ctx2d.stroke();
      ctx2d.shadowBlur = 0;

      // Frekans spektrumu (alta bar)
      const freqBuf = new Uint8Array(analyser.frequencyBinCount);
      analyser.getByteFrequencyData(freqBuf);
      const bars = 64;
      const barW = W / bars;
      for (let i = 0; i < bars; i++) {
        const v = freqBuf[i * 4] / 255;
        const h = v * 30;
        ctx2d.fillStyle = `hsla(${190 + i*1.5}, 90%, ${50 + v*20}%, 0.5)`;
        ctx2d.fillRect(i * barW, H - h, barW - 1, h);
      }

      if (isPlaying) animationId = requestAnimationFrame(frame);
      else drawIdle();
    }
    frame();
  }

  function drawIdle() {
    const canvas = document.getElementById("soundCanvas");
    if (!canvas) return;
    const ctx2d = canvas.getContext("2d");
    canvas.width = canvas.clientWidth;
    const W = canvas.width, H = canvas.height;
    ctx2d.fillStyle = "#0b1221";
    ctx2d.fillRect(0, 0, W, H);
    ctx2d.strokeStyle = "rgba(34,211,238,0.30)";
    ctx2d.lineWidth = 1;
    ctx2d.beginPath();
    ctx2d.moveTo(0, H/2); ctx2d.lineTo(W, H/2); ctx2d.stroke();

    if (currentSound && currentSound.voices.length > 0) {
      // Lezyonlari kucuk daireler olarak goster
      currentSound.voices.forEach((v, i) => {
        const x = ((v.pan + 1) / 2) * W;
        const y = H/2 - (v.freq - 110) / (1760 - 110) * (H/2 - 10);
        ctx2d.fillStyle = "#ef4444";
        ctx2d.shadowBlur = 12;
        ctx2d.shadowColor = "#ef4444";
        ctx2d.beginPath();
        ctx2d.arc(x, y, 4 + Math.log(v.amp * 100), 0, Math.PI * 2);
        ctx2d.fill();
      });
      ctx2d.shadowBlur = 0;
    } else {
      ctx2d.fillStyle = "rgba(255,255,255,0.3)";
      ctx2d.font = "13px Inter";
      ctx2d.textAlign = "center";
      ctx2d.fillText("Sinyal yok — analize başlayın", W/2, H/2 - 12);
    }
  }

  // ====== WAV indir ======
  async function exportWav() {
    if (!currentSound || currentSound.voices.length === 0) {
      alert("Önce bir analiz çalıştırın.");
      return;
    }
    const sampleRate = 44100;
    const beatSec = 60.0 / currentSound.tempo_bpm;
    const totalSec = currentSound.voices.length * beatSec * 0.45 +
                     currentSound.voices[currentSound.voices.length - 1].length_sec + 0.5;
    const offline = new OfflineAudioContext(2, Math.ceil(totalSec * sampleRate), sampleRate);
    const offMaster = offline.createGain();
    offMaster.gain.value = 0.7;
    offMaster.connect(offline.destination);

    currentSound.voices.forEach((v, i) => {
      const startTime = i * beatSec * 0.45;
      const osc = offline.createOscillator();
      osc.type = v.wave;
      osc.frequency.value = v.freq;
      const filter = offline.createBiquadFilter();
      filter.type = "lowpass"; filter.frequency.value = v.cutoff; filter.Q.value = 1.5;
      const panner = offline.createStereoPanner();
      panner.pan.value = v.pan;
      const gain = offline.createGain();
      gain.gain.setValueAtTime(0, startTime);
      gain.gain.linearRampToValueAtTime(v.amp, startTime + 0.05);
      gain.gain.linearRampToValueAtTime(v.amp * 0.7, startTime + v.length_sec * 0.4);
      gain.gain.linearRampToValueAtTime(0, startTime + v.length_sec);
      osc.connect(filter).connect(panner).connect(gain).connect(offMaster);
      osc.start(startTime);
      osc.stop(startTime + v.length_sec + 0.1);
    });

    const buffer = await offline.startRendering();
    const wav = audioBufferToWav(buffer);
    const blob = new Blob([wav], { type: "audio/wav" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url; a.download = "neurosonic_lezyon.wav";
    a.click();
    URL.revokeObjectURL(url);
  }

  function audioBufferToWav(buffer) {
    const numCh = buffer.numberOfChannels;
    const sr = buffer.sampleRate;
    const len = buffer.length * numCh * 2 + 44;
    const ab = new ArrayBuffer(len);
    const view = new DataView(ab);

    function ws(o, s) { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); }
    ws(0, "RIFF"); view.setUint32(4, len - 8, true); ws(8, "WAVE");
    ws(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
    view.setUint16(22, numCh, true); view.setUint32(24, sr, true);
    view.setUint32(28, sr * numCh * 2, true); view.setUint16(32, numCh * 2, true);
    view.setUint16(34, 16, true);
    ws(36, "data"); view.setUint32(40, len - 44, true);

    let off = 44;
    const chs = [];
    for (let c = 0; c < numCh; c++) chs.push(buffer.getChannelData(c));
    for (let i = 0; i < buffer.length; i++) {
      for (let c = 0; c < numCh; c++) {
        let s = Math.max(-1, Math.min(1, chs[c][i]));
        view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
        off += 2;
      }
    }
    return ab;
  }

  return { load, playOnce, stopAll, exportWav,
           setVolume(v) { if (masterGain) masterGain.gain.value = v; } };
})();

window.NeuroSound = NeuroSound;

// ====== Event hooks ======
document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("playBtn").addEventListener("click", () => NeuroSound.playOnce());
  document.getElementById("stopBtn").addEventListener("click", () => NeuroSound.stopAll());
  document.getElementById("downloadBtn").addEventListener("click", () => NeuroSound.exportWav());
  document.getElementById("volSlider").addEventListener("input", e => {
    NeuroSound.setVolume(parseInt(e.target.value) / 100);
  });
});
