/*
 * Nara-Hy Studio frontend.
 *
 * Zero-build: records 16 kHz mono WAV in the browser (AudioWorklet first,
 * ScriptProcessor fallback), streams Hy-MT3 tokens over SSE, and keeps
 * telemetry/history in local storage. All DOM text is written with
 * textContent/DOM nodes so transcripts can never inject HTML.
 */
(() => {
  "use strict";

  const TARGET_RATE = 16000;
  const MIN_RECORDING_SECONDS = 0.25;
  const MAX_HISTORY = 20;
  const MAX_TEXT_CHARS = 8000;
  const HISTORY_KEY = "nara_hy_history_v1";
  const PREFS_KEY = "nara_hy_prefs_v1";

  const el = (id) => document.getElementById(id);

  const micBtn = el("mic-btn");
  const micLabel = el("mic-label");
  const recTimer = el("rec-timer");
  const waveformCanvas = el("waveform");
  const ctx2d = waveformCanvas.getContext("2d");
  const waveformWrap = el("waveform-wrap");
  const playbackCanvas = el("playback-waveform");
  const playbackCtx = playbackCanvas.getContext("2d");
  const sourceText = el("source-text");
  const targetText = el("target-text");
  const targetLang = el("target-lang");
  const voiceSelect = el("voice-select");
  const autoChain = el("auto-chain");
  const statusRow = el("status-bar").closest(".status-bar");
  const statusBar = el("status-bar");
  const ttsPlayer = el("tts-player");
  const audioOut = el("audio-out");
  const downloadWav = el("download-wav");

  const translateBtn = el("translate-btn");
  const saveSourceEditBtn = el("save-source-edit");
  const saveTargetEditBtn = el("save-target-edit");
  const speakBtn = el("speak-btn");
  const copyBtn = el("copy-btn");
  const stopBtn = el("stop-btn");
  const browseBtn = el("browse-btn");
  const fileInput = el("file-input");
  const fileHint = el("file-hint");
  const dropzone = el("dropzone");
  const telemetryBar = el("telemetry-bar");
  const badge = el("mt-badge");
  const historyList = el("history-list");
  const historyEmpty = el("history-empty");
  const toast = el("toast");
  const replayBtn = el("replay-rec-btn");

  let audioCtx = null;
  let mediaStream = null;
  let captureNode = null;
  let muteNode = null;
  let workletNode = null;
  let recordedChunks = [];
  // Rolling window of recent samples drawn as the live waveform. The
  // AudioWorklet sends 128-sample frames, which are far too small to render
  // across the full canvas on their own.
  let liveChunks = [];
  let liveChunkSamples = 0;
  let liveSampleRate = TARGET_RATE;
  let liveDrawQueued = false;
  const LIVE_WINDOW_SECONDS = 2.5;
  let isRecording = false;
  let timerInterval = null;
  let recSeconds = 0;
  let busy = false;
  let activeController = null;
  let toastTimer = null;
  let playbackPeaks = [];
  let playbackFrame = null;
  let playbackDecodeToken = 0;
  // Last staged recording URL (from the ASR response), used for replay.
  let recordingUrl = null;

  // ---------------------------------------------------------------- status

  function setStatus(message, kind = "") {
    statusBar.textContent = message;
    statusRow.classList.toggle("error", kind === "error");
    statusRow.classList.toggle("ok", kind === "ok");
  }

  function showToast(message, kind = "error") {
    const limit = 240;
    toast.textContent =
      message.length > limit ? `${message.slice(0, limit).trimEnd()}…` : message;
    toast.className = `toast ${kind}`;
    toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toast.hidden = true;
    }, 6000);
  }

  function syncControls() {
    translateBtn.disabled = busy;
    saveSourceEditBtn.disabled = busy;
    saveTargetEditBtn.disabled = busy;
    speakBtn.disabled = busy;
    copyBtn.disabled = busy;
    browseBtn.disabled = busy;
    fileInput.disabled = busy;
    micBtn.disabled = busy && !isRecording;
    stopBtn.disabled = !busy && !isRecording;
    dropzone.classList.toggle("busy", busy);
    micBtn.setAttribute("aria-pressed", isRecording ? "true" : "false");
    micBtn.setAttribute("aria-label", isRecording ? "Stop recording" : "Start recording");
  }

  function setBusy(value) {
    busy = value;
    syncControls();
  }

  function describeError(error, fallback = "Request failed.") {
    if (isAbortError(error)) return "Stopped.";
    if (error instanceof Error && error.message) return error.message;
    return fallback;
  }

  function isAbortError(error) {
    return Boolean(error) && (error.name === "AbortError" || error.code === 20);
  }

  async function httpError(response) {
    let detail = `HTTP ${response.status}`;
    try {
      const payload = await response.json();
      if (payload && payload.detail) {
        detail =
          typeof payload.detail === "string"
            ? payload.detail
            : JSON.stringify(payload.detail);
      }
    } catch {
      /* keep HTTP status text */
    }
    const error = new Error(detail);
    error.status = response.status;
    return error;
  }

  function abortActiveJob() {
    if (activeController) {
      activeController.abort();
    }
  }

  async function runJob(job) {
    if (busy) {
      setStatus("Please wait for the current job to finish.");
      return;
    }

    setBusy(true);
    const controller = new AbortController();
    activeController = controller;
    try {
      await job(controller.signal);
    } catch (error) {
      if (isAbortError(error)) {
        setStatus("Stopped.");
      } else {
        const message = describeError(error);
        setStatus(message, "error");
        showToast(message, "error");
      }
    } finally {
      if (activeController === controller) {
        activeController = null;
      }
      setBusy(false);
    }
  }

  async function postJSON(url, body, signal) {
    const response = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    if (!response.ok) throw await httpError(response);
    return response.json();
  }

  async function readSSE(response, onEvent) {
    if (!response.body) {
      throw new Error("This browser does not support streaming responses.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        buffer = buffer.replace(/\r\n/g, "\n");

        let boundary = buffer.indexOf("\n\n");
        while (boundary !== -1) {
          const block = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          boundary = buffer.indexOf("\n\n");

          const payload = block
            .split("\n")
            .filter((line) => line.startsWith("data:"))
            .map((line) => line.slice(5).trimStart())
            .join("\n");
          if (!payload) continue;

          let event;
          try {
            event = JSON.parse(payload);
          } catch {
            continue;
          }
          if (onEvent(event) === false) return;
        }
      }
    } finally {
      try {
        reader.releaseLock();
      } catch {
        /* already released */
      }
    }
  }

  // ------------------------------------------------------------- WAV audio

  function resampleToTarget(samples, inputRate, outputRate = TARGET_RATE) {
    if (inputRate === outputRate || !samples.length) return samples;

    const ratio = inputRate / outputRate;
    const length = Math.max(1, Math.round(samples.length / ratio));
    const output = new Float32Array(length);

    if (ratio > 1) {
      // Windowed averaging acts as a crude low-pass filter before decimation.
      for (let i = 0; i < length; i += 1) {
        const start = Math.floor(i * ratio);
        const end = Math.min(
          samples.length,
          Math.max(start + 1, Math.floor((i + 1) * ratio)),
        );
        let sum = 0;
        for (let j = start; j < end; j += 1) sum += samples[j];
        output[i] = sum / (end - start);
      }
      return output;
    }

    for (let i = 0; i < length; i += 1) {
      const position = i * ratio;
      const index = Math.floor(position);
      const nextIndex = Math.min(samples.length - 1, index + 1);
      const fraction = position - index;
      output[i] = samples[index] * (1 - fraction) + samples[nextIndex] * fraction;
    }
    return output;
  }

  function mergeChunks(chunks) {
    const total = chunks.reduce((sum, chunk) => sum + chunk.length, 0);
    const merged = new Float32Array(total);
    let offset = 0;
    for (const chunk of chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    return merged;
  }

  function encodeWav16k(samples) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    const writeString = (offset, text) => {
      for (let i = 0; i < text.length; i += 1) {
        view.setUint8(offset + i, text.charCodeAt(i));
      }
    };

    writeString(0, "RIFF");
    view.setUint32(4, 36 + samples.length * 2, true);
    writeString(8, "WAVE");
    writeString(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // mono
    view.setUint32(24, TARGET_RATE, true);
    view.setUint32(28, TARGET_RATE * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(36, "data");
    view.setUint32(40, samples.length * 2, true);

    let offset = 44;
    for (let i = 0; i < samples.length; i += 1, offset += 2) {
      const sample = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7fff, true);
    }
    return new Blob([view], { type: "audio/wav" });
  }

  function cssColor(name, fallback) {
    const value = getComputedStyle(document.documentElement)
      .getPropertyValue(name)
      .trim();
    return value || fallback;
  }

  function drawWaveform(data) {
    const width = waveformCanvas.width;
    const height = waveformCanvas.height;
    const middle = height / 2;
    ctx2d.clearRect(0, 0, width, height);

    ctx2d.strokeStyle = "rgba(128, 140, 160, 0.28)";
    ctx2d.lineWidth = 1;
    ctx2d.beginPath();
    ctx2d.moveTo(0, middle);
    ctx2d.lineTo(width, middle);
    ctx2d.stroke();

    if (!data || data.length === 0) return;

    ctx2d.strokeStyle = isRecording
      ? cssColor("--danger", "#ef4444")
      : cssColor("--accent", "#3b82f6");
    ctx2d.lineWidth = 1.8;
    ctx2d.beginPath();

    const step = Math.max(1, Math.floor(data.length / width));
    for (let x = 0; x < width; x += 1) {
      const start = x * step;
      const end = Math.min(data.length, start + step);
      let min = 1;
      let max = -1;
      for (let i = start; i < end; i += 1) {
        const value = data[i];
        if (value < min) min = value;
        if (value > max) max = value;
      }
      if (start >= data.length) break;
      ctx2d.moveTo(x + 0.5, middle - max * middle * 0.9);
      ctx2d.lineTo(x + 0.5, middle - min * middle * 0.9);
    }
    ctx2d.stroke();
  }

  // Flatten the most recent LIVE_WINDOW_SECONDS of audio and render it across
  // the full canvas width, so the waveform scrolls smoothly while recording
  // regardless of how small each incoming frame is.
  function drawLiveWaveform() {
    const maxSamples = Math.max(1, Math.floor(liveSampleRate * LIVE_WINDOW_SECONDS));
    const parts = [];
    let total = 0;
    for (let i = liveChunks.length - 1; i >= 0 && total < maxSamples; i -= 1) {
      const chunk = liveChunks[i];
      const take = Math.min(chunk.length, maxSamples - total);
      parts.push(take === chunk.length ? chunk : chunk.subarray(chunk.length - take));
      total += take;
    }
    parts.reverse();
    const data = new Float32Array(total);
    let offset = 0;
    for (const part of parts) {
      data.set(part, offset);
      offset += part.length;
    }
    drawWaveform(data);
  }

  function resetLiveWaveform(sampleRate) {
    if (sampleRate) liveSampleRate = sampleRate;
    liveChunks = [];
    liveChunkSamples = 0;
  }

  function pushLiveFrame(frame) {
    liveChunks.push(frame);
    liveChunkSamples += frame.length;
    const maxSamples = Math.max(1, Math.floor(liveSampleRate * LIVE_WINDOW_SECONDS));
    while (liveChunkSamples > maxSamples && liveChunks.length > 1) {
      liveChunkSamples -= liveChunks[0].length;
      liveChunks.shift();
    }
    waveformWrap.classList.add("has-audio");
    if (!liveDrawQueued) {
      liveDrawQueued = true;
      requestAnimationFrame(() => {
        liveDrawQueued = false;
        drawLiveWaveform();
      });
    }
  }

  // A decorative resting waveform so the capture area never looks empty
  // before the first recording.
  function drawIdleWaveform() {
    const width = waveformCanvas.width;
    const height = waveformCanvas.height;
    const middle = height / 2;
    ctx2d.clearRect(0, 0, width, height);

    ctx2d.strokeStyle = "rgba(128, 140, 160, 0.28)";
    ctx2d.lineWidth = 1;
    ctx2d.beginPath();
    ctx2d.moveTo(0, middle);
    ctx2d.lineTo(width, middle);
    ctx2d.stroke();

    const bars = 64;
    const slot = width / bars;
    let seed = 20261212;
    const random = () => {
      seed = (seed * 1103515245 + 12345) % 2147483648;
      return seed / 2147483648;
    };

    ctx2d.fillStyle = cssColor("--accent", "#3b82f6");
    ctx2d.globalAlpha = 0.25;
    for (let i = 0; i < bars; i += 1) {
      const t = i / (bars - 1);
      const envelope = 0.18 + 0.82 * Math.sin(Math.PI * t) ** 1.5;
      const amplitude = (0.08 + 0.62 * random()) * envelope;
      const barHeight = Math.max(2, amplitude * (height - 10));
      const x = i * slot + slot * 0.2;
      const barWidth = Math.max(1.5, slot * 0.55);
      ctx2d.fillRect(x, middle - barHeight / 2, barWidth, barHeight);
    }
    ctx2d.globalAlpha = 1;
  }

  // ---------------------------------------------------- playback waveform

  function currentPlaybackProgress() {
    const duration = audioOut.duration;
    if (!Number.isFinite(duration) || duration <= 0) return 0;
    return Math.min(1, (audioOut.currentTime || 0) / duration);
  }

  function drawPlaybackWaveform(progress = 0) {
    const width = playbackCanvas.width;
    const height = playbackCanvas.height;
    const middle = height / 2;
    playbackCtx.clearRect(0, 0, width, height);

    playbackCtx.strokeStyle = "rgba(128, 140, 160, 0.25)";
    playbackCtx.lineWidth = 1;
    playbackCtx.beginPath();
    playbackCtx.moveTo(0, middle);
    playbackCtx.lineTo(width, middle);
    playbackCtx.stroke();

    if (!playbackPeaks.length) {
      playbackCtx.fillStyle = cssColor("--muted", "#8ea0bd");
      playbackCtx.globalAlpha = 0.7;
      playbackCtx.font = "12px system-ui, sans-serif";
      playbackCtx.textAlign = "center";
      playbackCtx.textBaseline = "middle";
      playbackCtx.fillText(
        "Playback waveform appears after speech is generated",
        width / 2,
        middle,
      );
      playbackCtx.globalAlpha = 1;
      return;
    }

    const bars = playbackPeaks.length;
    const slot = width / bars;
    const playedX = Math.max(0, Math.min(1, progress)) * width;
    const accent = cssColor("--accent", "#3b82f6");
    const muted = cssColor("--muted", "#8ea0bd");

    for (let i = 0; i < bars; i += 1) {
      const x = i * slot + slot * 0.15;
      const barWidth = Math.max(1, slot * 0.7);
      const barHeight = Math.max(2, playbackPeaks[i] * (height - 8));
      const isPlayed = x + barWidth / 2 <= playedX;
      playbackCtx.fillStyle = isPlayed ? accent : muted;
      playbackCtx.globalAlpha = isPlayed ? 0.95 : 0.35;
      playbackCtx.fillRect(x, middle - barHeight / 2, barWidth, barHeight);
    }
    playbackCtx.globalAlpha = 1;

    playbackCtx.strokeStyle = accent;
    playbackCtx.lineWidth = 1.5;
    playbackCtx.beginPath();
    playbackCtx.moveTo(playedX, 2);
    playbackCtx.lineTo(playedX, height - 2);
    playbackCtx.stroke();
  }

  async function loadPlaybackWaveform(url) {
    const token = (playbackDecodeToken += 1);
    try {
      const response = await fetch(url, { cache: "no-store" });
      if (!response.ok) throw new Error("waveform fetch failed");
      const raw = await response.arrayBuffer();
      const Context = window.AudioContext || window.webkitAudioContext;
      if (!Context) throw new Error("audio decoding unavailable");
      const decoder = new Context();
      const decoded = await decoder.decodeAudioData(raw.slice(0));
      await decoder.close();
      if (token !== playbackDecodeToken) return;

      const channel = decoded.getChannelData(0);
      const bars = 96;
      const block = Math.max(1, Math.floor(channel.length / bars));
      const peaks = [];
      for (let i = 0; i < bars; i += 1) {
        const start = i * block;
        const end = Math.min(channel.length, start + block);
        let peak = 0;
        for (let j = start; j < end; j += 1) {
          const value = Math.abs(channel[j]);
          if (value > peak) peak = value;
        }
        peaks.push(peak);
      }
      const max = Math.max(1e-6, ...peaks);
      playbackPeaks = peaks.map((peak) => Math.min(1, peak / max));
    } catch {
      if (token === playbackDecodeToken) playbackPeaks = [];
    }
    drawPlaybackWaveform(currentPlaybackProgress());
  }

  function resetPlaybackWaveform() {
    playbackDecodeToken += 1;
    playbackPeaks = [];
    drawPlaybackWaveform(0);
  }

  function animatePlaybackWaveform() {
    if (playbackFrame) cancelAnimationFrame(playbackFrame);
    const step = () => {
      drawPlaybackWaveform(currentPlaybackProgress());
      playbackFrame = audioOut.paused || audioOut.ended
        ? null
        : requestAnimationFrame(step);
    };
    step();
  }

  audioOut.addEventListener("play", animatePlaybackWaveform);
  audioOut.addEventListener("pause", () => {
    drawPlaybackWaveform(currentPlaybackProgress());
  });
  audioOut.addEventListener("seeked", () => {
    drawPlaybackWaveform(currentPlaybackProgress());
  });
  audioOut.addEventListener("loadedmetadata", () => {
    drawPlaybackWaveform(currentPlaybackProgress());
  });
  audioOut.addEventListener("ended", () => {
    drawPlaybackWaveform(1);
  });

  // ------------------------------------------------------------- recorder

  function formatTimer(seconds) {
    const mm = String(Math.floor(seconds / 60)).padStart(2, "0");
    const ss = String(seconds % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  function releaseCapture() {
    try {
      captureNode?.disconnect();
    } catch {
      /* already disconnected */
    }
    try {
      muteNode?.disconnect();
    } catch {
      /* already disconnected */
    }
    try {
      mediaStream?.getTracks().forEach((track) => track.stop());
    } catch {
      /* stream already closed */
    }
    captureNode = null;
    muteNode = null;
    workletNode = null;
    mediaStream = null;
  }

  // Some embedded browsers hang in addModule instead of rejecting; time-box
  // the load so recording can fall back to ScriptProcessor instead of
  // stalling forever before the first frame.
  let workletLoadFailed = false;

  async function attachWorklet(source) {
    if (workletLoadFailed) return null;
    if (!audioCtx.audioWorklet?.addModule || typeof AudioWorkletNode !== "function") {
      return null;
    }
    try {
      const loadModule = audioCtx.audioWorklet.addModule(
        "/static/worklets/recorder-worklet.js",
      );
      const timeout = new Promise((_, reject) => {
        setTimeout(() => reject(new Error("AudioWorklet load timed out")), 3000);
      });
      await Promise.race([loadModule, timeout]);
    } catch (error) {
      workletLoadFailed = true;
      throw error;
    }
    const node = new AudioWorkletNode(audioCtx, "recorder-worklet");
    node.port.onmessage = (event) => {
      if (!isRecording) return;
      const frame = event.data;
      if (!(frame instanceof Float32Array) || frame.length === 0) return;
      const copy = new Float32Array(frame);
      recordedChunks.push(copy);
      pushLiveFrame(copy);
    };
    source.connect(node);
    return node;
  }

  function attachScriptProcessor(source) {
    const node = audioCtx.createScriptProcessor(4096, 1, 1);
    node.onaudioprocess = (event) => {
      if (!isRecording) return;
      const frame = event.inputBuffer.getChannelData(0);
      const copy = new Float32Array(frame);
      recordedChunks.push(copy);
      pushLiveFrame(copy);
    };
    source.connect(node);
    return node;
  }

  async function startRecording() {
    if (isRecording || busy) return;

    if (!navigator.mediaDevices?.getUserMedia) {
      const message = "Microphone capture is not supported in this browser.";
      setStatus(message, "error");
      showToast(message, "error");
      return;
    }

    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: 1,
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
    } catch (error) {
      const message =
        error.name === "NotAllowedError"
          ? "Microphone permission was denied. Allow access in the browser and try again."
          : error.name === "NotFoundError"
            ? "No microphone was found. Connect one or upload an audio file instead."
            : `Could not open the microphone: ${error.message}`;
      setStatus(message, "error");
      showToast(message, "error");
      return;
    }

    try {
      const Context = window.AudioContext || window.webkitAudioContext;
      if (!Context) throw new Error("Web Audio is not available in this browser.");

      audioCtx = new Context();
      await audioCtx.resume();

      const source = audioCtx.createMediaStreamSource(mediaStream);
      recordedChunks = [];
      resetLiveWaveform(audioCtx.sampleRate);
      waveformWrap.classList.remove("has-audio");
      muteNode = audioCtx.createGain();
      muteNode.gain.value = 0;
      muteNode.connect(audioCtx.destination);

      let node = null;
      try {
        node = await attachWorklet(source);
      } catch (error) {
        console.warn("AudioWorklet unavailable; falling back to ScriptProcessor.", error);
      }
      if (!node) node = attachScriptProcessor(source);

      workletNode = node;
      captureNode = node;
      node.connect(muteNode);

      isRecording = true;
      recSeconds = 0;
      waveformWrap.classList.add("is-recording");
      recTimer.textContent = "00:00";
      timerInterval = setInterval(() => {
        recSeconds += 1;
        recTimer.textContent = formatTimer(recSeconds);
      }, 1000);

      micBtn.classList.add("recording");
      micLabel.textContent = "Stop Recording";
      setStatus("Listening… Speak in Burmese or English.");
      syncControls();
    } catch (error) {
      releaseCapture();
      if (audioCtx) {
        try {
          await audioCtx.close();
        } catch {
          /* ignore */
        }
      }
      audioCtx = null;
      isRecording = false;
      waveformWrap.classList.remove("is-recording");
      micBtn.classList.remove("recording");
      micLabel.textContent = "Click to Speak";
      syncControls();
      const message = `Recorder error: ${error.message}`;
      setStatus(message, "error");
      showToast(message, "error");
    }
  }

  async function stopRecording() {
    if (!isRecording) return;

    isRecording = false;
    clearInterval(timerInterval);
    timerInterval = null;
    waveformWrap.classList.remove("is-recording");
    micBtn.classList.remove("recording");
    micLabel.textContent = "Click to Speak";
    recTimer.textContent = "00:00";
    syncControls();

    const chunks = recordedChunks;
    recordedChunks = [];
    const sampleRate = audioCtx?.sampleRate || TARGET_RATE;
    const context = audioCtx;
    audioCtx = null;

    releaseCapture();
    if (context) {
      try {
        await context.close();
      } catch {
        /* ignore */
      }
    }

    const merged = mergeChunks(chunks);
    const seconds = merged.length / sampleRate;
    if (seconds < MIN_RECORDING_SECONDS) {
      waveformWrap.classList.remove("has-audio");
      resetLiveWaveform();
      drawIdleWaveform();
      const message = "Recording is too short. Hold the mic button a little longer.";
      setStatus(message, "error");
      showToast(message, "error");
      return;
    }

    const resampled = resampleToTarget(merged, sampleRate);
    const blob = encodeWav16k(resampled);
    processAudioBlob(blob, "mic_16k.wav");
  }

  micBtn.addEventListener("click", () => {
    if (isRecording) {
      stopRecording();
    } else {
      startRecording();
    }
  });

  // -------------------------------------------------------------- pipeline

  async function processAudioBlob(blob, filename) {
    if (busy) {
      setStatus("Please wait for the current job to finish.");
      return;
    }

    fileHint.textContent = filename || "";
    await runJob(async (signal) => {
      setStatus(`1/3 Transcribing ${filename} with Nara SAR (CPU)…`);
      const form = new FormData();
      form.append("file", blob, filename || "recording.wav");
      // Keep the recording + transcript as future SAR training data.
      form.append("stage", "1");

      const response = await fetch("/api/asr", {
        method: "POST",
        body: form,
        signal,
      });
      if (!response.ok) throw await httpError(response);

      const data = await response.json();
      const transcript = (data.transcript || "").trim();
      // A staged recording (stage=1) is served from /api/audio/recordings/<name>
      // so the user can replay the recorded voice later.
      if (typeof data.recording_filename === "string" && data.recording_filename) {
        recordingUrl = `/api/audio/recordings/${data.recording_filename}`;
        replayBtn.disabled = false;
        replayBtn.textContent = "🔁 Replay recording";
      }
      sourceText.value = transcript;
      targetText.value = "";
      ttsPlayer.hidden = true;
      audioOut.pause();
      resetPlaybackWaveform();

      if (!transcript) {
        setStatus("No speech detected.");
        return;
      }

      const duration =
        typeof data.duration_seconds === "number"
          ? ` (${data.duration_seconds.toFixed(1)}s)`
          : "";
      setStatus(`Transcription complete${duration}.`);

      if (autoChain.checked) {
        await translateText(transcript, signal, true);
      } else {
        setStatus("Transcription complete. Click 'Translate →' when ready.");
      }
    });
  }

  async function translateText(textOverride, signal, triggerTTS = false) {
    const text = (textOverride ?? sourceText.value).trim();
    if (!text) {
      setStatus("Type or record something to translate first.");
      return;
    }
    if (text.length > MAX_TEXT_CHARS) {
      throw new Error(`Text is too long (${text.length} chars); the limit is ${MAX_TEXT_CHARS}.`);
    }

    targetText.value = "";
    ttsPlayer.hidden = true;
    audioOut.pause();
    resetPlaybackWaveform();
    setStatus(`2/3 Translating to ${targetLang.value} via Hy-MT3-7B…`);

    const response = await fetch("/api/translate/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text, target_lang: targetLang.value }),
      signal,
    });
    if (!response.ok) throw await httpError(response);

    const contentType = response.headers.get("content-type") || "";
    if (!contentType.includes("text/event-stream")) {
      throw new Error("The server returned an unexpected response for translation.");
    }

    let streamError = null;
    await readSSE(response, (event) => {
      if (event.error) {
        streamError = String(event.error);
        return false;
      }
      if (typeof event.token === "string" && event.token) {
        targetText.value += event.token;
        targetText.scrollTop = targetText.scrollHeight;
      }
      return true;
    });

    if (streamError) throw new Error(streamError);
    targetText.value = targetText.value.trim();
    if (!targetText.value) throw new Error("Translation returned no text.");

    saveHistory(text, targetText.value, targetLang.value);
    setStatus("Translation complete.");

    if (triggerTTS) {
      await synthesize(targetText.value, signal);
    }
  }

  async function synthesize(text, signal) {
    const content = text.trim();
    if (!content) {
      setStatus("There is no translation to speak yet.");
      return;
    }

    const selected = voiceSelect.value;
    const engine = selected === "howard-gpu" ? "howard-gpu" : "nara-mini";
    const voice = engine === "nara-mini" ? selected : "shoon";

    setStatus(`3/3 Synthesizing speech (${selected})…`);
    const data = await postJSON(
      "/api/tts",
      { text: content, voice, engine, stage: true },
      signal,
    );

    ttsPlayer.hidden = false;
    audioOut.src = data.audio_url;
    downloadWav.href = data.audio_url;
    downloadWav.setAttribute("download", `nara-hy-${data.engine}-${data.voice}.wav`);
    resetPlaybackWaveform();
    loadPlaybackWaveform(data.audio_url);

    try {
      await audioOut.play();
    } catch {
      /* browsers may require a fresh click; controls remain available */
    }

    const duration =
      typeof data.duration_seconds === "number"
        ? ` · ${data.duration_seconds.toFixed(1)}s`
        : "";
    setStatus(`Done · ${data.engine === "howard-gpu" ? "Howard" : "Nara Mini"} · ${data.voice}${duration}`, "ok");
  }

  translateBtn.addEventListener("click", () => {
    runJob((signal) => translateText(undefined, signal, false));
  });

  speakBtn.addEventListener("click", () => {
    runJob((signal) => synthesize(targetText.value, signal));
  });

  // Replay the last staged recorded voice (mic capture or upload) via the
  // /api/audio/recordings/<name> endpoint. Reuses the existing playback
  // audio element + waveform canvas so replay feels like TTS playback.
  replayBtn.addEventListener("click", () => {
    if (!recordingUrl) {
      const message = "No recording to replay yet. Record or upload audio first.";
      setStatus(message, "error");
      showToast(message, "error");
      return;
    }
    ttsPlayer.hidden = true;
    audioOut.src = recordingUrl;
    resetPlaybackWaveform();
    loadPlaybackWaveform(recordingUrl);
    runJob(async () => {
      try {
        await audioOut.play();
      } catch {
        /* browsers may require a fresh click; controls remain available */
      }
      const duration =
        typeof audioOut.duration === "number" && audioOut.duration > 0
          ? ` · ${audioOut.duration.toFixed(1)}s`
          : "";
      setStatus(`Playing recording${duration}.`, "ok");
    });
  });

  // Save the currently edited source/translation pair as future Myanmar
  // training data. Edits are staged (deduplicated) under data/staging/ and
  // reviewed by scripts/prep_myanmar_data.py before any training use.
  async function saveTrainingPair() {
    const source = sourceText.value.trim();
    const target = targetText.value.trim();
    if (!source || !target) {
      const message =
        "Enter both a source transcript and a translation before saving an edit.";
      setStatus(message, "error");
      showToast(message, "error");
      return;
    }
    try {
      const data = await postJSON("/api/training/stage-edit", {
        source,
        target,
        task: "sts",
      });
      const message = `Saved edit to training staging data (${data.records} pairs staged).`;
      setStatus(message, "ok");
      showToast("Edit saved for future Myanmar training.", "ok");
    } catch (error) {
      const message = `Could not save edit: ${describeError(error)}`;
      setStatus(message, "error");
      showToast(message, "error");
    }
  }

  saveSourceEditBtn.addEventListener("click", saveTrainingPair);
  saveTargetEditBtn.addEventListener("click", saveTrainingPair);

  copyBtn.addEventListener("click", async () => {
    const text = targetText.value.trim();
    if (!text) {
      setStatus("Nothing to copy yet.");
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      setStatus("Copied translation to clipboard.", "ok");
      showToast("Translation copied.", "ok");
    } catch {
      targetText.focus();
      targetText.select();
      setStatus("Press Ctrl+C to copy the selected translation.");
    }
  });

  stopBtn.addEventListener("click", () => {
    if (isRecording) {
      stopRecording();
      return;
    }
    if (activeController) {
      setStatus("Stopping…");
      abortActiveJob();
    }
  });

  targetLang.addEventListener("change", savePrefs);
  voiceSelect.addEventListener("change", savePrefs);
  autoChain.addEventListener("change", savePrefs);
  sourceText.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
      event.preventDefault();
      translateBtn.click();
    }
  });

  el("swap-dir-btn").addEventListener("click", () => {
    targetLang.value = targetLang.value === "English" ? "Burmese" : "English";
    savePrefs();
  });

  // --------------------------------------------------------------- upload

  browseBtn.addEventListener("click", () => fileInput.click());

  fileInput.addEventListener("change", () => {
    const file = fileInput.files?.[0];
    fileInput.value = "";
    if (file) processAudioBlob(file, file.name);
  });

  ["dragenter", "dragover"].forEach((name) => {
    dropzone.addEventListener(name, (event) => {
      event.preventDefault();
      if (!busy) dropzone.classList.add("dragover");
    });
  });
  ["dragleave", "dragend"].forEach((name) => {
    dropzone.addEventListener(name, () => dropzone.classList.remove("dragover"));
  });
  dropzone.addEventListener("drop", (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragover");
    const file = event.dataTransfer?.files?.[0];
    if (file && !busy) processAudioBlob(file, file.name);
  });
  window.addEventListener("dragover", (event) => event.preventDefault());
  window.addEventListener("drop", (event) => event.preventDefault());

  // ------------------------------------------------------------ telemetry

  function backendLabel(value) {
    if (!value || value === "unavailable") return "Not installed";
    if (value.startsWith("gguf")) return "GGUF";
    if (value.startsWith("transformers")) return "NF4";
    return value;
  }

  async function refreshTelemetry() {
    try {
      const response = await fetch("/api/system/status", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const status = await response.json();

      telemetryBar.classList.remove("offline");
      const gpu = status.gpu || {};
      const vramPct = gpu.vram_total_gb
        ? Math.min(100, (gpu.vram_used_gb / gpu.vram_total_gb) * 100)
        : 0;
      const ramPct = status.ram_total_gb
        ? Math.min(100, (status.ram_used_gb / status.ram_total_gb) * 100)
        : 0;

      el("vram-fill").style.width = `${vramPct}%`;
      el("vram-val").textContent = gpu.available
        ? `${gpu.vram_used_gb} / ${gpu.vram_total_gb} GB`
        : "No CUDA";
      el("ram-fill").style.width = `${ramPct}%`;
      el("ram-val").textContent = `${status.ram_used_gb} / ${status.ram_total_gb} GB`;

      const models = status.models || {};
      let label = "Hy-MT3: Standby";
      let className = "badge";
      if (models.mt_loaded) {
        label = `Hy-MT3: ${backendLabel(models.mt_backend)}`;
        className += " ready";
      } else if (models.mt_backend === "unavailable") {
        label = "Hy-MT3: Not installed";
        className += " error";
      }
      badge.textContent = label;
      badge.className = className;

      if (models.tts_nara_ready === false && models.mt_backend === "unavailable") {
        el("mt-engine-tag").textContent = "Models not installed";
      } else if (models.mt_loaded) {
        el("mt-engine-tag").textContent = "Hy-MT3 · Loaded";
      } else {
        el("mt-engine-tag").textContent = "Hy-MT3-7B · GPU";
      }
    } catch {
      telemetryBar.classList.add("offline");
      badge.textContent = "Backend offline";
      badge.className = "badge error";
    }
  }

  el("unload-gpu-btn").addEventListener("click", async () => {
    const button = el("unload-gpu-btn");
    button.disabled = true;
    try {
      const response = await fetch("/api/system/unload-gpu", { method: "POST" });
      if (!response.ok) throw await httpError(response);
      const data = await response.json();
      const freed =
        typeof data.freed_gb === "number" && data.freed_gb > 0
          ? ` (${data.freed_gb.toFixed(2)} GB)`
          : "";
      setStatus(`GPU memory freed${freed}.`, "ok");
      showToast("GPU memory unloaded.", "ok");
      refreshTelemetry();
    } catch (error) {
      const message = describeError(error, "Could not unload GPU memory.");
      setStatus(message, "error");
      showToast(message, "error");
    } finally {
      button.disabled = false;
    }
  });

  // -------------------------------------------------------------- history

  function loadHistory() {
    try {
      const raw = JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
      if (!Array.isArray(raw)) return [];
      return raw.filter(
        (item) =>
          item &&
          typeof item.src === "string" &&
          typeof item.tgt === "string" &&
          typeof item.lang === "string",
      );
    } catch {
      return [];
    }
  }

  function saveHistory(src, tgt, lang) {
    const items = loadHistory();
    items.unshift({ src, tgt, lang, at: Date.now() });
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(items.slice(0, MAX_HISTORY)));
    } catch {
      /* storage may be full or disabled */
    }
    renderHistory();
  }

  function renderHistory() {
    const items = loadHistory();
    historyList.replaceChildren();
    historyEmpty.hidden = items.length > 0;

    for (const item of items) {
      const node = document.createElement("button");
      node.type = "button";
      node.className = "history-item";

      const meta = document.createElement("div");
      meta.className = "history-meta";
      const when = new Date(item.at);
      const stamp = Number.isNaN(when.getTime()) ? "" : `${when.toLocaleString()} · `;
      meta.textContent = `${stamp}→ ${item.lang}`;

      const src = document.createElement("div");
      src.className = "history-src";
      src.textContent = item.src;

      const tgt = document.createElement("div");
      tgt.className = "history-tgt";
      tgt.textContent = item.tgt;

      node.append(meta, src, tgt);
      node.addEventListener("click", () => {
        sourceText.value = item.src;
        targetText.value = item.tgt;
        targetLang.value = item.lang;
        savePrefs();
        setStatus("Restored a saved session.");
        sourceText.focus();
      });
      historyList.append(node);
    }
  }

  el("clear-history-btn").addEventListener("click", () => {
    localStorage.removeItem(HISTORY_KEY);
    renderHistory();
    setStatus("Session history cleared.");
  });

  // ---------------------------------------------------------------- prefs

  function loadPrefs() {
    try {
      const prefs = JSON.parse(localStorage.getItem(PREFS_KEY) || "{}");
      if (prefs.targetLang && [...targetLang.options].some((o) => o.value === prefs.targetLang)) {
        targetLang.value = prefs.targetLang;
      }
      if (prefs.voice && [...voiceSelect.options].some((o) => o.value === prefs.voice)) {
        voiceSelect.value = prefs.voice;
      }
      if (typeof prefs.autoChain === "boolean") {
        autoChain.checked = prefs.autoChain;
      }
    } catch {
      /* ignore malformed prefs */
    }
  }

  function savePrefs() {
    try {
      localStorage.setItem(
        PREFS_KEY,
        JSON.stringify({
          targetLang: targetLang.value,
          voice: voiceSelect.value,
          autoChain: autoChain.checked,
        }),
      );
    } catch {
      /* storage may be disabled */
    }
  }

  // ----------------------------------------------------------------- init

  loadPrefs();
  renderHistory();
  drawIdleWaveform();
  drawPlaybackWaveform(0);
  syncControls();
  refreshTelemetry();
  setInterval(refreshTelemetry, 3500);

  window.addEventListener("beforeunload", () => {
    releaseCapture();
    abortActiveJob();
  });
})();
