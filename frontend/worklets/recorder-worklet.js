/**
 * Recorder AudioWorklet: forwards mono input frames to the main thread.
 *
 * The main thread owns WAV encoding and resampling; this processor only copies
 * input audio so the UI never depends on the deprecated ScriptProcessorNode.
 * Returning true keeps the processor alive for the length of the recording.
 */
class RecorderWorklet extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length > 0) {
      this.port.postMessage(input[0].slice());
    }
    return true;
  }
}

registerProcessor("recorder-worklet", RecorderWorklet);
