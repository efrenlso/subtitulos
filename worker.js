// Reconocimiento de voz con Whisper dentro del navegador (gratis, sin servidor)
import { pipeline, env } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1/dist/transformers.min.js';

env.allowLocalModels = false;
let asr = null;

async function load(model) {
  const progress = p => {
    if (p.status === 'progress' && p.total) self.postMessage({ type: 'progress', file: p.file, loaded: p.loaded, total: p.total });
  };
  if (self.navigator && navigator.gpu) {
    try {
      asr = await pipeline('automatic-speech-recognition', model, {
        device: 'webgpu', dtype: { encoder_model: 'fp32', decoder_model_merged: 'q4' }, progress_callback: progress,
      });
      return 'webgpu';
    } catch (e) { asr = null; }
  }
  asr = await pipeline('automatic-speech-recognition', model, { device: 'wasm', dtype: 'q8', progress_callback: progress });
  return 'wasm';
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'load') {
      const device = await load(data.model);
      // calentamiento para que la primera frase no tarde tanto
      await asr(new Float32Array(16000));
      self.postMessage({ type: 'ready', device });
    } else if (data.type === 'audio') {
      const out = await asr(data.audio);
      self.postMessage({ type: 'text', text: out.text || '', id: data.id });
    }
  } catch (e) {
    self.postMessage({ type: 'error', message: String(e && e.message || e), id: data.id });
  }
};
