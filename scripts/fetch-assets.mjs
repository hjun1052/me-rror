// Downloads MediaPipe models and copies the tasks-vision WASM runtime into public/ (served locally, no CDN).
import fs from 'fs';
const models = {
  'public/models/face_landmarker.task': 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task',
  // Depth Anything V2 small (Apache-2.0), ONNX export by onnx-community; loaded by transformers.js from /models.
  'public/models/depth-anything-v2-small/config.json': 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/config.json',
  'public/models/depth-anything-v2-small/preprocessor_config.json': 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/preprocessor_config.json',
  'public/models/depth-anything-v2-small/onnx/model.onnx': 'https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx',
  'public/models/selfie_multiclass.tflite': 'https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite',
};
for (const [out, url] of Object.entries(models)) {
  if (fs.existsSync(out)) continue;
  fs.mkdirSync(out.slice(0, out.lastIndexOf('/')), { recursive: true });
  console.log('download', url);
  fs.writeFileSync(out, Buffer.from(await (await fetch(url)).arrayBuffer()));
}
fs.cpSync('node_modules/@mediapipe/tasks-vision/wasm', 'public/mediapipe/wasm', { recursive: true });
console.log('assets ok');
