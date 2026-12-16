// Dev probe: run Depth Anything V2 on a synthetic frame crop and return images for inspection.
import { pipeline, RawImage } from '@huggingface/transformers';
import { openSynthetic } from '../face/sources';

export async function probe() {
  const src = await openSynthetic();
  await new Promise(r => setTimeout(r, 1200));
  const c = document.createElement('canvas'); c.width = 512; c.height = 512;
  c.getContext('2d')!.drawImage(src.el, 1280 / 2 - 256, 720 / 2 - 300, 512, 512, 0, 0, 512, 512);
  src.stop();
  const t0 = performance.now();
  const est = await pipeline('depth-estimation', 'onnx-community/depth-anything-v2-small', { device: 'wasm', dtype: 'fp32' });
  const t1 = performance.now();
  const out = await est(RawImage.fromCanvas(c)) as unknown as { predicted_depth: { dims: number[]; data: Float32Array }; depth: RawImage };
  const t2 = performance.now();
  const { dims, data } = out.predicted_depth;
  const [h, w] = dims.slice(-2);
  const d = document.createElement('canvas'); d.width = w; d.height = h;
  const id = d.getContext('2d')!.createImageData(w, h);
  let mn = Infinity, mx = -Infinity; for (const v of data) { mn = Math.min(mn, v); mx = Math.max(mx, v); }
  for (let i = 0; i < w * h; i++) { const g = (data[i] - mn) / (mx - mn) * 255; id.data.set([g, g, g, 255], i * 4); }
  d.getContext('2d')!.putImageData(id, 0, 0);
  return { rgb: c.toDataURL(), depth: d.toDataURL(), dims: out.predicted_depth.dims, load: t1 - t0, infer: t2 - t1 };
}
