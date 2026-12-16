// MediaPipe Face Landmarker + selfie multiclass segmenter, loaded from local files.
import { FaceLandmarker, FilesetResolver, ImageSegmenter } from '@mediapipe/tasks-vision';

export interface FaceFrame {
  time: number;
  /** 478 * xyz, normalized image coords (x,y in [0,1], z relative depth in x-units). Unmirrored. */
  lm: Float32Array;
  blend: Record<string, number>;
  /** Head pose in degrees. yaw > 0: person turned to THEIR left. pitch > 0: looking up. */
  yaw: number; pitch: number; roll: number;
  w: number; h: number;
}

let vision: Awaited<ReturnType<typeof FilesetResolver.forVisionTasks>> | null = null;
async function fileset() {
  return (vision ??= await FilesetResolver.forVisionTasks('/mediapipe/wasm'));
}

export async function createTracker() {
  const opts = (delegate: 'GPU' | 'CPU') => ({
    baseOptions: { modelAssetPath: '/models/face_landmarker.task', delegate },
    runningMode: 'VIDEO' as const,
    numFaces: 1,
    outputFaceBlendshapes: true,
    outputFacialTransformationMatrixes: true,
    minFaceDetectionConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });
  let lm: FaceLandmarker;
  try { lm = await FaceLandmarker.createFromOptions(await fileset(), opts('GPU')); }
  catch { lm = await FaceLandmarker.createFromOptions(await fileset(), opts('CPU')); }
  let lastTs = 0;

  return {
    detect(src: HTMLVideoElement | HTMLCanvasElement, w: number, h: number): FaceFrame | null {
      const ts = Math.max(performance.now(), lastTs + 1); lastTs = ts;
      const r = lm.detectForVideo(src, ts);
      if (!r.faceLandmarks.length) return null;
      const pts = r.faceLandmarks[0];
      const out = new Float32Array(pts.length * 3);
      pts.forEach((p, i) => { out[i * 3] = p.x; out[i * 3 + 1] = p.y; out[i * 3 + 2] = p.z; });
      const blend: Record<string, number> = {};
      r.faceBlendshapes[0]?.categories.forEach(c => { blend[c.categoryName] = c.score; });
      const m = r.facialTransformationMatrixes[0]?.data ?? [];
      // Column-major; column 2 = canonical forward (+z) in camera space (x right, y up, z to viewer).
      const fx = m[8] ?? 0, fy = m[9] ?? 0, fz = m[10] ?? 1;
      const yaw = (Math.atan2(fx, fz) * 180) / Math.PI;
      const pitch = (Math.asin(Math.max(-1, Math.min(1, fy))) * 180) / Math.PI;
      const roll = (Math.atan2(m[1] ?? 0, m[0] ?? 1) * 180) / Math.PI;
      return { time: ts, lm: out, blend, yaw, pitch, roll, w, h };
    },
    close() { lm.close(); },
  };
}
export type Tracker = Awaited<ReturnType<typeof createTracker>>;

/** Category mask: 0 bg, 1 hair, 2 body-skin, 3 face-skin, 4 clothes, 5 others. */
export async function createSegmenter() {
  const seg = await ImageSegmenter.createFromOptions(await fileset(), {
    baseOptions: { modelAssetPath: '/models/selfie_multiclass.tflite', delegate: 'CPU' },
    runningMode: 'IMAGE',
    outputCategoryMask: true,
    outputConfidenceMasks: false,
  });
  return {
    segment(img: HTMLCanvasElement): { mask: Uint8Array; w: number; h: number } {
      const r = seg.segment(img);
      const m = r.categoryMask!;
      const out = { mask: m.getAsUint8Array().slice(), w: m.width, h: m.height };
      r.close();
      return out;
    },
    close() { seg.close(); },
  };
}
