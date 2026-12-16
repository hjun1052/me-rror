// Frame sources: real webcam, a recorded video file, or a synthetic rendered head (test adapter
// for environments without a camera). All expose an element MediaPipe can read.
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

export interface FrameSource {
  kind: 'webcam' | 'video' | 'synthetic';
  el: HTMLVideoElement | HTMLCanvasElement;
  width: number;
  height: number;
  /** Horizontal field of view of the camera in degrees (approximate for webcams). */
  hfov: number;
  stop(): void;
}

// ponytail: typical laptop webcam HFOV; per-device calibration would sharpen perspective correction.
export const DEFAULT_WEBCAM_HFOV = 65;

export async function openWebcam(): Promise<FrameSource> {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 1920 }, height: { ideal: 1080 }, facingMode: 'user', frameRate: { ideal: 30 } },
    audio: false,
  });
  const el = await playVideo(v => { v.srcObject = stream; });
  return { kind: 'webcam', el, width: el.videoWidth, height: el.videoHeight, hfov: DEFAULT_WEBCAM_HFOV, stop: () => stream.getTracks().forEach(t => t.stop()) };
}

export async function openVideoFile(file: File): Promise<FrameSource> {
  const url = URL.createObjectURL(file);
  const el = await playVideo(v => { v.src = url; v.loop = true; });
  return { kind: 'video', el, width: el.videoWidth, height: el.videoHeight, hfov: DEFAULT_WEBCAM_HFOV, stop: () => { el.pause(); URL.revokeObjectURL(url); } };
}

/** Test adapter: a video served by the dev server (e.g. public/test/realface/*.mp4). */
export async function openVideoUrl(url: string): Promise<FrameSource> {
  const el = await playVideo(v => { v.src = url; v.loop = true; });
  return { kind: 'video', el, width: el.videoWidth, height: el.videoHeight, hfov: DEFAULT_WEBCAM_HFOV, stop: () => el.pause() };
}

async function playVideo(setup: (v: HTMLVideoElement) => void) {
  const v = document.createElement('video');
  v.muted = true; v.playsInline = true;
  setup(v);
  await v.play();
  if (!v.videoWidth) await new Promise(r => v.addEventListener('loadedmetadata', r, { once: true }));
  return v;
}

/**
 * Renders a CC-BY head scan (Lee Perry-Smith, Infinite-Realities) turning slowly, as a fake webcam.
 * `pose()` returns the ground-truth yaw/pitch for checks.
 */
export async function openSynthetic(opts: { width?: number; height?: number; speed?: number } = {}): Promise<FrameSource & { pose(): { yaw: number; pitch: number } }> {
  const width = opts.width ?? 1280, height = opts.height ?? 720, hfov = 60;
  const canvas = document.createElement('canvas');
  canvas.width = width; canvas.height = height;
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true });
  renderer.setSize(width, height, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x8a8f96);
  const vfov = (2 * Math.atan(Math.tan((hfov * Math.PI) / 360) * (height / width)) * 180) / Math.PI;
  const camera = new THREE.PerspectiveCamera(vfov, width / height, 1, 1000);
  scene.add(new THREE.HemisphereLight(0xffffff, 0x554433, 1.6));
  const key = new THREE.DirectionalLight(0xffffff, 1.4); key.position.set(0.4, 0.6, 1); scene.add(key);

  const gltf = await new GLTFLoader().loadAsync('/test/LeePerrySmith.glb');
  const mesh = gltf.scene.children[0] as THREE.Mesh;
  const map = await new THREE.TextureLoader().loadAsync('/test/Map-COL.jpg');
  map.colorSpace = THREE.SRGBColorSpace;
  mesh.material = new THREE.MeshStandardMaterial({ map, roughness: 0.7 });
  const head = new THREE.Group();
  const box = new THREE.Box3().setFromObject(mesh);
  const size = box.getSize(new THREE.Vector3());
  mesh.scale.setScalar(24 / size.y); // ~24 cm head height
  const c = new THREE.Box3().setFromObject(mesh).getCenter(new THREE.Vector3());
  mesh.position.sub(c);
  head.add(mesh); scene.add(head);
  camera.position.set(0, 3, 40); camera.lookAt(0, 3, 0);

  const speed = opts.speed ?? 1;
  const t0 = performance.now();
  let yaw = 0, pitch = 0, raf = 0;
  const loop = () => {
    const t = ((performance.now() - t0) / 1000) * speed;
    yaw = 56 * Math.sin((2 * Math.PI * t) / 9);
    pitch = 21 * Math.sin((2 * Math.PI * t) / 4.3) + 1;
    // Person's left = +yaw. The scan faces +z; rotating about +y by +yaw turns its nose to camera-right (person's left).
    head.rotation.set((-pitch * Math.PI) / 180, (yaw * Math.PI) / 180, 0, 'YXZ');
    renderer.render(scene, camera);
    raf = requestAnimationFrame(loop);
  };
  loop();
  return {
    kind: 'synthetic', el: canvas, width, height, hfov,
    pose: () => ({ yaw, pitch }),
    stop: () => { cancelAnimationFrame(raf); renderer.dispose(); },
  };
}
