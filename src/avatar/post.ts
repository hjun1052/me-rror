import * as THREE from 'three';
import { EffectComposer } from 'three/examples/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/examples/jsm/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/examples/jsm/postprocessing/GTAOPass.js';
import { OutputPass } from 'three/examples/jsm/postprocessing/OutputPass.js';
import { ShaderPass } from 'three/examples/jsm/postprocessing/ShaderPass.js';

/** Camera-like finish, in display (sRGB) space: background, gentle contrast curve, vignette, film grain. */
const GradeShader = {
  uniforms: {
    tDiffuse: { value: null as THREE.Texture | null },
    uRes: { value: new THREE.Vector2(1, 1) }, // CSS pixels
    uTime: { value: 0 },
    // .viewer gradient; raw sRGB values (this pass runs after the sRGB conversion, so no colour management)
    uBg0: { value: new THREE.Color().setHex(0x2a2f3a, THREE.LinearSRGBColorSpace) }, uBg1: { value: new THREE.Color().setHex(0x121419, THREE.LinearSRGBColorSpace) },
    uGrain: { value: 0.022 }, uVignette: { value: 0.22 }, uContrast: { value: 0.1 },
  },
  vertexShader: 'varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }',
  fragmentShader: /* glsl */ `
    uniform sampler2D tDiffuse; uniform vec2 uRes; uniform float uTime, uGrain, uVignette, uContrast; uniform vec3 uBg0, uBg1;
    varying vec2 vUv;
    float hash(vec3 p) { p = fract(p * 0.1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
    void main() {
      vec4 c = texture2D(tDiffuse, vUv);
      vec2 px = vUv * uRes;
      // Same radial gradient the page draws behind the canvas (600x500 px ellipse at 50% 35%, ends at 70%).
      float g = clamp(length((px - vec2(0.5 * uRes.x, 0.65 * uRes.y)) / vec2(600.0, 500.0)) / 0.7, 0.0, 1.0);
      vec3 col = c.rgb + mix(uBg0, uBg1, g) * (1.0 - c.a); // scene alpha is premultiplied against the clear
      // Soft S-curve around mid grey: a touch more depth without crushing the baked face shading.
      col = mix(col, col * col * (3.0 - 2.0 * col), uContrast);
      // Lens falloff.
      vec2 d = (vUv - 0.5) * vec2(uRes.x / uRes.y, 1.0);
      col *= 1.0 - uVignette * smoothstep(0.35, 1.05, length(d));
      // Fine luminance grain, strongest in the mids (like sensor noise), new pattern every frame.
      float l = dot(col, vec3(0.299, 0.587, 0.114));
      float n = hash(vec3(gl_FragCoord.xy, floor(uTime * 60.0))) + hash(vec3(gl_FragCoord.yx + 17.0, floor(uTime * 60.0))) - 1.0;
      col += n * uGrain * (0.35 + 2.6 * l * (1.0 - l));
      gl_FragColor = vec4(col, 1.0);
    }`,
};

/** Post chain for the avatar viewer: MSAA scene -> contact shadows (GTAO) -> tone map + sRGB -> grade. */
export class PostFX {
  composer: EffectComposer;
  ao: GTAOPass;
  grade: ShaderPass;
  enabled = new URLSearchParams(location.search).has('post'); // opt-in: off looked better to the user
  private renderer: THREE.WebGLRenderer;

  constructor(renderer: THREE.WebGLRenderer, scene: THREE.Scene, camera: THREE.PerspectiveCamera) {
    this.renderer = renderer;
    const rt = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 4 }); // MSAA: alpha-to-coverage edges
    this.composer = new EffectComposer(renderer, rt);
    this.composer.addPass(new RenderPass(scene, camera));
    // Scene units are cm: ~4 cm reach catches arm-against-torso, chin over neck, collar and finger creases.
    this.ao = new GTAOPass(scene, camera, 1, 1);
    this.ao.updateGtaoMaterial({ radius: 4, distanceExponent: 1.5, thickness: 2, scale: 1, samples: 16 });
    this.ao.updatePdMaterial({ lumaPhi: 10, depthPhi: 2, normalPhi: 3, radius: 6, radiusExponent: 1, rings: 2, samples: 16 });
    this.ao.blendIntensity = 0.75;
    this.composer.addPass(this.ao);
    this.composer.addPass(new OutputPass());
    this.grade = new ShaderPass(GradeShader);
    this.composer.addPass(this.grade);
  }

  setSize(w: number, h: number) {
    this.composer.setPixelRatio(this.renderer.getPixelRatio());
    this.composer.setSize(w, h);
    (this.grade.uniforms.uRes.value as THREE.Vector2).set(w, h);
  }

  render(scene: THREE.Scene, camera: THREE.Camera, t: number) {
    // NeutralToneMapping (post only) leaves colours below ~0.76 untouched and rolls off hot highlights.
    this.renderer.toneMapping = this.enabled ? THREE.NeutralToneMapping : THREE.NoToneMapping;
    if (!this.enabled) { this.renderer.render(scene, camera); return; }
    this.grade.uniforms.uTime.value = t;
    this.composer.render();
  }

  dispose() { this.composer.dispose(); this.ao.dispose(); }
}
