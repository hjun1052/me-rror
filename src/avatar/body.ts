// Full body under the scanned head: a Microsoft Rocketbox avatar (MIT) converted by scripts/bodies/build_bodies.py,
// head cut off, bones renamed to the names below. The scanned head rides on the body's head bone; motion is set per
// bone as world-space rotations (see pose()).
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

export type Gender = 'female' | 'male';
export interface BodyOptions {
  gender: Gender;
  /** Avatar id (file public/bodies/<id>.glb); falls back to the gender's first one. */
  avatar?: string;
  heightCm: number;
  /** Head size relative to the body's own head (1 = same nose-to-chin height). */
  headScale?: number;
}

export const GENDERS: [Gender, string][] = [['female', '여성'], ['male', '남성']];
/** Avatar id -> label, per gender. */
export const AVATARS: Record<Gender, [string, string][]> = {
  female: [['Female_Adult_01', '셔츠 · 청바지'], ['Female_Adult_17', '티셔츠 · 청바지'], ['Female_Adult_02', '니트 · 스커트'],
    ['Female_Adult_13', '조끼 · 청바지'], ['Female_Adult_11', '원피스'], ['Female_Adult_12', '후드 · 반바지']],
  male: [['Male_Adult_08', '셔츠 · 청바지'], ['Male_Adult_09', '티셔츠 · 청바지'], ['Male_Adult_02', '니트 · 면바지'],
    ['Male_Adult_07', '재킷 · 청바지'], ['Male_Adult_20', '후드 · 청바지'], ['Male_Adult_10', '트레이닝복']],
};
export const avatarOf = (o: BodyOptions) => AVATARS[o.gender].find(([id]) => id === o.avatar)?.[0] ?? AVATARS[o.gender][0][0];

const loader = new GLTFLoader();
const TORSO_BINS = 32;
const smoothstep = (x: number, a: number, b: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** Bones the motion drives, parents before children (pose() relies on this order). */
export const POSED_BONES = [
  'pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'head',
  'clavicle_l', 'upperarm_l', 'lowerarm_l', 'hand_l', 'clavicle_r', 'upperarm_r', 'lowerarm_r', 'hand_r',
  ...['index', 'middle', 'ring', 'pinky', 'thumb'].flatMap(f => ['l', 'r'].flatMap(s => [1, 2, 3].map(k => `${f}_0${k}_${s}`))),
] as const;
export type PosedBone = typeof POSED_BONES[number];

export class Body {
  root = new THREE.Group();
  bones: Record<string, THREE.Bone> = {};
  /** Height of the body's head joint above the floor (m, model units). */
  readonly headJointY: number;
  /** Head joint position in the body's own (unscaled) space. */
  readonly headJoint: THREE.Vector3;
  /** Top of the model's own (removed) head above the floor, model units. */
  readonly stature: number;
  /** Nose-tip to chin height of the model's own (removed) head, model units. */
  readonly noseChin: number;
  /** Nose tip of the model's own head relative to its head joint (model units, x left, y up, z forward). */
  readonly noseOffset: THREE.Vector3;
  /** Top of the clothes/body mesh (the collar), model units. */
  readonly collarTop: number;
  /** Neck width / depth of the model at mid-neck (model units, bind pose). */
  readonly neckSize: { w: number; d: number };
  /** The neck mesh (skin up into the head), reshaped by the avatar to meet the scanned head. */
  readonly neck: THREE.SkinnedMesh | null = null;
  private rest = new Map<THREE.Bone, THREE.Quaternion>();
  private meshes: THREE.Mesh[] = [];
  /** Skin shader inputs: chin height (world), jaw shadow length, the model's own skin colour and the gain toward
   * the scanned one (texels close to the skin colour get tinted; clothes stay as they are). */
  uniforms = {
    uChinY: { value: -1e4 }, uShadowLen: { value: 6 },
    uSkinRef: { value: new THREE.Color(0.8, 0.6, 0.5) }, uSkinGain: { value: new THREE.Color(1, 1, 1) },
  };

  private constructor(scene: THREE.Object3D) {
    this.root.add(scene);
    let ud: Record<string, unknown> = {};
    scene.traverse(o => {
      if (typeof o.userData?.stature === 'number') ud = o.userData;
      if ((o as THREE.Bone).isBone) { this.bones[o.name] = o as THREE.Bone; this.rest.set(o as THREE.Bone, o.quaternion.clone()); }
      const m = o as THREE.Mesh;
      if (!m.isMesh) return;
      m.frustumCulled = false; // skinned bounds don't follow the pose
      if (m.name === 'neck') (this as { neck: THREE.SkinnedMesh | null }).neck = m as THREE.SkinnedMesh;
      this.meshes.push(m);
      const isNeck = m.name === 'neck';
      for (const mat of Array.isArray(m.material) ? m.material : [m.material]) {
        const sm = mat as THREE.MeshStandardMaterial;
        Object.assign(sm, { transparent: false, depthWrite: true, alphaTest: 0.5, metalness: 0, roughness: 0.75 });
        if (sm.normalMap) sm.normalScale.set(0.8, 0.8);
        const u = this.uniforms;
        sm.customProgramCacheKey = () => (isNeck ? 'body-neck' : 'body-skin'); // same onBeforeCompile source, different shader
        sm.onBeforeCompile = sh => {
          Object.assign(sh.uniforms, u);
          sh.vertexShader = `${isNeck ? 'attribute vec3 joinColor; attribute float joinW;' : ''} varying vec3 vJoinC; varying float vJoinW; varying float vWY;\n` + sh.vertexShader
            .replace('#include <begin_vertex>', `#include <begin_vertex>\n ${isNeck ? 'vJoinC = joinColor; vJoinW = joinW;' : 'vJoinC = vec3(0.0); vJoinW = 0.0;'}`)
            .replace('#include <project_vertex>', '#include <project_vertex>\n vWY = (modelMatrix * vec4(transformed, 1.0)).y;');
          // Skin texels (chroma and brightness near the model's own skin colour) take the scanned skin tone; the
          // neck darkens toward the jaw (the head's shadow on it) and its top takes the head colour at the seam.
          sh.fragmentShader = 'uniform float uChinY, uShadowLen; uniform vec3 uSkinRef, uSkinGain; varying vec3 vJoinC; varying float vJoinW; varying float vWY;\n' + sh.fragmentShader
            .replace('#include <map_fragment>', `#include <map_fragment>
              {
                vec3 c = diffuseColor.rgb; float l = dot(c, vec3(0.3, 0.59, 0.11)), lr = dot(uSkinRef, vec3(0.3, 0.59, 0.11));
                float dc = length(c / max(l, 1e-3) - uSkinRef / lr);
                float w = (1.0 - smoothstep(0.12, 0.35, dc)) * smoothstep(0.15, 0.35, l / lr) * (1.0 - smoothstep(1.8, 2.6, l / lr));
                // Neck: the scanned skin colour, its texture only as soft shading. Elsewhere: tint the skin texels.
                diffuseColor.rgb = ${isNeck ? 'uSkinRef * uSkinGain * clamp(l / lr, 0.82, 1.12)' : 'mix(c, c * uSkinGain, w)'};
              }
              diffuseColor.rgb *= mix(0.62, 1.0, smoothstep(0.0, uShadowLen, uChinY - vWY));
              diffuseColor.rgb = mix(diffuseColor.rgb, vJoinC, clamp(vJoinW, 0.0, 1.0));`);
        };
      }
    });
    this.root.updateMatrixWorld(true);
    this.headJoint = this.bones.head.getWorldPosition(new THREE.Vector3());
    this.headJointY = this.headJoint.y;
    const num = (k: string, d: number) => (typeof ud[k] === 'number' ? (ud[k] as number) : d);
    this.stature = num('stature', this.headJointY / 0.88);
    this.noseChin = num('nose_chin', 0);
    this.noseOffset = new THREE.Vector3().fromArray((ud.nose_offset as number[]) ?? [0, 0.07, 0.14]);
    const ref = ud.skin_ref as number[] | undefined;
    if (ref) this.uniforms.uSkinRef.value.setRGB(ref[0], ref[1], ref[2], THREE.SRGBColorSpace);
    const n0 = this.bones.neck_01.getWorldPosition(new THREE.Vector3()).y, n1 = this.headJoint.y;
    const lo = n0 + 0.3 * (n1 - n0), hi = n0 + 0.6 * (n1 - n0);
    let xmin = Infinity, xmax = -Infinity, zmin = Infinity, zmax = -Infinity; const v = new THREE.Vector3();
    for (const m of this.neck ? [this.neck] : this.meshes) {
      const p = m.geometry.attributes.position;
      for (let i = 0; i < p.count; i++) {
        v.fromBufferAttribute(p, i).applyMatrix4(m.matrixWorld);
        if (v.y < lo || v.y > hi) continue;
        xmin = Math.min(xmin, v.x); xmax = Math.max(xmax, v.x); zmin = Math.min(zmin, v.z); zmax = Math.max(zmax, v.z);
      }
    }
    this.neckSize = { w: xmax - xmin, d: zmax - zmin };
    let top = -Infinity; for (const m of this.meshes) if (m !== this.neck) { m.geometry.computeBoundingBox(); top = Math.max(top, m.geometry.boundingBox!.max.y); }
    this.collarTop = top;
    this.buildTorso();
    if (this.neck) { // joinColor/joinW are filled by the avatar (fitNeck); zero until then
      const n = this.neck.geometry.attributes.position.count;
      this.neck.geometry.setAttribute('joinColor', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
      this.neck.geometry.setAttribute('joinW', new THREE.BufferAttribute(new Float32Array(n), 1));
    }
  }

  /**
   * Torso + hips outline without the arms (clothes included), per 2 cm height slice and angle bin, in bind space.
   * Used to keep the arms out of the body (pushOut).
   */
  private torso: { y0: number; dy: number; n: number; split: number; cz: Float32Array; r: Float32Array } | null = null;
  private bindInv: Record<'pelvis' | 'spine_02', THREE.Matrix4> = { pelvis: new THREE.Matrix4(), spine_02: new THREE.Matrix4() };
  private buildTorso() {
    const body = this.meshes.find(m => m.name === 'body') as THREE.SkinnedMesh | undefined;
    if (!body?.skeleton || !body.geometry.attributes.skinIndex) return;
    for (const k of ['pelvis', 'spine_02'] as const) this.bindInv[k].copy(this.bones[k].matrixWorld).invert();
    const ARM = /^(upperarm|lowerarm|hand|thumb|index|middle|ring|pinky)_/;
    const names = body.skeleton.bones.map(b => b.name);
    const g = body.geometry, pos = g.attributes.position, si = g.attributes.skinIndex, sw = g.attributes.skinWeight;
    const v = new THREE.Vector3(), P = (n: string) => this.bones[n].getWorldPosition(new THREE.Vector3());
    const dy = 0.02, y0 = P('pelvis').y - 0.42, y1 = P('clavicle_l').y + 0.04, n = Math.ceil((y1 - y0) / dy) + 1;
    const xs: number[][] = Array.from({ length: n }, () => []), zs: number[][] = Array.from({ length: n }, () => []);
    for (let i = 0; i < pos.count; i++) {
      let j = 0; for (let c = 1; c < 4; c++) if (sw.getComponent(i, c) > sw.getComponent(i, j)) j = c;
      if (ARM.test(names[si.getComponent(i, j)] ?? '')) continue;
      v.fromBufferAttribute(pos, i).applyMatrix4(body.matrixWorld);
      const f = (v.y - y0) / dy;
      for (let k = Math.ceil(f - 1.5); k <= Math.floor(f + 1.5); k++) if (k >= 0 && k < n) { xs[k].push(v.x); zs[k].push(v.z); } // sparse mesh: share with neighbours
    }
    const NB = TORSO_BINS, cz = new Float32Array(n), r = new Float32Array(n * NB);
    for (let k = 0; k < n; k++) {
      if (!zs[k].length) continue;
      cz[k] = (Math.min(...zs[k]) + Math.max(...zs[k])) / 2;
      for (let i = 0; i < xs[k].length; i++) {
        const dx = xs[k][i], dz = zs[k][i] - cz[k], b = Math.floor(((Math.atan2(dx, dz) + Math.PI) / (2 * Math.PI)) * NB) % NB;
        r[k * NB + b] = Math.max(r[k * NB + b], Math.hypot(dx, dz));
      }
      // empty bins: circular interpolation between filled neighbours
      const row = r.subarray(k * NB, k * NB + NB), filled = [...row.keys()].filter(b => row[b] > 0);
      if (!filled.length) continue;
      for (let b = 0; b < NB; b++) {
        if (row[b] > 0) continue;
        let l = b, h = b; do l = (l + NB - 1) % NB; while (row[l] === 0); do h = (h + 1) % NB; while (row[h] === 0);
        const dl = (b - l + NB) % NB, dh = (h - b + NB) % NB; row[b] = row[l] + (row[h] - row[l]) * dl / (dl + dh);
      }
    }
    this.torso = { y0, dy, n, split: P('spine_01').y, cz, r };
  }

  /**
   * Push a world point out of the torso/hips by `margin` (model units, e.g. limb radius). The torso is taken to
   * ride rigidly on the pelvis (below the waist) or the chest bone (above). Returns a new vector.
   */
  pushOut(p: THREE.Vector3, margin: number): THREE.Vector3 {
    const T = this.torso;
    if (!T) return p.clone();
    // Below the waist the outline rides on the pelvis, above on the chest; blended across the waist so the push
    // never switches abruptly.
    const lo = this.pushIn(p, margin, 'pelvis'), hi = this.pushIn(p, margin, 'spine_02');
    return lo.p.lerp(hi.p, smoothstep(lo.y, T.split - 0.05, T.split + 0.05));
  }
  private pushIn(p: THREE.Vector3, margin: number, bone: 'pelvis' | 'spine_02') {
    const T = this.torso!;
    const M = this.bones[bone].matrixWorld.clone().multiply(this.bindInv[bone]), q = p.clone().applyMatrix4(M.clone().invert());
    const y = q.y, f = (q.y - T.y0) / T.dy;
    if (f < 0 || f > T.n - 1) return { p: p.clone(), y };
    const k0 = Math.min(T.n - 2, Math.floor(f)), k1 = k0 + 1, tk = f - k0;
    const cz = T.cz[k0] * (1 - tk) + T.cz[k1] * tk, dx = q.x, dz = q.z - cz, d = Math.hypot(dx, dz);
    const NB = TORSO_BINS, a = (((Math.atan2(dx, dz) + Math.PI) / (2 * Math.PI)) * NB - 0.5 + NB) % NB;
    const b0 = Math.floor(a) % NB, b1 = (b0 + 1) % NB, tb = a - Math.floor(a);
    const R = (k: number) => T.r[k * NB + b0] * (1 - tb) + T.r[k * NB + b1] * tb;
    // fade out over the top/bottom 3 slices (else the push switched off abruptly at the range ends)
    const edge = smoothstep(Math.min(f, T.n - 1 - f), 0, 3);
    const lim = (R(k0) * (1 - tk) + R(k1) * tk + margin) * edge;
    if (d >= lim) return { p: p.clone(), y };
    if (d < 1e-5) q.z = cz + lim; else { q.x = dx * lim / d; q.z = cz + dz * lim / d; }
    return { p: q.applyMatrix4(M), y };
  }

  static async load(o: BodyOptions): Promise<Body> {
    const gltf = await loader.loadAsync(`/bodies/${avatarOf(o)}.glb`);
    return new Body(gltf.scene);
  }

  /** Tint the body's skin toward the scanned skin colour (sRGB 0-255). */
  setSkin(rgb: number[]) {
    const t = new THREE.Color().setRGB(rgb[0] / 255, rgb[1] / 255, rgb[2] / 255, THREE.SRGBColorSpace), r = this.uniforms.uSkinRef.value;
    this.uniforms.uSkinGain.value.setRGB(t.r / Math.max(0.02, r.r), t.g / Math.max(0.02, r.g), t.b / Math.max(0.02, r.b));
  }

  /** Soft room reflections on the body (not the head: its photo texture already holds the lighting). */
  setEnvironment(env: THREE.Texture | null, intensity = 0.35) {
    for (const m of this.meshes) for (const mat of Array.isArray(m.material) ? m.material : [m.material]) {
      Object.assign(mat, { envMap: env, envMapIntensity: intensity }); mat.needsUpdate = true;
    }
  }

  /**
   * Pose: each listed bone gets `world delta * (parent motion) * rest`, i.e. the delta rotates the bone about its
   * joint in world axes (x = person's left, y = up, z = forward) on top of whatever its parents did.
   */
  pose(deltas: Partial<Record<PosedBone, THREE.Quaternion>>, smoothK?: number) {
    const pq = new THREE.Quaternion(), tmp = new THREE.Quaternion();
    for (const name of POSED_BONES) {
      const b = this.bones[name]; if (!b) continue;
      const rest = this.rest.get(b)!, d = deltas[name];
      if (!d) tmp.copy(rest);
      else {
        b.parent!.getWorldQuaternion(pq);
        // local = P^-1 * D * P * rest
        tmp.copy(pq).invert().multiply(d).multiply(pq).multiply(rest);
      }
      // Final pass of a frame: ease each bone from its last shown rotation (a safety net against pops).
      if (smoothK !== undefined) {
        const last = this.shown.get(b);
        if (last) tmp.copy(last.slerp(tmp, smoothK)); else this.shown.set(b, tmp.clone());
        this.shown.get(b)!.copy(tmp);
      }
      b.quaternion.copy(tmp);
      b.updateMatrixWorld(true);
    }
  }
  /** Last rotation shown per bone (pose smoothing). */
  private shown = new Map<THREE.Bone, THREE.Quaternion>();

  dispose() {
    this.root.traverse(o => {
      const m = o as THREE.Mesh; if (!m.isMesh) return;
      m.geometry.dispose();
      for (const mat of Array.isArray(m.material) ? m.material : [m.material]) {
        for (const v of Object.values(mat)) if ((v as THREE.Texture)?.isTexture) (v as THREE.Texture).dispose();
        mat.dispose();
      }
    });
  }
}

