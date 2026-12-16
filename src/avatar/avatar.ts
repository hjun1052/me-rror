// Three.js avatar: personal head mesh with morph targets, eyeballs, teeth/tongue on a rotating jaw,
// mouth cavity, generic neck/shoulders. Units: cm, head frame (+x person's left, +y up, +z forward).
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { PostFX } from './post';
import { N_FACE } from '../face/canonical';
import { buildHead, type HeadMesh } from '../recon/head';
import { weldNormals } from './subdivide';
import { boundaryLoops, buildRenderMesh, type RenderMesh } from '../recon/renderMesh';
import { EYE_L, EYE_R, LIPS } from '../face/canonical';
import { buildEyes } from './eyes';
import { buildMouth, type MouthBuild } from './mouth';
import { buildEar } from './ears';
import { Body, type BodyOptions } from './body';
import { earProjector } from '../recon/ears';
import type { AvatarData } from '../recon/reconstruct';
import { buildRig, propagateToShell, SHAPES, type Rig, type ShapeWeights } from '../rig/rig';


export class Avatar {
  root = new THREE.Group();
  head = new THREE.Group(); // rotates about the neck pivot
  mesh: THREE.Mesh<THREE.BufferGeometry, THREE.MeshPhysicalMaterial>;
  detailNormal: THREE.CanvasTexture;
  eyes: THREE.Group[] = [];
  jaw = new THREE.Group();
  headMesh: HeadMesh;
  rig: Rig;
  texture: THREE.CanvasTexture;
  coverageTexture: THREE.CanvasTexture;
  faceCenter: THREE.Vector3;
  private faceCenter0: THREE.Vector3;
  data: AvatarData;
  render: { rm: RenderMesh; positions: Float32Array; morphs: Float32Array[] };
  loops: { eyeL: number[]; eyeR: number[]; mouth: number[] } = { eyeL: [], eyeR: [], mouth: [] };
  morphMeshes: THREE.Mesh[] = [];
  private disposers: (() => void)[] = [];
  mouth: MouthBuild | null = null;
  /** Full body (null = head with the simple neck/shoulders). */
  body: Body | null = null;
  private torso: THREE.Object3D | null = null;
  private pivot = new THREE.Vector3();
  private bodyLoad = 0;
  /** Head-underside fade where the body's neck enters: on/off, ear height and neck ellipse (cx, cz, rx, rz), head-local cm. */
  /** Neck join (head-local): neck ellipse (cx, cz, rx, rz) where the neck enters the jaw underside, nape cut height. */
  private neckUniforms = { uNeckOn: { value: 0 }, uNeck: { value: new THREE.Vector4() }, uNapeY: { value: 0 }, uCutS: { value: 1 } };
  /** Room environment for the body's materials (set by AvatarView). */
  bodyEnv: THREE.Texture | null = null;

  constructor(data: AvatarData) {
    this.data = data;
    const head = buildHead(data.verts);
    head.positions.set(data.headPositions);
    this.headMesh = head;
    this.rig = buildRig(head);
    for (const [name, d] of Object.entries(data.expressions ?? {})) {
      const target = this.rig.deltas[name as keyof Rig['deltas']];
      if (!target) continue;
      target.fill(0); target.set(d.subarray(0, N_FACE * 3)); propagateToShell(head, target);
    }
    // mouthClose cancels jawOpen at the lips; it was built from the procedural jaw, so rebuild it from the captured one.
    if (data.expressions?.jawOpen) {
      const jo = this.rig.deltas.jawOpen, mc = this.rig.deltas.mouthClose, w = this.rig.closeWeight;
      mc.fill(0);
      for (let i = 0; i < N_FACE * 3; i++) mc[i] = -jo[i] * w[Math.floor(i / 3)];
      propagateToShell(head, mc);
    }
    const s = head.radii[1] / 11;
    // A captured "아" sets how far the teeth/jaw rotate: angle the chin swung about the TMJ pivot.
    const jc = data.expressions?.jawOpen;
    if (jc) {
      const pv = head.jawPivot, c = 152 * 3;
      const a0 = Math.atan2(head.positions[c + 1] - pv[1], head.positions[c + 2] - pv[2]);
      const a1 = Math.atan2(head.positions[c + 1] + jc[c + 1] - pv[1], head.positions[c + 2] + jc[c + 2] - pv[2]);
      this.rig.jawMaxAngle = Math.min(0.5, Math.max(0.1, a0 - a1));
    }

    // Dense render mesh (Loop-subdivided; morphs subdivided by the same linear operator) + depth detail.
    const rm = buildRenderMesh(head);
    const morphs = rm.apply(SHAPES.map(n => ({ data: this.rig.deltas[n], size: 3, smooth: true })));
    const pos = rm.positions.slice();
    if (data.detail?.length === pos.length) for (let i = 0; i < pos.length; i++) pos[i] += data.detail[i];
    this.render = { rm, positions: pos, morphs };
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('uv', new THREE.BufferAttribute(rm.uvs, 2));
    geo.setIndex(new THREE.BufferAttribute(rm.index, 1));
    geo.computeVertexNormals();
    weldNormals(pos, geo.getAttribute('normal').array as Float32Array);
    geo.morphAttributes.position = morphs.map(m => new THREE.BufferAttribute(m, 3));
    geo.morphTargetsRelative = true;

    const hair = skinHairMaps(data.texture as HTMLCanvasElement);
    this.texture = new THREE.CanvasTexture(data.texture as HTMLCanvasElement);
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.anisotropy = 8;
    this.coverageTexture = new THREE.CanvasTexture(coverageOverlay(data.texture as HTMLCanvasElement, data.coverage as HTMLCanvasElement));
    this.coverageTexture.colorSpace = THREE.SRGBColorSpace;
    this.detailNormal = new THREE.CanvasTexture(detailNormalMap(data.texture as HTMLCanvasElement));
    this.detailNormal.colorSpace = THREE.NoColorSpace;
    const mat = new THREE.MeshPhysicalMaterial({
      map: this.texture, normalMap: this.detailNormal, normalScale: new THREE.Vector2(0.35, 0.35),
      roughness: 0.95, metalness: 0, specularIntensity: 0.35,
      sheen: 0.3, sheenRoughness: 0.55, sheenColor: new THREE.Color(0xffd2c2),
    });
    // Skin vs hair: peach sheen only on skin (it turned black hair brown); hair is rougher (matte, not plastic).
    const skinTex = new THREE.CanvasTexture(hair.skin), roughTex = new THREE.CanvasTexture(hair.rough);
    skinTex.colorSpace = roughTex.colorSpace = THREE.NoColorSpace;
    mat.sheenColorMap = skinTex; mat.roughnessMap = roughTex;
    this.disposers.push(() => { skinTex.dispose(); roughTex.dispose(); });
    // Neck seam (body mode): the head is cut along a natural neckline (behind the throat under the jaw, rising to
    // the nape) and the body's neck is reshaped to the same outline there (fitNeck), so the two meet on one seam
    // instead of the neck piercing the closed head shell. Soft edge via alpha-to-coverage.
    const u = this.neckUniforms;
    mat.alphaToCoverage = true;
    mat.onBeforeCompile = sh => {
      Object.assign(sh.uniforms, u);
      sh.vertexShader = 'varying vec3 vObjP; varying vec3 vObjN;\n' + sh.vertexShader
        .replace('#include <begin_vertex>', '#include <begin_vertex>\n vObjP = transformed;')
        .replace('#include <beginnormal_vertex>', '#include <beginnormal_vertex>\n vObjN = objectNormal;');
      sh.fragmentShader = 'uniform float uNeckOn, uCutS, uNapeY; uniform vec4 uNeck; varying vec3 vObjP; varying vec3 vObjN;\nfloat eCut = 0.0;\n' + sh.fragmentShader
        .replace('void main() {', `void main() {
          if (uNeckOn > 0.5) {
            // Front/sides: where the neck enters the jaw underside (inside its ellipse, downward-facing).
            vec2 e = (vObjP.xz - uNeck.xy) / uNeck.zw;
            float under = smoothstep(1.12, 0.85, length(e)) * smoothstep(-0.05, -0.45, normalize(vObjN).y) * step(vObjP.y, uNapeY + 4.0 * uCutS);
            // Back: everything below the nape line behind the neck centre (the neck meets the hair there).
            float nape = smoothstep(uNapeY + 0.25 * uCutS, uNapeY - 0.25 * uCutS, vObjP.y) * smoothstep(uNeck.y + 2.0 * uCutS, uNeck.y + 0.5 * uCutS, vObjP.z);
            eCut = max(under, nape);
            if (eCut > 0.97) discard;
          }`)
        .replace('#include <map_fragment>', '#include <map_fragment>\n diffuseColor.a *= 1.0 - eCut;');
    };
    this.mesh = new THREE.Mesh(geo, mat);
    this.mesh.morphTargetInfluences = SHAPES.map(() => 0);

    // Neck pivot for head motion.
    const pivot = new THREE.Vector3(0, -7.5 * s, -3.8 * s);
    this.pivot.copy(pivot);
    this.head.position.copy(pivot);
    const inner = new THREE.Group(); inner.position.copy(pivot).negate();
    this.head.add(inner);
    inner.add(this.mesh);

    // Eyes.
    const loops = boundaryLoops(rm.index);
    const loopWith = (v: number) => loops.find(l => l.includes(v)) ?? [];
    this.loops = { eyeL: loopWith(EYE_L.outer), eyeR: loopWith(EYE_R.outer), mouth: loopWith(LIPS.innerCornerL) };
    const asCanvas = (c: unknown) => (c instanceof HTMLCanvasElement ? c : null);
    const eyes = buildEyes({
      rigL: head.eyeL, rigR: head.eyeR, irisL: asCanvas(data.irisL), irisR: asCanvas(data.irisR),
      irisColor: data.irisColor, scleraColor: data.scleraColor, scale: s,
      positions: pos, uvs: rm.uvs, morphs, loopL: this.loops.eyeL, loopR: this.loops.eyeR, headTexture: this.texture,
    });
    inner.add(eyes.eyeL, eyes.eyeR, eyes.static, ...eyes.morphMeshes);
    this.eyes = [eyes.eyeL, eyes.eyeR];
    this.morphMeshes.push(...eyes.morphMeshes);
    this.disposers.push(() => eyes.dispose());

    // Mouth interior: teeth, gums, tongue, cavity (skull + jaw parts) and lip thickness.
    this.jaw.position.fromArray(head.jawPivot);
    const jawInner = new THREE.Group(); jawInner.position.fromArray(head.jawPivot).negate();
    this.jaw.add(jawInner); inner.add(this.jaw);
    const mouth = buildMouth({
      mouth: head.mouth, jawPivot: head.jawPivot, scale: s,
      positions: pos, uvs: rm.uvs, morphs, lipLoop: this.loops.mouth, headTexture: this.texture,
    });
    inner.add(mouth.head); jawInner.add(mouth.jaw);
    this.morphMeshes.push(...mouth.morphMeshes);
    this.mouth = mouth;
    this.disposers.push(() => mouth.dispose());

    // Ears fitted to the side photos (absent when hair hid them: the painted head surface stays).
    for (const e of data.ears ?? []) {
      if (!(e.image instanceof HTMLCanvasElement)) continue;
      const tex = new THREE.CanvasTexture(e.image); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 4;
      inner.add(buildEar(e.params, tex, earProjector(e)));
      this.disposers.push(() => tex.dispose());
    }

    this.torso = makeTorso(s, data.skinColor, data.clothesColor, data.neckWidth, neckDepth(head, s), head.positions[152 * 3 + 1]);
    this.root.add(this.torso, this.head);
    this.faceCenter = new THREE.Vector3(0, 1 * s, 2 * s);
    this.faceCenter0 = this.faceCenter.clone();
  }

  /**
   * Swap in a full body (or back to the simple neck with null). The scanned nose tip goes where the body's own
   * (removed) head had it; height scales the body. The scanned head is then carried by the head bone.
   */
  async setBody(o: BodyOptions | null) {
    const ticket = ++this.bodyLoad;
    const next = o ? await Body.load(o) : null;
    if (ticket !== this.bodyLoad) { next?.dispose(); return; } // a newer request won
    if (this.body) { this.root.attach(this.head); this.head.position.copy(this.pivot); this.head.quaternion.identity(); this.head.scale.setScalar(1); this.root.remove(this.body.root); this.body.dispose(); }
    this.body = next;
    this.faceCenter.copy(this.faceCenter0);
    this.neckUniforms.uNeckOn.value = 0;
    if (!next || !o) { if (this.torso) this.torso.visible = true; return; }
    if (this.torso) this.torso.visible = false;
    const s = this.headMesh.radii[1] / 11, P = this.headMesh.positions;
    const nose = new THREE.Vector3(P[3], P[4], P[5]); // landmark 1: nose tip
    const k = o.heightCm / next.stature; // model units -> cm
    // A webcam scan has no reliable absolute size: scale the head (about its neck pivot) so its nose-to-chin height
    // matches the body's own head. Without this the head came out ~25% too big for the body.
    const scanNC = nose.y - P[152 * 3 + 1];
    const f = (next.noseChin > 0 && scanNC > 0 ? THREE.MathUtils.clamp((next.noseChin * k) / scanNC, 0.6, 1.3) : 1) * (o.headScale ?? 1);
    const inHead = (v: THREE.Vector3) => v.clone().sub(this.pivot).multiplyScalar(f).add(this.pivot);
    // The body's head joint goes where it sits behind/below the nose tip of the body's own head.
    const joint = inHead(nose).addScaledVector(next.noseOffset, -k);
    next.root.scale.setScalar(k);
    next.root.position.copy(joint).addScaledVector(next.headJoint, -k);
    this.faceCenter.copy(inHead(this.faceCenter0));
    // Tint the body's skin to the face's mean skin colour (the jawline samples came out shadowed, too dark).
    next.setSkin(this.data.skinColor);
    next.setEnvironment(this.bodyEnv);
    this.root.add(next.root);
    this.head.position.copy(this.pivot); this.head.quaternion.identity(); this.head.scale.setScalar(f);
    this.root.updateMatrixWorld(true);
    next.bones.head.attach(this.head);
    const chin = this.mesh.localToWorld(new THREE.Vector3(P[152 * 3], P[152 * 3 + 1], P[152 * 3 + 2]));
    this.fitNeck(next, k, s);
    next.uniforms.uChinY.value = chin.y - 0.5 * s * f; next.uniforms.uShadowLen.value = 6 * s * f;
  }

  /**
   * Join the body's neck to the scanned head. Front/sides: the neck keeps its own width and enters the jaw
   * underside (the head fades there, see the head shader). Back and below the ears: the head is cut at the nape
   * line and the top of the neck is reshaped to the head's outline there and blended into its colour (hairline),
   * so neck and head share one seam instead of the neck piercing the closed head shell.
   */
  private fitNeck(b: Body, k: number, s: number) {
    const P = this.headMesh.positions, V = (i: number) => new THREE.Vector3(P[i * 3], P[i * 3 + 1], P[i * 3 + 2]);
    const chin = V(152), earY = (V(234).y + V(454).y) / 2;
    let backZ = Infinity; for (let i = N_FACE; i < this.headMesh.nVerts; i++) backZ = Math.min(backZ, P[i * 3 + 2]);
    const napeY = earY - 3.5 * s;
    void chin; void backZ;
    this.neckUniforms.uNapeY.value = napeY; this.neckUniforms.uCutS.value = s;
    const sm = b.neck;
    if (!sm) return;
    this.root.updateMatrixWorld(true);
    const headToBody = sm.matrixWorld.clone().invert().multiply(this.mesh.matrixWorld);
    const cmToBody = 1 / k; // body-local units per world cm
    const loc = (o: THREE.Object3D) => sm.worldToLocal(o.getWorldPosition(new THREE.Vector3()));
    const a0 = loc(b.bones.neck_01), a1 = loc(b.bones.head);
    const axis = (y: number) => a0.clone().lerp(a1, (y - a0.y) / (a1.y - a0.y));
    // Neck ellipse for the jaw-underside fade, in head-local cm (body local * k = world cm = head local * f).
    const bodyToHead = headToBody.clone().invert();
    const nc = axis(a0.y + 0.6 * (a1.y - a0.y)).applyMatrix4(bodyToHead);
    const toHead = new THREE.Vector3(1, 0, 0).applyMatrix4(bodyToHead).sub(new THREE.Vector3().applyMatrix4(bodyToHead)).length();
    this.neckUniforms.uNeck.value.set(nc.x, nc.z, 0.5 * b.neckSize.w * toHead * 0.95, 0.5 * b.neckSize.d * toHead * 0.95);
    this.neckUniforms.uNeckOn.value = 1;
    const cutY = (_z: number) => napeY;

    // Head outline on the cut, per angle bin around the neck axis: radius, height and texture colour.
    const NB = 48, rB = new Float32Array(NB), yB = new Float32Array(NB), nB = new Float32Array(NB), cB = new Float32Array(NB * 3);
    const tex = this.texture.image as HTMLCanvasElement, tw = tex.width, th = tex.height;
    const img = tex.getContext('2d', { willReadFrequently: true })!.getImageData(0, 0, tw, th).data;
    const pos = this.render.positions, uv = this.render.rm.uvs, q = new THREE.Vector3();
    for (let i = 0; i < pos.length / 3; i++) {
      q.set(pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]);
      if (Math.abs(q.y - cutY(q.z)) > 0.6 * s || q.z > nc.z + 1.2 * s) continue; // back and sides: below the ears
      q.applyMatrix4(headToBody);
      const ax = axis(q.y), dx = q.x - ax.x, dz = q.z - ax.z, r = Math.hypot(dx, dz);
      const bin = Math.floor(((Math.atan2(dx, dz) + Math.PI) / (2 * Math.PI)) * NB) % NB;
      if (r > rB[bin]) rB[bin] = r;
      yB[bin] += q.y; nB[bin]++;
      const px = Math.min(tw - 1, Math.round(uv[i * 2] * tw)), py = Math.min(th - 1, Math.round((1 - uv[i * 2 + 1]) * th)), o = (py * tw + px) * 4;
      const c = new THREE.Color().setRGB(img[o] / 255, img[o + 1] / 255, img[o + 2] / 255, THREE.SRGBColorSpace);
      cB[bin * 3] += c.r; cB[bin * 3 + 1] += c.g; cB[bin * 3 + 2] += c.b;
    }
    const known = [...Array(NB).keys()].filter(j => nB[j] > 0);
    if (known.length < NB / 4) return;
    for (const j of known) { yB[j] /= nB[j]; for (let c = 0; c < 3; c++) cB[j * 3 + c] /= nB[j]; }
    // Fill empty bins (the throat chord in front) by circular interpolation, then keep the front behind the throat.
    for (let j = 0; j < NB; j++) {
      if (nB[j] > 0) continue;
      let l = j, r = j; do l = (l + NB - 1) % NB; while (nB[l] === 0); do r = (r + 1) % NB; while (nB[r] === 0);
      const dl = (j - l + NB) % NB, dr = (r - j + NB) % NB, t = dl / (dl + dr);
      rB[j] = rB[l] * (1 - t) + rB[r] * t; yB[j] = yB[l] * (1 - t) + yB[r] * t;
      for (let c = 0; c < 3; c++) cB[j * 3 + c] = cB[l * 3 + c] * (1 - t) + cB[r * 3 + c] * t;
    }
    const sample = (arr: Float32Array, th2: number, stride = 1, c = 0) => {
      const f = (((th2 + Math.PI) / (2 * Math.PI)) * NB - 0.5 + NB) % NB, j0 = Math.floor(f), j1 = (j0 + 1) % NB, t = f - j0;
      return arr[j0 * stride + c] * (1 - t) + arr[j1 * stride + c] * t;
    };

    // Reshape the neck between mid-neck and the cut; above the cut (inside the head) follow the outline too.
    const pa = sm.geometry.attributes.position as THREE.BufferAttribute, n = pa.count;
    const jc = new Float32Array(n * 3), jw = new Float32Array(n), v = new THREE.Vector3();
    const neckR = 0.5 * b.neckSize.w, yMid = a0.y + 0.35 * (a1.y - a0.y);
    // Top of the neck per angle: where it ends below the head's cut line at the back, it is stretched up to it.
    const topB = new Float32Array(NB).fill(-Infinity), binOf = (th2: number) => Math.floor(((th2 + Math.PI) / (2 * Math.PI)) * NB) % NB;
    for (let i = 0; i < n; i++) {
      v.fromBufferAttribute(pa, i); const ax = axis(v.y), b2 = binOf(Math.atan2(v.x - ax.x, v.z - ax.z));
      topB[b2] = Math.max(topB[b2], v.y);
    }
    for (let i = 0; i < n; i++) {
      v.fromBufferAttribute(pa, i);
      if (v.y < yMid) continue;
      let ax = axis(v.y), dx = v.x - ax.x, dz = v.z - ax.z;
      const th2 = Math.atan2(dx, dz), yc = sample(yB, th2), rt = sample(rB, th2) * 0.985;
      // Only the back half meets the head flush (nape); the front/sides keep their natural width under the jaw.
      const back = THREE.MathUtils.smoothstep(-Math.cos(th2), -0.35, 0.15);
      const top = topB[binOf(th2)], lift = Math.max(0, yc + 0.8 * cmToBody - top);
      v.y += back * lift * THREE.MathUtils.smoothstep(v.y, yMid, top);
      ax = axis(v.y); dx = v.x - ax.x; dz = v.z - ax.z;
      const r0 = Math.hypot(dx, dz);
      if (r0 > 2 * neckR) continue;
      // Widening starts above the collar (below it the neck would poke out through the shirt).
      const w = back * THREE.MathUtils.smoothstep(v.y, Math.max(yMid, b.collarTop + 0.5 * cmToBody), yc);
      const r = r0 + (rt - r0) * w;
      v.set(ax.x + (dx / (r0 || 1)) * r, v.y, ax.z + (dz / (r0 || 1)) * r);
      pa.setXYZ(i, v.x, v.y, v.z);
      // Colour: the last ~3 cm under the seam take on the head texture's colour at that angle.
      jw[i] = 0.9 * back * THREE.MathUtils.smoothstep(v.y, yc - 3 * cmToBody, yc);
      for (let c = 0; c < 3; c++) jc[i * 3 + c] = sample(cB, th2, 3, c);
    }
    pa.needsUpdate = true;
    sm.geometry.setAttribute('joinColor', new THREE.BufferAttribute(jc, 3));
    sm.geometry.setAttribute('joinW', new THREE.BufferAttribute(jw, 1));
    sm.geometry.computeBoundingSphere();
  }

  /** Dev/measurement: temporarily put the head back at its own rest pose with the body hidden (restore with false). */
  headOnly(on: boolean) {
    if (!this.body) return;
    const h = this.head as THREE.Group & { _saved?: { parent: THREE.Object3D; p: THREE.Vector3; q: THREE.Quaternion; s: THREE.Vector3 } };
    if (on && !h._saved) {
      h._saved = { parent: h.parent!, p: h.position.clone(), q: h.quaternion.clone(), s: h.scale.clone() };
      this.root.add(h); h.position.copy(this.pivot); h.quaternion.identity(); h.scale.setScalar(1);
      this.body.root.visible = false;
    } else if (!on && h._saved) {
      const sv = h._saved; sv.parent.add(h); h.position.copy(sv.p); h.quaternion.copy(sv.q); h.scale.copy(sv.s);
      this.body.root.visible = true; delete h._saved;
    }
  }

  /** Head rotation (degrees: x = nod down, y = turn left, z = tilt) and breathing lift (cm). */
  setHeadPose(x: number, y: number, z: number, lift: number) {
    if (this.body) return; // body mode: BodyMotion drives the neck/head bones
    this.head.rotation.set(THREE.MathUtils.degToRad(-x), THREE.MathUtils.degToRad(y), THREE.MathUtils.degToRad(z), 'YXZ');
    this.head.position.y = this.pivot.y + lift;
  }

  setWeights(w: ShapeWeights) {
    const inf = this.mesh.morphTargetInfluences!;
    for (const m of this.morphMeshes) m.morphTargetInfluences = inf;
    SHAPES.forEach((n, i) => { inf[i] = w[n] ?? 0; });
    this.jaw.rotation.x = this.rig.jawMaxAngle * (w.jawOpen ?? 0);
  }

  /** Point both eyes at a world-space target (clamped to a natural range). Returns mean gaze pitch (rad). */
  lookAt(world: THREE.Vector3): number {
    let mean = 0;
    for (const e of this.eyes) {
      const local = e.parent!.worldToLocal(world.clone()).sub(e.position);
      const yaw = THREE.MathUtils.clamp(Math.atan2(local.x, local.z), -0.45, 0.45);
      const pitch = THREE.MathUtils.clamp(Math.atan2(local.y, Math.hypot(local.x, local.z)), -0.35, 0.35);
      e.rotation.set(-pitch, yaw, 0, 'YXZ');
      mean += pitch / this.eyes.length;
    }
    return mean;
  }

  showCoverage(on: boolean) {
    this.mesh.material.map = on ? this.coverageTexture : this.texture;
    this.mesh.material.needsUpdate = true;
  }

  dispose() {
    this.root.traverse(o => {
      const m = o as THREE.Mesh;
      m.geometry?.dispose();
      (Array.isArray(m.material) ? m.material : [m.material]).forEach(x => x?.dispose());
    });
    this.texture.dispose(); this.coverageTexture.dispose(); this.detailNormal.dispose();
    this.disposers.forEach(f => f());
  }
}

/**
 * Neck front/back from the head itself: throat ~5 cm behind the chin, nape ~2 cm inside the back of the head at
 * jaw height. A generic thin neck set forward left the skull overhanging it (the "alien" profile).
 */
function neckDepth(head: HeadMesh, s: number) {
  const P = head.positions, earY = (P[234 * 3 + 1] + P[454 * 3 + 1]) / 2, chin = P[152 * 3 + 2];
  let back = Infinity;
  for (let i = N_FACE; i < head.nVerts; i++) {
    const x = P[i * 3], y = P[i * 3 + 1], z = P[i * 3 + 2];
    if (Math.abs(x) < 3 * s && y < earY - 1 * s && y > earY - 7 * s) back = Math.min(back, z);
  }
  if (!Number.isFinite(back)) return null;
  const front = chin - 5 * s, rear = back + 2 * s;
  return { center: (front + rear) / 2, radius: (front - rear) / 2 };
}

function makeTorso(s: number, skin: number[], clothes?: number[] | null, neckWidth?: number | null, depth?: { center: number; radius: number } | null, chinY = -9 * s) {
  // Neck radius from the measured width (else generic 5.3 cm); shoulders stay generic.
  const k = neckWidth ? neckWidth / 2 / (5.3 * s) : 1;
  // Neck depth/width ratio from the head (else nearly round, 0.9); the chest is flat (0.62).
  const kz = depth ? Math.min(1.1, Math.max(0.8, depth.radius / (5.5 * k * s))) : 0.9;
  // The top tapers so the neck stays inside the head behind the jaw.
  const pts = [[0, -6], [4.2 * k, -6.5], [5.1 * k, -8.5], [5.4 * k, -10], [5.7 * k, -14], [7.5 * Math.max(1, k), -16.5], [13, -18.5], [18, -20.5], [20.5, -24], [21, -32], [21, -48]]
    .map(([r, y]) => new THREE.Vector2(r * s, y * s));
  const geo = new THREE.LatheGeometry(pts, 48);
  const pos = geo.getAttribute('position');
  // Depth: neck from the head shape, flat chest. Lean: the neck runs down and ~12° forward from the nape to the
  // chest (a vertical pillar read as artificial in profile); the torso below keeps the offset.
  const lean = Math.tan((12 * Math.PI) / 180);
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i), below = Math.min(10 * s, Math.max(0, -6.5 * s - y));
    pos.setZ(i, pos.getZ(i) * THREE.MathUtils.lerp(kz, 0.62, THREE.MathUtils.smoothstep(-y / s, 14, 18)) + below * lean);
  }
  const colors = new Float32Array(pos.count * 3);
  const skinC = new THREE.Color().setRGB(skin[0] / 255, skin[1] / 255, skin[2] / 255, THREE.SRGBColorSpace);
  const cloth = clothes ? new THREE.Color().setRGB(clothes[0] / 255, clothes[1] / 255, clothes[2] / 255, THREE.SRGBColorSpace) : new THREE.Color(0x2b2e36);
  const ss = THREE.MathUtils.smoothstep;
  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i), x = pos.getX(i), z = pos.getZ(i);
    // Necks sit a little darker than the face, and darkest right under the jaw (its shadow), mostly in front;
    // without it the chin ended in a hard line on a flat-coloured tube.
    const zr = z - Math.min(10 * s, Math.max(0, -6.5 * s - y)) * lean;
    const front = ss(zr / Math.max(1e-3, Math.hypot(x, zr)), -0.3, 0.7);
    const jaw = 1 - (1 - ss(chinY - y, 0.2 * s, 5 * s)) * (0.35 + 0.25 * front);
    const c = skinC.clone().multiplyScalar(0.88 * jaw).lerp(cloth, ss(-y / s, 15.5, 17.5));
    colors.set([c.r, c.g, c.b], i * 3);
  }
  geo.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  const m = new THREE.Mesh(geo, new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.6, specularIntensity: 0.3, sheen: 0.2, sheenRoughness: 0.55, sheenColor: new THREE.Color(0xffd2c2) }));
  m.position.z = depth?.center ?? -3.6 * s; m.name = "torso";
  return m;
}

/** Mean skin colour along the lower jawline in the head texture (sRGB 0-255), or null. */

const ss = (a: number, b: number, x: number) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
/** Skin vs hair split of the baked atlas: skin = 1 on warm mid-bright texels, 0 on dark neutral hair. */
function skinHairMaps(tex: HTMLCanvasElement) {
  const W = tex.width >> 2, H = tex.height >> 2;
  const c = document.createElement('canvas'); c.width = W; c.height = H;
  const ctx = c.getContext('2d', { willReadFrequently: true })!; ctx.drawImage(tex, 0, 0, W, H);
  const src = ctx.getImageData(0, 0, W, H).data;
  const skinImg = ctx.createImageData(W, H), roughImg = ctx.createImageData(W, H);
  for (let i = 0; i < W * H; i++) {
    const r = src[i * 4] / 255, g = src[i * 4 + 1] / 255, b = src[i * 4 + 2] / 255;
    const skin = ss(0.03, 0.1, r - b) * ss(0.18, 0.35, 0.3 * r + 0.59 * g + 0.11 * b);
    const rough = (0.52 / 0.95) * skin + (1 - skin); // material roughness 0.95 = hair; skin 0.52
    skinImg.data.set([skin * 255, skin * 255, skin * 255, 255], i * 4);
    roughImg.data.set([rough * 255, rough * 255, rough * 255, 255], i * 4);
  }
  const mk = (img: ImageData) => { const o = document.createElement('canvas'); o.width = W; o.height = H; o.getContext('2d')!.putImageData(img, 0, 0); return o; };
  return { skin: mk(skinImg), rough: mk(roughImg) };
}

/**
 * Fine surface detail (pores, creases) as a tangent-space normal map: high-pass of texture luminance treated
 * as a tiny height field. Large-scale shading is removed by the high-pass, so only micro relief remains.
 */
function detailNormalMap(tex: HTMLCanvasElement) {
  const W = tex.width >> 1, H = tex.height >> 1;
  const cv = document.createElement('canvas'); cv.width = W; cv.height = H;
  const ctx = cv.getContext('2d', { willReadFrequently: true })!;
  ctx.drawImage(tex, 0, 0, W, H);
  const hi = ctx.getImageData(0, 0, W, H).data;
  ctx.filter = 'blur(4px)'; ctx.drawImage(tex, 0, 0, W, H); ctx.filter = 'none';
  const lo = ctx.getImageData(0, 0, W, H).data;
  const h = new Float32Array(W * H);
  for (let i = 0; i < W * H; i++) {
    const l = (k: Uint8ClampedArray) => 0.3 * k[i * 4] + 0.59 * k[i * 4 + 1] + 0.11 * k[i * 4 + 2];
    h[i] = Math.max(-25, Math.min(25, l(hi) - l(lo))) / 255; // darker = deeper (pores, creases)
  }
  const out = ctx.createImageData(W, H);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const i = y * W + x;
    const dx = (h[y * W + Math.min(W - 1, x + 1)] - h[y * W + Math.max(0, x - 1)]) * 6;
    const dy = (h[Math.min(H - 1, y + 1) * W + x] - h[Math.max(0, y - 1) * W + x]) * 6;
    const l = Math.hypot(dx, dy, 1);
    // Canvas rows go down, texture v goes up: flip the y gradient.
    out.data.set([(-dx / l * 0.5 + 0.5) * 255, (dy / l * 0.5 + 0.5) * 255, (1 / l * 0.5 + 0.5) * 255, 255], i * 4);
  }
  ctx.putImageData(out, 0, 0);
  return cv;
}

/** Texture with unobserved (inferred) texels tinted magenta, for honest inspection. */
function coverageOverlay(tex: HTMLCanvasElement, cov: HTMLCanvasElement) {
  const cv = document.createElement('canvas'); cv.width = tex.width; cv.height = tex.height;
  const ctx = cv.getContext('2d')!;
  ctx.drawImage(tex, 0, 0);
  const a = ctx.getImageData(0, 0, cv.width, cv.height);
  const c = cov.getContext('2d')!.getImageData(0, 0, cv.width, cv.height).data;
  for (let i = 0; i < a.data.length; i += 4) {
    const k = 1 - c[i] / 255;
    a.data[i] = a.data[i] * (1 - k) + 230 * k; a.data[i + 1] *= 1 - k * 0.8; a.data[i + 2] = a.data[i + 2] * (1 - k) + 200 * k;
  }
  ctx.putImageData(a, 0, 0);
  return cv;
}

/** Scene lights (shared by the viewer and the photo comparison). */
export function addLights(scene: THREE.Scene) {
  // The texture already contains the captured shading, so the lights sum to ~π on a front-facing surface
  // (three's Lambert divides by π): a frontal render then reproduces the photo's brightness instead of darkening it.
  // Mostly soft, near-uniform light: relighting the baked shading should change it little from any view angle.
  scene.add(new THREE.HemisphereLight(0xffffff, 0xe6ddd6, 2.4));
  const key = new THREE.DirectionalLight(0xfff4e8, 0.6); key.position.set(15, 20, 60); scene.add(key);
  const fill = new THREE.DirectionalLight(0xffffff, 0.25); fill.position.set(-40, 0, 30); scene.add(fill);
  const rim = new THREE.DirectionalLight(0xc8dcff, 0.7); rim.position.set(0, 30, -60); scene.add(rim);
}

/** Scene, camera, lights, controls and render loop. */
export class AvatarView {
  renderer: THREE.WebGLRenderer;
  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(30, 1, 1, 2000);
  controls: OrbitControls;
  post: PostFX;
  avatar: Avatar | null = null;
  private bodyEnv: THREE.Texture;
  onFrame: ((dt: number, t: number) => void) | null = null;
  private raf = 0;
  private last = performance.now();
  private ro: ResizeObserver;
  container: HTMLElement;

  constructor(container: HTMLElement) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true, stencil: true });
    this.renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);
    addLights(this.scene);
    this.post = new PostFX(this.renderer, this.scene, this.camera);
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.bodyEnv = pmrem.fromScene(new RoomEnvironment(), 0.04).texture; pmrem.dispose();
    this.camera.position.set(0, 1, 62);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 0, 0);
    this.controls.enableDamping = true;
    this.controls.minDistance = 22; this.controls.maxDistance = 140;
    this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(container);
    this.resize();
    const loop = () => {
      const now = performance.now(); const dt = Math.min(0.05, (now - this.last) / 1000); this.last = now;
      this.onFrame?.(dt, now / 1000);
      this.controls.update();
      this.post.render(this.scene, this.camera, now / 1000);
      this.raf = requestAnimationFrame(loop);
    };
    loop();
  }

  /** Camera framing: face close-up, head and upper body, or the whole body (feet ~ heightCm below the eyes). */
  frame(kind: 'face' | 'upper' | 'full', heightCm = 172) {
    const a = this.avatar; if (!a) return;
    const c = a.faceCenter;
    const [dy, dist] = kind === 'face' ? [0, 62] : kind === 'upper' ? [-22, 150] : [-(heightCm * 0.45), heightCm * 2.25];
    this.controls.target.set(c.x, c.y + dy, c.z);
    this.camera.position.set(c.x, c.y + dy + (kind === 'face' ? 1 : 4), c.z + dist);
    this.controls.maxDistance = Math.max(140, dist * 1.4);
  }

  setAvatar(a: Avatar | null) {
    if (this.avatar) { this.scene.remove(this.avatar.root); this.avatar.dispose(); }
    this.avatar = a;
    if (a) { a.bodyEnv = this.bodyEnv; this.scene.add(a.root); this.frame('face'); }
  }

  resize() {
    const w = this.container.clientWidth || 1, h = this.container.clientHeight || 1;
    this.renderer.setSize(w, h); this.post.setSize(w, h); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }

  dispose() {
    cancelAnimationFrame(this.raf); this.ro.disconnect(); this.setAvatar(null);
    this.controls.dispose(); this.post.dispose(); this.renderer.dispose(); this.renderer.domElement.remove();
  }
}
