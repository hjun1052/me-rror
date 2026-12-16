// Procedural body motion synced to the face animator: breathing, idle sway and weight shift, relaxed arms and
// hands, posture for emotion/conversation state, small hand "beat" gestures on speech onsets, and full arm gestures
// (wave, shrug, open palms, hand on chest; hands together while listening, hand to chin while thinking) placed with
// two-bone IK. Everything is a world-space rotation per bone (Body.pose); amplitudes are kept conversational.
import * as THREE from 'three';
import type { Body, PosedBone } from '../avatar/body';
import type { ConvState, Emotion } from '../types';

const D2R = Math.PI / 180;
const X = new THREE.Vector3(1, 0, 0), Z = new THREE.Vector3(0, 0, 1);
const V = (x: number, y: number, z: number) => new THREE.Vector3(x, y, z);
const rot = (axis: THREE.Vector3, deg: number) => new THREE.Quaternion().setFromAxisAngle(axis, deg * D2R);
/** Euler in degrees with the head convention: x = up(+)/down, y = turn to the person's left, z = tilt. */
const euler = (x: number, y: number, z: number) => new THREE.Quaternion().setFromEuler(new THREE.Euler(-x * D2R, y * D2R, z * D2R, 'YXZ'));
const rand = (a: number, b: number) => a + Math.random() * (b - a);
const smooth = (u: number) => u * u * (3 - 2 * u);
/** Attack / hold / release envelope, smoothed. */
const env = (u: number, a: number, h: number, r: number) => smooth(u < 0 ? 0 : u < a ? u / a : u < a + h ? 1 : Math.max(0, 1 - (u - a - h) / r));
/** Direction blend that stays defined for opposite directions (rotates a toward b; plain lerp would pass through zero and flip). */
const mix = (a: THREE.Vector3, b: THREE.Vector3, w: number) => {
  if (w <= 0) return a.clone(); if (w >= 1) return b.clone();
  return a.clone().applyQuaternion(new THREE.Quaternion().slerp(new THREE.Quaternion().setFromUnitVectors(a, b), w));
};
/** Blend two arm goals (pose handover). */
const mixGoal = (a: ArmGoal, b: ArmGoal, w: number): ArmGoal => ({
  target: a.target.clone().lerp(b.target, w), pole: mix(a.pole.clone().normalize(), b.pole.clone().normalize(), w),
  hand: b.hand, palm: b.palm, ori: (a.ori ?? oriOf(a.hand, a.palm)).clone().slerp(b.ori ?? oriOf(b.hand, b.palm), w),
  curl: a.curl + (b.curl - a.curl) * w, clav: a.clav + (b.clav - a.clav) * w,
});
/** Hand orientation as one rotation: x = hand direction, y = palm normal. Blending this (slerp) never flips. */
function oriOf(hand: THREE.Vector3, palm: THREE.Vector3) {
  const x = hand.clone().normalize(), y = palm.clone().addScaledVector(x, -palm.dot(x)).normalize(), z = new THREE.Vector3().crossVectors(x, y);
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, y, z));
}
/** Limb radii (model units, m) kept clear of the torso. */
const CLEAR = { elbow: 0.04, upper: 0.04, fore: 0.035, wrist: 0.03, knuckle: 0.015 };

/** Posture per emotion: chest pitch (+ = lifted), shoulder raise (deg), forward lean (deg), gesture energy. */
const POSTURE: Record<Emotion, { chest: number; shoulders: number; lean: number; energy: number }> = {
  neutral: { chest: 0, shoulders: 0, lean: 0, energy: 1 },
  happy: { chest: 2, shoulders: 0.5, lean: 0, energy: 1.3 },
  sad: { chest: -4, shoulders: -2.5, lean: 2, energy: 0.5 },
  surprised: { chest: 2.5, shoulders: 3, lean: -1, energy: 1.2 },
  angry: { chest: 1, shoulders: 2, lean: 2.5, energy: 1.2 },
  thinking: { chest: 0, shoulders: 0, lean: 0, energy: 0.6 },
  curious: { chest: 1, shoulders: 0.5, lean: 1.5, energy: 1 },
  concerned: { chest: -1.5, shoulders: 1, lean: 1.5, energy: 0.8 },
};

const FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky'] as const;

/** Arm gestures (one-off, cued by speech) and held poses (conversation state). */
export type BodyGesture = 'wave' | 'shrug' | 'openPalms' | 'handOnChest';
type Pose = BodyGesture | 'clasp' | 'chin';
export const BODY_GESTURES: readonly BodyGesture[] = ['wave', 'shrug', 'openPalms', 'handOnChest'];
const DURATION: Record<BodyGesture, number> = { wave: 2.4, shrug: 2.2, openPalms: 2.2, handOnChest: 2.4 };
/** Poses that use only the right arm. */
const RIGHT_ONLY = new Set<Pose>(['wave', 'handOnChest', 'chin']);

/** Where body landmarks are this frame (world), and the arm length used as the unit for pose targets. */
interface Frame { sh: THREE.Vector3; chest: THREE.Vector3; head: THREE.Vector3; pelvis: THREE.Vector3; L: number }
/** One arm's goal: wrist target, elbow hint, hand direction and palm normal (world), finger curl, shoulder raise. */
interface ArmGoal { target: THREE.Vector3; pole: THREE.Vector3; hand: THREE.Vector3; palm: THREE.Vector3; curl: number; clav: number; ori?: THREE.Quaternion }

/** Pose library. `s` = +1 left arm, -1 right arm (x = the person's left); `u` = seconds into the pose. */
function goal(kind: Pose, s: 1 | -1, f: Frame, u: number): ArmGoal {
  const { sh, chest, head, pelvis, L } = f;
  const at = (o: THREE.Vector3, x: number, y: number, z: number) => o.clone().add(V(x * L, y * L, z * L));
  switch (kind) {
    case 'openPalms': { // both hands forward at waist height, palms up, opening outward a little as it goes
      const spread = 0.05 * Math.min(1, u / 1.2);
      return { target: at(sh, s * (0.12 + spread), -0.52, 0.5), pole: V(s, -0.6, -0.5), hand: V(s * 0.2, 0.1, 1).normalize(),
        palm: V(-s * 0.35, 1, 0).normalize(), curl: 0.3, clav: 1 };
    }
    case 'shrug': // shoulders up, forearms out to the sides, palms up
      return { target: at(sh, s * 0.3, -0.46, 0.34), pole: V(s * 0.35, -1, -0.45), hand: V(s * 0.75, 0.2, 0.8).normalize(),
        palm: V(s * 0.15, 1, 0.1).normalize(), curl: 0.3, clav: 14 * env(u, 0.3, 0.6, 0.6) };
    case 'wave': { // right hand up beside the head, waving from the elbow
      const v = Math.max(0, u - 0.35), sw = Math.sin(v * Math.PI * 2 * 1.8) * Math.min(1, v * 3);
      return { target: at(sh, s * (0.3 + 0.06 * sw), 0.1, 0.22), pole: V(s * 0.5, -1, -0.2), hand: V(s * (0.1 + 0.25 * sw), 1, 0.15).normalize(),
        palm: V(0, 0, 1), curl: 0.12, clav: 4 };
    }
    case 'handOnChest': // right palm flat on the chest (speaking about oneself)
      return { target: at(chest, -0.02, 0.06, 0.27), pole: V(s, -1, -0.1), hand: V(1, 0.35, 0.1).normalize(),
        palm: V(0, 0, -1), curl: 0.12, clav: 1 };
    case 'chin': // thinking: right hand up under the chin, loose fist
      return { target: at(head, -0.03, -0.32, 0.2), pole: V(s * 0.4, -1, 0.3), hand: V(0.15, 1, 0.25).normalize(),
        palm: V(0.2, 0, -1).normalize(), curl: 1.1, clav: 1 };
    case 'clasp': // listening: hands loosely together in front of the belly
      return { target: at(pelvis, s * 0.06, 0.2, 0.28), pole: V(s, -0.6, -0.5), hand: V(-s, -0.45, 0.25).normalize(),
        palm: V(-s * 0.25, 0.1, -1).normalize(), curl: 0.55, clav: 0 };
  }
}

/** Two-bone IK: upper-arm and forearm directions putting the wrist at `t` (elbow bent toward `pole`). */
function solveArm(sh: THREE.Vector3, t: THREE.Vector3, a: number, b: number, pole: THREE.Vector3) {
  const d0 = t.clone().sub(sh), d = THREE.MathUtils.clamp(d0.length(), Math.abs(a - b) + 1e-4, (a + b) * 0.999);
  const u = d0.normalize();
  const cosA = THREE.MathUtils.clamp((a * a + d * d - b * b) / (2 * a * d), -1, 1);
  const p = pole.clone().addScaledVector(u, -pole.dot(u)).normalize();
  const elbow = sh.clone().addScaledVector(u, a * cosA).addScaledVector(p, a * Math.sqrt(1 - cosA * cosA));
  const end = sh.clone().addScaledVector(u, d);
  return { ua: elbow.clone().sub(sh).normalize(), fa: end.sub(elbow).normalize() };
}

/** Rotation taking frame (h0, n0) onto frame (h1, n1): x = hand direction, y = palm normal. */
function frameRotation(h0: THREE.Vector3, n0: THREE.Vector3, h1: THREE.Vector3, n1: THREE.Vector3) {
  const basis = (h: THREE.Vector3, n: THREE.Vector3) => {
    const y = n.clone().addScaledVector(h, -n.dot(h)).normalize(), z = new THREE.Vector3().crossVectors(h, y);
    return new THREE.Matrix4().makeBasis(h, y, z);
  };
  return new THREE.Quaternion().setFromRotationMatrix(basis(h1, n1).multiply(basis(h0, n0).invert()));
}

/** Signed angle of the part of rotation `q` about `axis`. */
function twistAngle(q: THREE.Quaternion, axis: THREE.Vector3) {
  const dot = q.x * axis.x + q.y * axis.y + q.z * axis.z;
  let a = 2 * Math.atan2(dot, q.w);
  if (a > Math.PI) a -= 2 * Math.PI; else if (a < -Math.PI) a += 2 * Math.PI;
  return a;
}

interface Beat { t0: number; side: 1 | -1; amp: number; both: boolean }
/** Per-arm motion state: gesture weight, the pose it is in and the goal it is blending from (handover). */
interface ArmState { w: number; kind: Pose | null; goal: ArmGoal | null; from: ArmGoal | null; fade: number; twist: number; palm: THREE.Vector3 | null }
const newArm = (): ArmState => ({ w: 0, kind: null, goal: null, from: null, fade: 1, twist: 0, palm: null });
interface Active { kind: BodyGesture; t0: number }

export interface BodyInputs {
  t: number; dt: number;
  speaking: boolean; level: number;
  emotion: Emotion; emoK: number; state: ConvState;
  /** Head angles (deg) from the face animator, distributed over neck and head here. */
  head: THREE.Vector3;
  /** Breathing phase input (same clock as the face). */
  breath: number;
}

export class BodyMotion {
  private beats: Beat[] = [];
  private gestures: Active[] = [];
  private nextBeat = 0;
  private lastLevel = 0;
  private talk = 0; // 0 idle .. 1 talking: hands come up in front of the body
  private posture = { chest: 0, shoulders: 0, lean: 0 };
  private shift = 0; private shiftGoal = 0; private nextShift = rand(6, 12);
  private side: 1 | -1 = -1; // dominant (right) hand first
  private t = 0;
  /** Held state pose for this listening/thinking spell (or none) and its smoothed weight. */
  private hold: { state: ConvState; pose: Pose | null; since: number; w: number; last: Pose | null } = { state: 'idle', pose: null, since: 0, w: 0, last: null };
  /** Smoothed per-arm gesture weight and the goal it is blending toward (kept while fading out). */
  private arm: Record<'l' | 'r', ArmState> = { l: newArm(), r: newArm() };
  private shrugTilt = 0;
  /** Rest-pose world directions of upper arm, forearm, hand, palm normal and fingers per side, and arm lengths. */
  private rest: Record<'l' | 'r', { ua: THREE.Vector3; fa: THREE.Vector3; hd: THREE.Vector3; palm: THREE.Vector3; a: number; b: number; fingers: Record<string, THREE.Vector3[]> }>;

  readonly body: Body;
  constructor(body: Body) {
    this.body = body;
    // Bind pose, in the body's own (unscaled) space.
    const inv = body.root.matrixWorld.clone().invert();
    const P = (n: string) => body.bones[n].getWorldPosition(new THREE.Vector3()).applyMatrix4(inv);
    const dir = (a: string, b: string) => P(b).sub(P(a)).normalize();
    const fingers = (x: string) => Object.fromEntries(FINGERS.map(f => {
      const d1 = dir(`${f}_01_${x}`, `${f}_02_${x}`), d2 = dir(`${f}_02_${x}`, `${f}_03_${x}`);
      return [f, [d1, d2, d2.clone()]];
    }));
    const side = (x: 'l' | 'r') => {
      const hd = dir(`hand_${x}`, `middle_01_${x}`);
      // Palm normal: across the knuckles x hand direction, signed toward the side the thumb tip sits on in front of
      // (the palm side of the thumb base) - robust for straight or curled bind fingers.
      let palm = new THREE.Vector3().crossVectors(P(`index_01_${x}`).sub(P(`pinky_01_${x}`)), hd).normalize();
      const tip = P(`middle_03_${x}`).sub(P(`hand_${x}`)), off = tip.addScaledVector(hd, -tip.dot(hd));
      if (off.length() > 1e-3 ? palm.dot(off) < 0 : palm.y > 0) palm.negate(); // curled bind fingers point palm-ward; A-pose palms face down
      palm = palm.addScaledVector(hd, -palm.dot(hd)).normalize();
      return {
        ua: dir(`upperarm_${x}`, `lowerarm_${x}`), fa: dir(`lowerarm_${x}`, `hand_${x}`), hd, palm,
        a: P(`lowerarm_${x}`).distanceTo(P(`upperarm_${x}`)), b: P(`hand_${x}`).distanceTo(P(`lowerarm_${x}`)), fingers: fingers(x),
      };
    };
    this.rest = { l: side('l'), r: side('r') };
  }

  /** Start an arm gesture (from a speech cue). It takes over once it outweighs the running one. */
  trigger(kind: BodyGesture) {
    this.gestures.push({ kind, t0: this.t });
  }

  update(i: BodyInputs) {
    const { t, dt } = i;
    this.t = t;
    const k = (tau: number) => 1 - Math.exp(-dt / tau);
    const P = POSTURE[i.emotion] ?? POSTURE.neutral, e = i.emoK;
    const listening = i.state === 'listening' ? 1 : 0;
    this.posture.chest += (P.chest * e - this.posture.chest) * k(0.6);
    this.posture.shoulders += (P.shoulders * e - this.posture.shoulders) * k(0.4);
    this.posture.lean += (P.lean * e + 1.5 * listening - this.posture.lean) * k(0.8);
    this.talk += ((i.speaking ? 1 : 0) - this.talk) * k(i.speaking ? 0.6 : 1.2);

    // Weight shift every 6-14 s (idle people never stand perfectly still).
    if (t > this.nextShift) { this.shiftGoal = rand(-1, 1); this.nextShift = t + rand(6, 14); }
    this.shift += (this.shiftGoal - this.shift) * k(1.5);

    // Held poses: on entering listening/thinking, sometimes settle into one after a moment; drop it on leaving.
    const h = this.hold;
    if (i.state !== h.state) {
      h.state = i.state; h.since = t;
      h.pose = i.state === 'listening' && Math.random() < 0.6 ? 'clasp' : i.state === 'thinking' && Math.random() < 0.55 ? 'chin' : null;
    }
    const holdOn = !!h.pose && t - h.since > (h.pose === 'chin' ? 0.6 : 1.5) && !i.speaking;
    h.w += ((holdOn ? 1 : 0) - h.w) * k(holdOn ? 0.45 : 0.35);
    if (holdOn) h.last = h.pose;

    // Speech beats: a small hand lift on loudness onsets, alternating hands, 1.4-3 s apart (not during a gesture).
    this.gestures = this.gestures.filter(g => t - g.t0 < DURATION[g.kind]);
    const rise = i.level - this.lastLevel; this.lastLevel = i.level;
    if (i.speaking && rise > 0.25 && t > this.nextBeat && !this.gestures.length) {
      this.side = Math.random() < 0.7 ? (-this.side as 1 | -1) : this.side;
      this.beats.push({ t0: t, side: this.side, amp: rand(0.6, 1) * P.energy * (0.7 + 0.3 * i.level), both: Math.random() < 0.2 });
      this.nextBeat = t + rand(1.4, 3);
    }
    this.beats = this.beats.filter(b => t - b.t0 < 1.6);
    const beatRaw = (side: 1 | -1) => this.beats.reduce((a, b) => a + (b.side === side || b.both ? b.amp * env(t - b.t0, 0.22, 0.35, 0.9) : 0), 0);

    // Which pose each arm wants now: a cued gesture first, else the held state pose.
    const want: Record<'l' | 'r', { w: number; pose: Pose | null; u: number }> = { l: { w: 0, pose: null, u: 0 }, r: { w: 0, pose: null, u: 0 } };
    for (const g of this.gestures) {
      const u = t - g.t0, w = env(u, 0.4, DURATION[g.kind] - 0.95, 0.55);
      for (const x of ['l', 'r'] as const) if ((!RIGHT_ONLY.has(g.kind) || x === 'r') && w >= want[x].w) want[x] = { w, pose: g.kind, u };
    }
    if (h.last) for (const x of ['l', 'r'] as const) if ((!RIGHT_ONLY.has(h.last) || x === 'r') && h.w > want[x].w) want[x] = { w: h.w, pose: h.last, u: t - h.since };

    const br = Math.sin(i.breath); // -1..1
    const sway = 0.5 * Math.sin(t * 0.23) + 0.3 * Math.sin(t * 0.61 + 1.3);
    const d: Partial<Record<PosedBone, THREE.Quaternion>> = {};
    this.shrugTilt += ((this.arm.l.kind === 'shrug' ? this.arm.l.w : 0) - this.shrugTilt) * k(0.15);

    // Spine: lean, emotion chest, breathing, weight shift, a little of the head's turn.
    d.pelvis = euler(0, 0.6 * this.shift, 1.2 * this.shift);
    d.spine_01 = euler(-0.5 * this.posture.lean, 0.3 * sway, -0.8 * this.shift);
    d.spine_02 = euler(-0.5 * this.posture.lean + 0.4 * this.posture.chest, 0.06 * i.head.y + 0.4 * sway, -0.4 * this.shift);
    d.spine_03 = euler(0.6 * this.posture.chest + 0.5 * br, 0.08 * i.head.y, 0);
    // Neck carries ~35% of the head motion, the head the rest; small counter-lean keeps the gaze level.
    d.neck_01 = euler(0.35 * i.head.x + 0.5 * this.posture.lean, 0.35 * i.head.y, 0.35 * i.head.z);
    d.head = euler(0.65 * i.head.x, 0.55 * i.head.y, 0.65 * i.head.z + 4 * this.shrugTilt);

    // Pass 1: torso + clavicles, to find where the shoulders are this frame; then each arm's goal and weight.
    const clav = (s: 1 | -1, extra: number, beat: number) => rot(Z, s * (0.4 * (br + 1) + this.posture.shoulders + 1.2 * beat + extra));
    d.clavicle_l = clav(1, (this.arm.l.goal?.clav ?? 0) * this.arm.l.w, beatRaw(1) * (1 - this.arm.l.w));
    d.clavicle_r = clav(-1, (this.arm.r.goal?.clav ?? 0) * this.arm.r.w, beatRaw(-1) * (1 - this.arm.r.w));
    this.body.pose(d);
    const W = (n: string) => this.body.bones[n].getWorldPosition(new THREE.Vector3());
    const k0 = this.body.root.scale.x, L = (this.rest.r.a + this.rest.r.b) * k0;
    const chest = W('spine_03'), head = W('head'), pelvis = W('pelvis');
    for (const s of [1, -1] as const) {
      const x = s > 0 ? 'l' : 'r', A = this.arm[x], wx = want[x];
      A.w += (wx.w - A.w) * k(0.1);
      if (!wx.pose) { if (A.w < 0.002) { A.goal = null; A.kind = null; } continue; }
      const fresh = goal(wx.pose, s, { sh: W(`upperarm_${x}`), chest, head, pelvis, L }, wx.u);
      // Pose handover: crossfade from where the arm was (snapping the goal made the hand jump).
      if (wx.pose !== A.kind) { A.from = A.goal && A.w > 0.02 ? A.goal : null; A.kind = wx.pose; A.fade = 0; }
      A.fade = Math.min(1, A.fade + dt / 0.6);
      A.goal = A.from ? mixGoal(A.from, fresh, smooth(A.fade)) : fresh;
    }

    // Rotation already applied to the shoulders by the spine (child world = D_child * D_parent * ... * rest).
    const torso = d.spine_03!.clone().multiply(d.spine_02!).multiply(d.spine_01!).multiply(d.pelvis!);
    const DOWN = V(0, -1, 0), body = this.body;
    const push = (p: THREE.Vector3, r: number) => body.pushOut(p, r);
    for (const s of [1, -1] as const) {
      const sfx = s > 0 ? 'l' : 'r', R = this.rest[sfx], A = this.arm[sfx];
      const gw = A.goal ? A.w : 0, b = beatRaw(s) * (1 - gw);
      const acc = d[`clavicle_${sfx}`]!.clone().multiply(torso);
      const S = W(`upperarm_${sfx}`), a = R.a * k0, bl = R.b * k0;
      // Default: arms aim at absolute directions (gravity-like): the upper arm hangs ~8° out from the body, swinging
      // forward a little while talking and on beats; the forearm bends forward from it (relaxed 12°, ~55° on beats).
      const fwd = 6 * this.talk + 10 * b + 1.5 * Math.sin(t * 0.5 + s);
      const ua0 = DOWN.clone().applyQuaternion(rot(Z, s * (8 + 1.5 * b))).applyQuaternion(rot(X, -fwd));
      const bend = 12 + 20 * this.talk + 28 * b;
      const fa0 = ua0.clone().applyQuaternion(rot(X, -bend)).applyQuaternion(rot(Z, -s * (4 + 6 * this.talk))); // hands drift inward
      let hdDir = fa0.clone().applyQuaternion(rot(X, 6));
      let palm = V(-s, 0, 0.25).normalize().applyAxisAngle(hdDir, s * 25 * b * D2R); // toward the thigh; turns up a bit on a beat
      let curlK = 1 - 0.55 * b;
      // Everything below works on positions: the wrist target, blended between the hanging arm and the gesture,
      // then kept out of the body, then reached with two-bone IK.
      const E0 = S.clone().addScaledVector(ua0, a);
      // Elbow hint: where the hanging arm's elbow is (IK reproduces that arm exactly), leaning a little outward.
      let target = E0.clone().addScaledVector(fa0, bl), pole = E0.clone().sub(S).addScaledVector(V(s, 0, -0.5), 0.15).normalize();
      if (gw > 0.001 && A.goal) {
        const G = A.goal;
        target.lerp(G.target, gw); pole = mix(pole, G.pole.clone().normalize(), gw);
        const ori = oriOf(hdDir, palm).slerp(G.ori ?? oriOf(G.hand, G.palm), gw);
        hdDir = V(1, 0, 0).applyQuaternion(ori); palm = V(0, 1, 0).applyQuaternion(ori);
        curlK = curlK * (1 - gw) + G.curl * gw;
      }
      // Collision: wrist, knuckles, forearm and elbow stay outside the torso/hips outline (+ limb radius).
      let ik = solveArm(S, target, a, bl, pole);
      // Fixed passes, every push applied every pass (no branches, so the result changes continuously).
      for (let it = 0; it < 3; it++) {
        target = push(target, CLEAR.wrist);
        const tip = target.clone().addScaledVector(hdDir, 0.09 * k0);
        target.add(push(tip, CLEAR.knuckle).sub(tip));
        ik = solveArm(S, target, a, bl, pole);
        const E = S.clone().addScaledVector(ik.ua, a), mid = E.clone().lerp(target, 0.5), um = S.clone().lerp(E, 0.5);
        target.addScaledVector(push(mid, CLEAR.fore).sub(mid), 2);
        const dE = push(E, CLEAR.elbow).sub(E).add(push(um, CLEAR.upper).sub(um).multiplyScalar(2));
        pole = E.add(dE).sub(S).normalize(); // swing the elbow out of the body
      }
      ik = solveArm(S, target, a, bl, pole);
      const uaDir = ik.ua, faDir = ik.fa;
      const ua = new THREE.Quaternion().setFromUnitVectors(R.ua.clone().applyQuaternion(acc), uaDir);
      d[`upperarm_${sfx}`] = ua;
      const accF = ua.clone().multiply(acc);
      const fa = new THREE.Quaternion().setFromUnitVectors(R.fa.clone().applyQuaternion(accF), faDir);
      // Hand: full orientation (direction + palm normal). The forearm takes 40% of the twist about its own axis,
      // so turning the palm up doesn't wring the wrist (no twist bones in this rig).
      const accH0 = fa.clone().multiply(accF);
      let nT = palm.clone().addScaledVector(hdDir, -palm.dot(hdDir));
      if (nT.length() < 0.2 && A.palm) nT = A.palm.clone().addScaledVector(hdDir, -A.palm.dot(hdDir)); // palm along the hand: keep last
      nT.normalize(); A.palm = nT.clone();
      const h0 = R.hd.clone().applyQuaternion(accH0), n0 = R.palm.clone().applyQuaternion(accH0);
      const full = frameRotation(h0, n0, hdDir, nT), swing = new THREE.Quaternion().setFromUnitVectors(h0, hdDir);
      // Twist angle, unwrapped against last frame (it wraps at ±180°, which spun the forearm half a turn).
      let tw = twistAngle(swing.clone().invert().multiply(full), h0);
      while (tw - A.twist > Math.PI) tw -= 2 * Math.PI;
      while (tw - A.twist < -Math.PI) tw += 2 * Math.PI;
      A.twist = tw;
      d[`lowerarm_${sfx}`] = fa.clone().premultiply(new THREE.Quaternion().setFromAxisAngle(faDir, 0.4 * THREE.MathUtils.clamp(tw, -2.4, 2.4)));
      const accH = d[`lowerarm_${sfx}`]!.clone().multiply(accF);
      const hq = frameRotation(R.hd.clone().applyQuaternion(accH), R.palm.clone().applyQuaternion(accH), hdDir, nT);
      d[`hand_${sfx}`] = hq;
      // Fingers aim at absolute directions too (bind poses have them spread): together, curling toward the palm,
      // joint by joint; a beat opens them a little, gestures set their own curl. Thumb rests along the index.
      const curlAxis = new THREE.Vector3().crossVectors(hdDir, nT).normalize();
      const accHand = hq.clone().multiply(accH);
      for (const f of FINGERS) {
        const curl = (f === 'thumb' ? [10, 15, 15] : f === 'index' ? [14, 20, 14] : f === 'middle' ? [17, 24, 16] : f === 'ring' ? [20, 27, 18] : [23, 30, 20]).map(c => c * curlK);
        const base = f === 'thumb' ? hdDir.clone().addScaledVector(nT, 0.3).add(V(0, 0, 0.1 * (1 - gw))).normalize() : hdDir.clone();
        if (f !== 'thumb') base.applyAxisAngle(nT, -s * (f === 'index' ? -3 : f === 'ring' ? 3 : f === 'pinky' ? 6 : 0) * D2R); // slight fan
        let accFg = accHand, ang = 0;
        for (let j = 0; j < 3; j++) {
          ang += curl[j];
          const aim = base.clone().applyAxisAngle(curlAxis, ang * D2R);
          const q = new THREE.Quaternion().setFromUnitVectors(R.fingers[f][j].clone().applyQuaternion(accFg), aim);
          d[`${f}_0${j + 1}_${sfx}` as PosedBone] = q;
          accFg = q.clone().multiply(accFg);
        }
      }
    }
    this.body.pose(d, k(0.045));
  }
}
