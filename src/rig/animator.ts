// Drives the avatar every frame: idle life (blinks, saccades, micro head motion, breathing),
// emotions and gestures from conversation cues, and lip sync from the speech module.
import * as THREE from 'three';
import type { Avatar } from '../avatar/avatar';
import type { AvatarCue, ConvState, Emotion, Gesture, MouthState, Viseme } from '../types';
import { SHAPES, type Shape, type ShapeWeights } from './rig';
import { BODY_GESTURES, BodyMotion, type BodyGesture } from './bodyMotion';

const EMOTIONS: Record<Emotion, { w: ShapeWeights; head?: [number, number, number] }> = {
  neutral: { w: {} },
  happy: { w: { mouthSmileL: 0.6, mouthSmileR: 0.6, cheekSquintL: 0.45, cheekSquintR: 0.45, eyeSquintL: 0.25, eyeSquintR: 0.25 }, head: [1.5, 0, 0] },
  sad: { w: { mouthFrownL: 0.45, mouthFrownR: 0.45, browInnerUp: 0.7, eyeSquintL: 0.1, eyeSquintR: 0.1 }, head: [-4, 0, 1.5] },
  surprised: { w: { browInnerUp: 0.8, browOuterUpL: 0.8, browOuterUpR: 0.8, eyeWideL: 0.7, eyeWideR: 0.7, jawOpen: 0.15 }, head: [2.5, 0, 0] },
  angry: { w: { browDownL: 0.75, browDownR: 0.75, noseSneerL: 0.35, noseSneerR: 0.35, eyeSquintL: 0.35, eyeSquintR: 0.35, mouthFrownL: 0.2, mouthFrownR: 0.2 }, head: [-2, 0, 0] },
  thinking: { w: { browDownR: 0.35, browOuterUpL: 0.4, mouthPucker: 0.12, eyeSquintL: 0.12, eyeSquintR: 0.12 }, head: [1.5, 4, -3] },
  curious: { w: { browOuterUpL: 0.5, browInnerUp: 0.3, mouthSmileL: 0.1, mouthSmileR: 0.1 }, head: [0, 0, 6] },
  concerned: { w: { browInnerUp: 0.55, browDownL: 0.2, browDownR: 0.2, mouthFrownL: 0.2, mouthFrownR: 0.2 }, head: [-2, 0, 2] },
};

/** Overall size of speech mouth motion relative to the articulated viseme poses below. */
const SPEECH_GAIN = 0.6;
// Viseme -> mouth shapes (jawOpen is further modulated by loudness).
const VISEME_SHAPES: Record<Viseme, ShapeWeights> = {
  sil: {},
  PP: { mouthClose: 0.9, jawOpen: 0.06 },
  FF: { mouthRollLower: 0.6, upperLipUp: 0.2, jawOpen: 0.1 },
  TH: { jawOpen: 0.15, mouthStretch: 0.1 },
  DD: { jawOpen: 0.22, mouthStretch: 0.12 },
  kk: { jawOpen: 0.26, mouthStretch: 0.15 },
  CH: { jawOpen: 0.15, mouthFunnel: 0.45, mouthPucker: 0.2 },
  SS: { jawOpen: 0.08, mouthStretch: 0.35 },
  nn: { jawOpen: 0.15, mouthStretch: 0.08 },
  RR: { jawOpen: 0.16, mouthFunnel: 0.3 },
  aa: { jawOpen: 0.62, mouthStretch: 0.08, lowerLipDown: 0.08 },
  E: { jawOpen: 0.36, mouthStretch: 0.3, upperLipUp: 0.04 },
  I: { jawOpen: 0.18, mouthStretch: 0.42, upperLipUp: 0.03 },
  O: { jawOpen: 0.4, mouthFunnel: 0.65, mouthPucker: 0.15 },
  U: { jawOpen: 0.14, mouthPucker: 0.85, mouthFunnel: 0.2 },
};

interface ActiveGesture { kind: Gesture; t0: number; amp: number }
const rand = (a: number, b: number) => a + Math.random() * (b - a);

export class Animator {
  getMouth: () => MouthState = () => ({ speaking: false, level: 0, visemes: {} });
  /** World point the avatar looks at when attentive (usually the camera / the user). */
  lookTarget = new THREE.Vector3(0, 0, 60);
  state: ConvState = 'idle';

  private t = 0;
  private cur: Record<Shape, number> = Object.fromEntries(SHAPES.map(s => [s, 0])) as Record<Shape, number>;
  private emotion: Emotion = 'neutral';
  private emotionAmt = 0;
  private emotionUntil = 0;
  private gestures: ActiveGesture[] = [];
  private nextBlink = 1.5;
  private blinkT0 = -10;
  private doubleBlink = false;
  private nextSaccade = 0.5;
  private saccade = new THREE.Vector2();
  private saccadeCur = new THREE.Vector2();
  private headCur = new THREE.Vector3();
  private phases = Array.from({ length: 6 }, () => Math.random() * 100);
  private lastLevel = 0;
  private nextBeat = 0;
  private mouthCur: Partial<Record<Shape, number>> = {};

  avatar: Avatar;
  constructor(avatar: Avatar) { this.avatar = avatar; }

  cue(c: AvatarCue) {
    if (c.emotion) this.setEmotion(c.emotion, c.intensity ?? 0.8, 4.5);
    for (const g of c.gestures ?? []) this.gesture(g);
  }
  setEmotion(e: Emotion, amount = 0.8, seconds = 4) {
    this.emotion = e; this.emotionAmt = amount; this.emotionUntil = this.t + seconds;
  }
  gesture(kind: Gesture, amp = 1) {
    if ((BODY_GESTURES as readonly string[]).includes(kind)) {
      // Arm gestures go to the body; the face joins in (a shrug lifts the brows), and without a body the face
      // part is all there is.
      if (kind === 'shrug') { this.gestures.push({ kind: 'browRaise', t0: this.t, amp: 0.6 * amp }); this.gestures.push({ kind: 'tilt', t0: this.t, amp: 0.6 * amp }); }
      if (kind === 'wave' && !this.avatar.body) this.gestures.push({ kind: 'nod', t0: this.t, amp: 0.5 * amp });
      if (this.avatar.body && this.bodyMotion?.body !== this.avatar.body) this.bodyMotion = new BodyMotion(this.avatar.body);
      this.bodyMotion?.trigger(kind as BodyGesture);
      return;
    }
    this.gestures.push({ kind, t0: this.t, amp });
  }

  update(dt: number) {
    this.t += dt;
    const t = this.t;
    const mouth = this.getMouth();
    const target: Record<string, number> = {};
    const add = (w: ShapeWeights, k = 1) => { for (const [s, v] of Object.entries(w)) target[s] = (target[s] ?? 0) + (v ?? 0) * k; };

    // Emotion (fades back to neutral after its hold time).
    const emoK = this.emotionAmt * (t < this.emotionUntil ? 1 : Math.max(0, 1 - (t - this.emotionUntil) / 1.2));
    // While talking, the mouth part of an emotion is held lightly (a full smile plus articulation bared both rows
    // of teeth); eyes and brows keep the full expression.
    for (const [sh, v] of Object.entries(EMOTIONS[this.emotion].w)) add({ [sh]: v }, emoK * (mouth.speaking && sh.startsWith('mouth') ? 0.45 : 1));
    if (this.state === 'listening') add({ mouthSmileL: 0.08, mouthSmileR: 0.08, browInnerUp: 0.06 });
    if (this.state === 'thinking') add({ browDownR: 0.15, browOuterUpL: 0.15 });
    // Faint idle brow life.
    add({ browInnerUp: 0.04 * Math.max(0, Math.sin(t * 0.23 + this.phases[5])) });

    // Gestures (some drive the face, others the head - handled below).
    const headG = new THREE.Vector3();
    this.gestures = this.gestures.filter(g => {
      const u = t - g.t0;
      switch (g.kind) {
        case 'nod': if (u > 1.0) return false; headG.x += -3.5 * g.amp * Math.sin(u * Math.PI * 2 / 0.5) * Math.exp(-u * 2.2) * Math.min(1, u * 8); break;
        case 'shake': if (u > 1.3) return false; headG.y += 5 * g.amp * Math.sin(u * Math.PI * 2 / 0.55) * Math.exp(-u * 1.8) * Math.min(1, u * 8); break;
        case 'tilt': if (u > 2.2) return false; headG.z += 4 * g.amp * env(u, 0.35, 1.4, 0.45); break;
        case 'browRaise': if (u > 1.4) return false; add({ browInnerUp: 0.4, browOuterUpL: 0.35, browOuterUpR: 0.35, eyeWideL: 0.1, eyeWideR: 0.1 }, g.amp * env(u, 0.15, 0.8, 0.4)); headG.x += 1 * env(u, 0.2, 0.8, 0.4); break;
        case 'lookAway': if (u > 1.6) return false; this.saccade.set(0.35 * Math.sign(Math.sin(g.t0 * 7)), 0.15); break;
        default: return false;
      }
      return true;
    });

    // Lip sync: visemes -> shapes; loudness scales jaw opening. Smile is reduced while rounding lips.
    const mouthW: Partial<Record<Shape, number>> = {};
    for (const [v, k] of Object.entries(mouth.visemes)) {
      for (const [s, x] of Object.entries(VISEME_SHAPES[v as Viseme])) mouthW[s as Shape] = (mouthW[s as Shape] ?? 0) + (x ?? 0) * (k ?? 0);
    }
    // Conversational speech moves the mouth far less than the viseme poses (which are the clearly articulated,
    // isolated sound): scale everything down.
    for (const s in mouthW) if (s !== 'mouthClose') mouthW[s as Shape]! *= SPEECH_GAIN; // closure must stay complete
    // Loudness opens/closes the jaw within each syllable (stressed vs weak syllables); mean size stays as before.
    if (mouthW.jawOpen !== undefined) mouthW.jawOpen *= 0.6 + 0.6 * Math.min(1, mouth.level);
    // Light extra smoothing so the mouth never snaps.
    for (const s of SHAPES) {
      const a = mouthW[s] ?? 0, b = this.mouthCur[s] ?? 0;
      const tau = s === 'mouthClose' ? (a > b ? 0.015 : 0.05) : a > b ? 0.045 : 0.07; // lips seal fast on ㅁ/ㅂ/ㅍ
      this.mouthCur[s] = b + (a - b) * (1 - Math.exp(-dt / tau));
    }

    // Blinks: 2-6 s apart (more often while talking), ~150 ms, occasional double blink.
    if (t > this.nextBlink) {
      this.blinkT0 = t;
      this.doubleBlink = Math.random() < 0.15;
      this.nextBlink = t + (mouth.speaking ? rand(1.8, 4) : rand(2.5, 6)) + (this.doubleBlink ? 0.35 : 0);
    }
    const blink = Math.max(blinkCurve(t - this.blinkT0), this.doubleBlink ? blinkCurve(t - this.blinkT0 - 0.3) : 0);

    // Saccades / gaze.
    if (t > this.nextSaccade) {
      const away = this.state === 'thinking' ? 0.5 : 0.08;
      this.saccade.set(rand(-1, 1) * 0.06 + (Math.random() < away ? rand(-0.35, 0.35) : 0), rand(-1, 1) * 0.04 + (this.state === 'thinking' ? 0.18 : 0));
      this.nextSaccade = t + rand(0.5, 2.6);
    }
    this.saccadeCur.lerp(this.saccade, 1 - Math.exp(-dt / 0.03)); // saccades are fast
    const look = this.lookTarget.clone();
    const dist = look.length() || 60;
    look.x += this.saccadeCur.x * dist; look.y += this.saccadeCur.y * dist;
    const gazePitch = this.avatar.lookAt(look);
    // Upper lids follow the eyeball's actual vertical rotation (lids drop when looking down, lift looking up).
    const gazeDown = THREE.MathUtils.clamp(-gazePitch / 0.35, -1, 1) * 0.6;
    add({ eyeBlinkL: Math.max(0, gazeDown) * 0.35, eyeBlinkR: Math.max(0, gazeDown) * 0.35, eyeWideL: Math.max(0, -gazeDown) * 0.4, eyeWideR: Math.max(0, -gazeDown) * 0.4 });

    // Smooth face toward target, then blink on top (blink must not be smoothed away).
    for (const s of SHAPES) {
      const goal = Math.min(1, Math.max(0, target[s] ?? 0));
      this.cur[s] += (goal - this.cur[s]) * (1 - Math.exp(-dt / 0.12));
    }
    // Speech shapes are already smoothed: add them on top. Rounded lips suppress the smile.
    const rounding = Math.min(0.7, (this.mouthCur.mouthPucker ?? 0) + (this.mouthCur.mouthFunnel ?? 0));
    const out: ShapeWeights = {};
    for (const s of SHAPES) {
      const face = s === 'mouthSmileL' || s === 'mouthSmileR' ? this.cur[s] * (1 - rounding) : this.cur[s];
      out[s] = Math.min(1, Math.max(0, face + (this.mouthCur[s] ?? 0)));
    }
    out.eyeBlinkL = Math.min(1, (out.eyeBlinkL ?? 0) + blink);
    out.eyeBlinkR = Math.min(1, (out.eyeBlinkR ?? 0) + blink);
    // mouthClose only cancels jaw opening; more than jawOpen would push the lower lip through the upper.
    // During a bilabial (PP), seal against whatever jaw opening the neighbouring vowels and emotion leave.
    const pp = Math.min(1, (mouth.visemes.PP ?? 0) * 1.6);
    // A slight press past exact cancellation (~0.6 mm at the lips) so the resting sliver doesn't show the teeth.
    out.mouthClose = Math.min(Math.max(out.mouthClose ?? 0, (out.jawOpen ?? 0) * pp + 0.025 * pp), (out.jawOpen ?? 0) + 0.025 * pp);
    // Smile/stretch/lip raise also part the lips (a captured personal smile shows teeth); real lips still seal on
    // ㅁ/ㅂ/ㅍ mid-smile, so ease those off for the closure.
    for (const sh of ['mouthSmileL', 'mouthSmileR', 'mouthStretch', 'upperLipUp', 'lowerLipDown'] as const) out[sh] = (out[sh] ?? 0) * (1 - 0.9 * pp);
    this.avatar.setWeights(out);
    this.avatar.mouth?.update(mouth.visemes, out.jawOpen ?? 0, dt);

    // Head: idle drift + breathing + speech beats + emotion posture + gestures.
    const p = this.phases;
    const idle = new THREE.Vector3(
      1.1 * Math.sin(t * 0.31 + p[0]) + 0.5 * Math.sin(t * 0.73 + p[1]),
      1.4 * Math.sin(t * 0.21 + p[2]) + 0.6 * Math.sin(t * 0.57 + p[3]),
      0.7 * Math.sin(t * 0.17 + p[4]),
    );
    if (mouth.speaking) {
      // Beat gestures: small nods on loudness onsets, rate-limited.
      const rise = mouth.level - this.lastLevel;
      if (rise > 0.3 && t > this.nextBeat) { this.gestures.push({ kind: 'nod', t0: t, amp: 0.3 }); this.nextBeat = t + rand(1.8, 3.5); }
      idle.x += 0.35 * mouth.level; // slight lift with voice; more read as bobbing on every syllable
    }
    this.lastLevel = mouth.level;
    const post = EMOTIONS[this.emotion].head ?? [0, 0, 0];
    const goal = idle.add(new THREE.Vector3(post[0], post[1], post[2]).multiplyScalar(emoK)).add(headG);
    if (this.state === 'listening') goal.z += 2.5;
    this.headCur.lerp(goal, 1 - Math.exp(-dt / 0.15));
    this.avatar.setHeadPose(this.headCur.x, this.headCur.y, this.headCur.z, 0.04 * Math.sin(t * 1.6)); // + breathing lift
    if (this.avatar.body) {
      if (this.bodyMotion?.body !== this.avatar.body) this.bodyMotion = new BodyMotion(this.avatar.body);
      this.bodyMotion.update({ t, dt, speaking: mouth.speaking, level: mouth.level, emotion: this.emotion, emoK, state: this.state, head: this.headCur, breath: t * 1.6 });
    }
  }
  private bodyMotion: BodyMotion | null = null;
}

const blinkCurve = (u: number) => (u < 0 ? 0 : u < 0.06 ? u / 0.06 : u < 0.09 ? 1 : u < 0.2 ? 1 - (u - 0.09) / 0.11 : 0);
/** Attack / hold / release envelope. */
const env = (u: number, a: number, h: number, r: number) => (u < a ? u / a : u < a + h ? 1 : Math.max(0, 1 - (u - a - h) / r));
