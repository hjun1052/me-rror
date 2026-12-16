// Body motion check (needs `npm run dev`): drives the animator at a fixed 60 fps through a seeded mix of gestures,
// conversation states and speech, and reports
//  - clipping: how deep elbows / forearms / wrists / knuckles go into the torso (cm), and how often (> 1 cm)
//  - jumps: largest second difference of joint positions per frame (cm; smooth motion stays well under 1) and the
//    largest per-frame hand rotation (deg).
// Usage: node scripts/eval-body.mjs [http://localhost:5173] [seconds]
import { chromium } from 'playwright';

const url = process.argv[2] ?? 'http://localhost:5173';
const secs = +(process.argv[3] ?? 60);
const AVATARS = (process.env.AVATARS ?? 'Male_Adult_08,Male_Adult_07,Female_Adult_11,Female_Adult_02').split(',');

const browser = await chromium.launch({ channel: 'chromium', args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage();
page.on('pageerror', e => console.log('[pageerror]', e.message));
await page.goto(`${url}/?replay=${encodeURIComponent("/test/realface/user-scan.json")}`);
const ok = await page.waitForFunction(() => !!window.__merror?.avatar?.body, null, { timeout: 90000 }).then(() => true).catch(() => false);
if (!ok) { console.log('no body loaded (open the app once and enable the body?)'); await browser.close(); process.exit(1); }

const rows = [];
for (const id of AVATARS) {
  const r = await page.evaluate(async ({ id, secs }) => {
    const M = window.__merror, a = M.anim, av = M.avatar;
    await av.setBody({ gender: id.startsWith('Female') ? 'female' : 'male', avatar: id, heightCm: 172 });
    let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
    const realRandom = Math.random; Math.random = rnd;
    const orig = a.__origUpdate ?? a.update.bind(a); a.__origUpdate = orig; a.update = () => {};
    let speaking = false, t = 0;
    a.getMouth = () => ({ speaking, level: speaking ? Math.max(0, Math.sin(t * 9)) * ((t % 2.3) < 1.6 ? 1 : 0) : 0, visemes: speaking ? { aa: 0.3 } : {} });
    const b = () => av.body, V = n => b().bones[n].getWorldPosition(new av.head.position.constructor());
    const Q = n => b().bones[n].getWorldQuaternion(new av.head.quaternion.constructor());
    const pts = { elbow: ['lowerarm', 0.035], wrist: ['hand', 0.025], knuckle: ['middle_01', 0.012] };
    const hist = {}; let maxJ = 0, maxJAt = '', maxRot = 0, rotAt = '';
    const clip = { elbow: [0, 0], forearm: [0, 0], wrist: [0, 0], knuckle: [0, 0] };
    const prevQ = {}, prevSt = {}, prevFa = {}, prevUa = {};
    let next = 1, log = [];
    const N = Math.round(secs * 60);
    for (let f = 0; f < N; f++) {
      t = f / 60;
      if (t >= next) {
        const x = rnd(), acts = ['wave', 'shrug', 'openPalms', 'handOnChest', 'listening', 'thinking', 'idle', 'speak', 'quiet'];
        const act = acts[Math.floor(x * acts.length)];
        if (['listening', 'thinking', 'idle'].includes(act)) { a.state = act; speaking = false; }
        else if (act === 'speak') { a.state = 'speaking'; speaking = true; }
        else if (act === 'quiet') speaking = false;
        else a.gesture(act);
        log.push(`${t.toFixed(1)}:${act}`);
        next = t + 0.6 + rnd() * 2.4;
      }
      orig(1 / 60);
      for (const s of ['l', 'r']) {
        for (const [k, [bone, rad]] of Object.entries(pts)) {
          const p = V(`${bone}_${s}`), key = k + s, h = hist[key] ?? (hist[key] = []);
          h.push(p); if (h.length > 3) h.shift();
          if (h.length === 3) { const j = h[2].clone().sub(h[1]).sub(h[1].clone().sub(h[0])).length(); if (j > maxJ && f > 30) { maxJ = j; maxJAt = `${key} t=${t.toFixed(2)} ${log.slice(-2).join(' ')}`; } }
          const d = b().pushOut(p, rad).distanceTo(p); if (d > clip[k][0]) clip[k][0] = d; if (d > 1) clip[k][1]++;
        }
        const m = V(`lowerarm_${s}`).lerp(V(`hand_${s}`), 0.5), dm = b().pushOut(m, 0.03).distanceTo(m);
        if (dm > clip.forearm[0]) clip.forearm[0] = dm; if (dm > 1) clip.forearm[1]++;
        const q = Q(`hand_${s}`); const A = a.bodyMotion?.arm?.[s]; const st = A ? `${A.kind}/w${A.w.toFixed(2)}/f${A.fade.toFixed(2)}/tw${A.twist.toFixed(2)}` : '';
        if (prevQ[s] && f > 30) { const ang = q.angleTo(prevQ[s]) * 180 / Math.PI; if (ang > maxRot) { maxRot = ang; rotAt = `${s} t=${t.toFixed(2)} ${log.slice(-2).join(' ')} prev[${prevSt[s]}] now[${st}] fa=${Q(`lowerarm_${s}`).angleTo(prevFa[s]) * 180 / Math.PI | 0} ua=${Q(`upperarm_${s}`).angleTo(prevUa[s]) * 180 / Math.PI | 0}`; } }
        prevQ[s] = q; prevSt[s] = st; prevFa[s] = Q(`lowerarm_${s}`); prevUa[s] = Q(`upperarm_${s}`);
      }
    }
    a.update = orig; Math.random = realRandom; a.state = 'idle';
    const c = Object.fromEntries(Object.entries(clip).map(([k, [d, n]]) => [k, `${d.toFixed(1)}cm/${n}f`]));
    return { id, ...c, maxJumpCm: +maxJ.toFixed(2), maxJAt, maxHandRotDeg: +maxRot.toFixed(1), rotAt };
  }, { id, secs });
  rows.push(r);
}
console.table(rows.map(({ maxJAt, rotAt, ...r }) => r));
for (const r of rows) console.log(r.id, '| worst jump:', r.maxJAt, '| worst rot:', r.rotAt);
await browser.close();
