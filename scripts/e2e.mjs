// End-to-end check with the synthetic camera: scan -> reconstruct -> preview (+ optional chat).
// Usage: node scripts/e2e.mjs [baseUrl] [outDir] [--chat]
import { chromium } from 'playwright';
import fs from 'fs';
const base = process.argv[2] ?? 'http://localhost:5173';
const out = process.argv[3] ?? 'e2e-out';
const chat = process.argv.includes('--chat');
fs.mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ channel: 'chromium', args: ['--autoplay-policy=no-user-gesture-required', '--use-fake-ui-for-media-stream', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1400, height: 900 } });
page.on('console', m => { if (m.type() === 'error' || m.type() === 'warning') console.log(`[${m.type()}]`, m.text().slice(0, 300)); });
page.on('pageerror', e => console.log('[pageerror]', e.message));
const t0 = Date.now();
const refineArg = process.argv.find(a => a.startsWith('--refine='))?.slice(9);
const srcArg = process.argv.find(a => a.startsWith('--src='))?.slice(6) ?? 'synthetic';
const replayArg = process.argv.find(a => a.startsWith('--replay='))?.slice(9);
await page.goto(replayArg ? `${base}/?replay=${encodeURIComponent(replayArg)}` : `${base}/?auto=${encodeURIComponent(srcArg)}${refineArg ? '&refine=' + refineArg : ''}`);
for (let i = 0; i < 8; i++) { await page.waitForTimeout(8000); await page.screenshot({ path: `${out}/scan-${i}.png` }); if (await page.locator('text=복원 결과').count()) break; }
// Don't wait forever for optional/rare bins: proceed after 120 s of scanning.
if (!(await page.locator('text=3D 복원 중').count()) && !(await page.locator('text=복원 결과').count())) {
  await page.waitForSelector('text=3D 복원 중', { timeout: 60000 }).catch(async () => { console.log('scan incomplete -> proceeding'); await page.getByText('표정 없이 복원').click(); });
}
await page.waitForSelector('text=복원 결과', { timeout: 480000 });
console.log('preview after', ((Date.now() - t0) / 1000).toFixed(1), 's');
console.log(await page.locator('.kv').innerText());
console.log('EARS', JSON.stringify(await page.evaluate(() => (window.__merror.avatar.data.ears ?? []).map(e => ({ side: e.params.side, score: e.score, c: e.params.center.map(x => +x.toFixed(2)), h: +e.params.height.toFixed(2), crop: [e.proj.w, e.proj.h] })))));
const exportArg = process.argv.find(a => a.startsWith('--export='))?.slice(9);
if (exportArg) {
  const [dl] = await Promise.all([page.waitForEvent('download'), page.getByText('디버그용 스캔 파일 내보내기').click()]);
  await dl.saveAs(exportArg); console.log('exported', exportArg, fs.statSync(exportArg).size, 'bytes');
}
const atlas = await page.evaluate(() => {
  const d = window.__merror.avatar.data;
  return { tex: d.texture.toDataURL('image/png'), cov: d.coverage.toDataURL('image/png'), iris: d.irisColor, sclera: d.scleraColor, skin: d.skinColor };
});
for (const k of ['tex', 'cov']) fs.writeFileSync(`${out}/atlas-${k}.png`, Buffer.from(atlas[k].split(',')[1], 'base64'));
console.log('iris', atlas.iris.map(Math.round), 'sclera', atlas.sclera.map(Math.round), 'skin', atlas.skin.map(Math.round));
if ((process.argv.includes('--eval') || process.argv.includes('--atlas-only')) && srcArg === 'synthetic') {
  const ev = await page.evaluate(async () => {
    const { evalShape } = await import('/src/dev/evalShape.ts');
    const a = window.__merror.avatar, d = a.data;
    const geo = a.mesh.geometry, uv = geo.getAttribute('uv'), pos = geo.getAttribute('position');
    const chinY = d.verts[152 * 3 + 1];
    const pick = (region, withDetail) => {
      const out = [];
      for (let i = 0; i < pos.count; i++) {
        const isFace = uv.getX(i) < 0.5;
        const y = pos.getY(i);
        if (region === 'face' ? !isFace : y < chinY - 1) continue;
        const k = withDetail || !d.detail ? 0 : 1;
        out.push(pos.getX(i) - k * (d.detail?.[i * 3] ?? 0), pos.getY(i) - k * (d.detail?.[i * 3 + 1] ?? 0), pos.getZ(i) - k * (d.detail?.[i * 3 + 2] ?? 0));
      }
      return new Float32Array(out);
    };
    const r = {};
    for (const reg of ['face', 'head']) for (const det of [false, true]) r[`${reg}${det ? '+depth' : ''}`] = (await evalShape(pick(reg, det))).recon;
    r.canonicalMeanFace = (await evalShape(d.verts.slice(0, 468 * 3))).canonicalMeanFace;
    r.refine = d.refine;
    return r;
  });
  console.log('SHAPE EVAL (mm):', JSON.stringify(ev));
}
if (process.argv.includes('--compare') || process.argv.includes('--compare-only')) {
  const cmp = await page.evaluate(async () => {
    const { photoCompare } = await import('/src/dev/photoCompare.ts');
    return photoCompare(window.__merror.avatar, window.__lastScan.scanner.keyframes.filter(Boolean));
  });
  cmp.forEach((c, i) => { fs.writeFileSync(`${out}/compare-${i}.jpg`, Buffer.from(c.image.split(',')[1], 'base64')); fs.writeFileSync(`${out}/overlay-${i}.jpg`, Buffer.from(c.overlay.split(',')[1], 'base64')); delete c.image; delete c.overlay; });
  console.log('PHOTO COMPARE:', JSON.stringify(cmp));
  if (process.argv.includes('--compare-only')) { await browser.close(); process.exit(0); }
}
if (process.argv.includes('--atlas-only')) { await browser.close(); process.exit(0); }
await page.waitForTimeout(1500);
const shot = async (name, fn) => { if (fn) await page.evaluate(fn); await page.waitForTimeout(700); await page.locator('.viewer').screenshot({ path: `${out}/${name}.png` }); };
// Body: wait for the default full body, then whole-body, upper-body and side shots.
const hasBody = await page.waitForFunction(() => !!window.__merror?.avatar?.body, null, { timeout: 20000 }).then(() => true).catch(() => false);
console.log('BODY', hasBody, await page.evaluate(() => { const a = window.__merror?.avatar, b = a?.body; if (!b) return null; const V = o => { const v = o.getWorldPosition(new o.position.constructor()); return [v.x, v.y, v.z].map(x => +x.toFixed(1)); };
  const meshes = []; b.root.traverse(o => { if (o.isMesh) { o.geometry.computeBoundingBox(); const bb = o.geometry.boundingBox; meshes.push([o.name, o.type, o.visible, [bb.min.y, bb.max.y].map(x => +x.toFixed(2)), o.material?.type, o.material?.opacity, o.material?.transparent]); } });
  const arm = ['clavicle_l','upperarm_l','lowerarm_l','hand_l','middle_01_l'].map(n => [n, V(b.bones[n])]);
  const restDir = (() => { const q = {}; for (const n of ['upperarm_l','lowerarm_l','hand_l']) { const bn = b.bones[n]; q[n] = [bn.quaternion.x, bn.quaternion.y, bn.quaternion.z, bn.quaternion.w].map(x => +x.toFixed(3)); } return q; })();
  const hb = new a.mesh.position.constructor(); const box = new (window.__merror.view.camera.constructor.prototype.constructor === undefined ? Object : Object)(); a.mesh.geometry.computeBoundingBox(); const bb = a.mesh.geometry.boundingBox; const P = a.headMesh.positions; const chin = P[152*3+1], top = bb.max.y;
  const W = o => o.getWorldPosition(new o.position.constructor());
  const hp = a.headMesh.positions; let topY = -1e9, minX = 1e9, maxX = -1e9; const tmp = new a.head.position.constructor();
  for (let i = 0; i < hp.length / 3; i++) { tmp.set(hp[i*3], hp[i*3+1], hp[i*3+2]); a.mesh.localToWorld(tmp); topY = Math.max(topY, tmp.y); }
  const chinW = a.mesh.localToWorld(new a.head.position.constructor(hp[152*3], hp[152*3+1], hp[152*3+2]));
  const cheekW = [234, 454].map(i => a.mesh.localToWorld(new a.head.position.constructor(hp[i*3], hp[i*3+1], hp[i*3+2])));
  const sh = [W(b.bones.upperarm_l), W(b.bones.upperarm_r)];
  let footY = 1e9; b.root.traverse(o => { if (o.isBone) footY = Math.min(footY, W(o).y); });
  return { proportions: { headHeightCm: +(topY - chinW.y).toFixed(1), faceWidthCm: +cheekW[0].distanceTo(cheekW[1]).toFixed(1), shoulderJointsCm: +sh[0].distanceTo(sh[1]).toFixed(1), topToFloorCm: +(topY - footY).toFixed(1) }, neckSize: b.neckSize, scanNeck: a.data.neckWidth, headS: a.headMesh.radii[1] / 11, headScale: +a.head.scale.x.toFixed(3), headH: +(top - chin).toFixed(1), headW: +(bb.max.x - bb.min.x).toFixed(1), bodyScale: b.root.scale.x, arm, restDir, scale: b.root.scale.x.toFixed(2), rootPos: V(b.root), headBone: V(b.bones.head), pelvis: V(b.bones.pelvis), headGroup: V(a.head), headJointY: b.headJointY, meshes };
}));
if (hasBody) {
  console.log('NECKDIAG', JSON.stringify(await page.evaluate(() => {
    const a = window.__merror.avatar, b = a.body, u = a.neckUniforms, P = a.headMesh.positions, s = a.headMesh.radii[1] / 11;
    const L = i => [P[i*3], P[i*3+1], P[i*3+2]].map(x => +(x / s).toFixed(1));
    const n = b.neck, pa = n.geometry.attributes.position, inv = a.mesh.matrixWorld.clone().invert(), v = new a.head.position.constructor();
    let top = { front: -1e9, back: -1e9, side: -1e9 }, zr = [1e9, -1e9];
    for (let i = 0; i < pa.count; i++) { v.fromBufferAttribute(pa, i).applyMatrix4(n.matrixWorld).applyMatrix4(inv); v.divideScalar(s); zr = [Math.min(zr[0], v.z), Math.max(zr[1], v.z)]; const k = Math.abs(v.x) < 1.5 ? (v.z > -4 ? 'front' : 'back') : 'side'; top[k] = Math.max(top[k], +v.y.toFixed(1)); }
    const tgt = b.uniforms.uSkinRef.value.clone().multiply(b.uniforms.uSkinGain.value); return { target: tgt.getHexString(), ref: b.uniforms.uSkinRef.value.getHexString(), skinColor: a.data.skinColor, s, uNeck: u.uNeck.value.toArray().map(x => +(x / s).toFixed(2)), napeY: +(u.uNapeY.value / s).toFixed(1), chin: L(152), nose: L(1), earL: L(234), neckTop: top, neckZ: zr.map(x => +x.toFixed(1)), f: a.head.scale.x, k: b.root.scale.x, noseOffset: b.noseOffset.toArray(), neckSize: b.neckSize };
  })));
  const frame = (k, x = 0) => `(() => { const v = window.__merror.view; v.frame('${k}', 172); if (${x}) { const t = v.controls.target; const d = v.camera.position.distanceTo(t); v.camera.position.set(t.x + ${x} * d, t.y + 4, t.z); } })()`;
  await shot('body-full', frame('full'));
  await shot('body-side', frame('full', 1));
  await shot('body-upper', frame('upper'));
  const orbit = (deg, dist, dy) => `(() => { const v = window.__merror.view; v.frame('upper', 172); const t = v.controls.target; t.y += ${dy}; const a = ${deg} * Math.PI / 180; v.camera.position.set(t.x + Math.sin(a) * ${dist}, t.y + 3, t.z + Math.cos(a) * ${dist}); })()`;
  const neckShot = (deg, dist, dy) => `(() => { const v = window.__merror.view, a = window.__merror.avatar, P = a.headMesh.positions; const c = a.mesh.localToWorld(new v.camera.position.constructor(P[152*3], P[152*3+1], P[152*3+2])); c.y -= 4; c.z -= 4; v.controls.target.copy(c); const r = ${deg} * Math.PI / 180; v.camera.position.set(c.x + Math.sin(r) * ${dist}, c.y + ${dy}, c.z + Math.cos(r) * ${dist}); })()`;
  await shot('neck-front', neckShot(0, 38, -4));
  await shot('neck-34', neckShot(40, 38, -4));
  await shot('neck-side', neckShot(90, 38, 0));
  await shot('neck-back', neckShot(150, 38, 2));
  await shot('join-front', orbit(0, 70, 12));
  await shot('join-45', orbit(45, 70, 12));
  await shot('join-side', orbit(90, 70, 12));
  await shot('join-back', orbit(160, 70, 12));
  const handShot = (dx, dz) => `(() => { const v = window.__merror.view, b = window.__merror.avatar.body.bones.hand_l; const c = b.getWorldPosition(new v.camera.position.constructor()); c.y -= 5; v.controls.target.copy(c); v.camera.position.set(c.x + ${dx}, c.y + 3, c.z + ${dz}); })()`;
  await shot('hand-side', handShot(45, 5));
  await shot('hand-front', handShot(8, 45));
  // Arm gestures (mid-gesture) and held state poses, front and 3/4.
  const gshot = async (name, setup, wait, view = frame('upper')) => { await page.evaluate(view); await page.evaluate(setup); await page.waitForTimeout(wait); await shot(name); };
  const side34 = orbit(40, 150, -10);
  for (const g of ['wave', 'shrug', 'openPalms', 'handOnChest']) {
    await gshot(`gesture-${g}`, `window.__merror.anim.gesture('${g}')`, g === 'wave' ? 1000 : 900);
    await page.waitForTimeout(1800);
    await gshot(`gesture-${g}-34`, `window.__merror.anim.gesture('${g}')`, g === 'wave' ? 1000 : 900, side34);
    await page.waitForTimeout(1800);
  }
  await gshot('hold-listening', `(() => { const a = window.__merror.anim; a.state = 'listening'; a.update(0.001); a.bodyMotion.hold.pose = 'clasp'; })()`, 3000);
  await shot('hold-listening-34', side34);
  await gshot('hold-thinking', `(() => { const a = window.__merror.anim; a.state = 'thinking'; a.update(0.001); a.bodyMotion.hold.pose = 'chin'; })()`, 2500);
  await shot('hold-thinking-34', side34);
  await page.evaluate(() => { window.__merror.anim.state = 'idle'; });
  await page.waitForTimeout(1500);
  if (process.argv.includes('--body-quick')) { await browser.close(); process.exit(0); }
  await shot('body-upper-talk', `(() => { const a = window.__merror.anim; window.__om = a.getMouth; let t0 = performance.now(); a.getMouth = () => { const u = (performance.now() - t0) / 1000; return { speaking: true, level: 0.5 + 0.5 * Math.max(0, Math.sin(u * 7)), visemes: { aa: 0.4 } }; }; })()`);
  await page.waitForTimeout(1500);
  await shot('body-upper-talk2');
  // Talking with loudness onsets (speech beats -> hand gestures): several frames.
  await page.evaluate(() => { const a = window.__merror.anim, t0 = performance.now(); a.getMouth = () => { const u = (performance.now() - t0) / 1000; const syl = Math.max(0, Math.sin(u * 9)); const phrase = (u % 2.4) < 1.7 ? 1 : 0; return { speaking: true, level: phrase * (0.3 + 0.7 * syl), visemes: { aa: 0.4 * phrase * syl } }; }; });
  await page.evaluate(() => window.__merror.view.frame('upper', 172));
  for (let k = 0; k < 4; k++) { await page.waitForTimeout(650); await shot(`body-beat-${k}`); }
  for (const hs of [0.9, 1.0, 1.1]) {
    await page.evaluate(async hs => { await window.__merror.avatar.setBody({ gender: 'male', avatar: 'Male_Adult_08', heightCm: 172, headScale: hs }); window.__merror.view.frame('upper', 172); }, hs);
    await shot(`headscale-${Math.round(hs * 100)}`);
    await page.evaluate(() => window.__merror.view.frame('full', 172));
    await shot(`headscale-full-${Math.round(hs * 100)}`);
  }
  for (const id of ['Female_Adult_01', 'Female_Adult_02', 'Female_Adult_11', 'Female_Adult_12', 'Female_Adult_13', 'Female_Adult_17', 'Male_Adult_02', 'Male_Adult_07', 'Male_Adult_09', 'Male_Adult_10', 'Male_Adult_20']) {
    const g = id.startsWith('Female') ? 'female' : 'male', h = g === 'female' ? 162 : 175;
    await page.evaluate(async ([g, id, h]) => { await window.__merror.avatar.setBody({ gender: g, avatar: id, heightCm: h }); window.__merror.view.frame('full', h); }, [g, id, h]);
    await shot(`variant-${id}`);
    await page.evaluate(h => window.__merror.view.frame('upper', h), h);
    await shot(`variant-upper-${id}`);
  }
  await page.evaluate(() => { window.__merror.anim.getMouth = window.__om; window.__merror.view.frame('face'); });
}
await shot('front');
await shot('left45', () => { const v = window.__merror.view; v.camera.position.set(40, 1, 45); });
await shot('profile', () => { const v = window.__merror.view; v.camera.position.set(-62, 1, 0); });
await shot('profileL', () => { const v = window.__merror.view; v.camera.position.set(62, 1, 0); });
await shot('back', () => { const v = window.__merror.view; v.camera.position.set(0, 10, -62); });
await shot('eyeclose', () => { const v = window.__merror.view, e = window.__merror.avatar.eyes[1].getWorldPosition(new v.camera.position.constructor()); v.controls.target.copy(e); v.camera.position.set(e.x + 2, e.y - 1.5, e.z + 9); });
// page.evaluate serializes functions without their closure, so pass the offsets as an expression string.
const earShot = (dx, dy, dz) => `(() => { const v = window.__merror.view, e = window.__merror.avatar.root.getObjectByName('earL'); if (!e) return; e.geometry.computeBoundingSphere(); const c = e.localToWorld(e.geometry.boundingSphere.center.clone()); v.controls.target.copy(c); v.camera.position.set(c.x + ${dx}, c.y + ${dy}, c.z + ${dz}); })()`;
await shot('earside', earShot(14, 1, -2));
await shot('earfront', earShot(3, 2, 16));
await shot('earback', earShot(5, 2, -14));
await shot('eyeside', () => { const v = window.__merror.view, e = window.__merror.avatar.eyes[1].getWorldPosition(new v.camera.position.constructor()); v.controls.target.copy(e); v.camera.position.set(e.x - 9, e.y - 2, e.z + 5); });
await shot('eyegaze', () => { const a = window.__merror.anim; a.update = () => {}; for (const e of a.avatar.eyes) e.rotation.set(0.35, -0.45, 0, 'YXZ'); });
await shot('eyegaze2', () => { const a = window.__merror.anim; for (const e of a.avatar.eyes) e.rotation.set(-0.35, 0.45, 0, 'YXZ'); });
await page.evaluate(() => { const v = window.__merror.view, a = window.__merror.avatar; delete window.__merror.anim.update; v.controls.target.copy(a.faceCenter); });
await shot('front2', () => { const v = window.__merror.view; v.camera.position.set(0, 1, 45); });
for (const e of ['happy', 'surprised', 'angry', 'sad']) await shot(`emo-${e}`, `window.__merror.anim.setEmotion('${e}', 1, 3)`);
await shot('jaw', () => { const a = window.__merror.anim; window.__origMouth = a.getMouth; a.setEmotion('neutral', 0, 0); a.getMouth = () => ({ speaking: true, level: 0.8, visemes: { aa: 1 } }); });
await shot('ooh', () => { window.__merror.anim.getMouth = () => ({ speaking: true, level: 0.6, visemes: { U: 1 } }); });
// ㅁ right after a vowel with a smile: lips must seal. Gap = inner-lip midpoints (landmarks 13/14) after morphs.
await shot('mclose', () => { const a = window.__merror.anim; a.setEmotion('happy', 0.7, 5); a.getMouth = () => ({ speaking: true, level: 0.6, visemes: { PP: 0.9, aa: 0.15 } }); });
console.log('LIP GAP (cm, PP):', await page.evaluate(() => {
  const m = window.__merror.avatar.mesh, g = m.geometry, P = g.attributes.position, inf = m.morphTargetInfluences, M = g.morphAttributes.position;
  const at = i => [0, 1, 2].map(c => P.array[i * 3 + c] + M.reduce((s, a, k) => s + a.array[i * 3 + c] * inf[k], 0));
  const u = at(13), l = at(14);
  const names = window.__merror.avatar.shapeNames ?? [];
  const contrib = M.map((a, k) => [names[k] ?? k, +((a.array[13 * 3 + 1] - a.array[14 * 3 + 1]) * inf[k]).toFixed(3)]).filter(x => Math.abs(x[1]) > 0.005);
  return { gap: +(u[1] - l[1]).toFixed(3), rest: +(P.array[13 * 3 + 1] - P.array[14 * 3 + 1]).toFixed(3), contrib };
}));
await page.evaluate(() => { const v = window.__merror.view, a = window.__merror.avatar; const c = a.mesh.localToWorld(new v.camera.position.constructor(...[0, 1, 2].map(k => a.mesh.geometry.attributes.position.array[13 * 3 + k]))); v.controls.target.copy(c); v.camera.position.set(c.x + 3, c.y + 1, c.z + 12); });
await shot('mclose-zoom');
await shot('blink', () => { const a = window.__merror.anim; a.getMouth = () => ({ speaking: false, level: 0, visemes: {} }); a.avatar.setWeights({ eyeBlinkL: 1, eyeBlinkR: 1 }); a.update = () => {}; });
await shot('coverage', async () => { document.querySelector('.kv').parentElement.querySelector('input[type=checkbox]').click(); });
if (chat) {
  await page.evaluate(() => { const a = window.__merror.anim; delete a.update; a.getMouth = window.__origMouth; document.querySelector('.kv')?.parentElement.querySelector('input[type=checkbox]')?.click(); });
  await page.getByText('대화 시작').click();
  await page.waitForTimeout(800);
  const states = [];
  await page.exposeFunction('logState', s => states.push(`${Date.now() - t1}ms ${s}`));
  const t1 = Date.now();
  await page.evaluate(() => { const ev = window.__merror.conv.events; const o = ev.onState, c = ev.onCue;
    ev.onState = s => { window.logState(s); o(s); }; ev.onCue = x => { window.logState('cue ' + JSON.stringify(x)); c(x); }; });
  await page.fill('input[placeholder="메시지 입력"]', '안녕! 너는 누구야? 오늘 기분은 어때?');
  await page.click('button[type=submit]');
  try { await page.waitForFunction(() => document.querySelector('.state-pill')?.textContent?.includes('말하는 중'), null, { timeout: 30000 }); }
  catch (e) { await page.screenshot({ path: `${out}/talk-fail.png` }); console.log('TALK FAIL', states.join(' | '), await page.locator('.chatlog').innerText().catch(() => '')); throw e; }
  const samples = [];
  for (let i = 0; i < 6; i++) {
    await page.waitForTimeout(450);
    samples.push(await page.evaluate(() => { const m = window.__merror.anim.getMouth(); const inf = window.__merror.avatar.mesh.morphTargetInfluences; return { level: +m.level.toFixed(2), vis: Object.fromEntries(Object.entries(m.visemes).map(([k, v]) => [k, +v.toFixed(2)])), jaw: +inf[0].toFixed(2) }; }));
    await page.locator('.viewer').screenshot({ path: `${out}/talk-${i}.png` });
  }
  await page.waitForFunction(() => !document.querySelector('.state-pill')?.textContent?.includes('말하는 중'), null, { timeout: 60000 });
  console.log(states.join('\n'));
  console.log(samples.map(s => JSON.stringify(s)).join('\n'));
  console.log('log:', await page.locator('.chatlog').innerText());
}
await browser.close();
