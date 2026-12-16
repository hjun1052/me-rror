// Before/after screenshots of the viewer post-processing (needs `npm run dev`).
// Usage: node scripts/shots-post.mjs [http://localhost:5173] [out-dir]
import { chromium } from 'playwright';
const url = process.argv[2] ?? 'http://localhost:5173', out = process.argv[3] ?? 'e2e-out/post';
const browser = await chromium.launch({ channel: 'chromium', args: ['--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist'] });
const page = await browser.newPage({ viewport: { width: 1400, height: 1000 } });
page.on('pageerror', e => console.log('[pageerror]', e.message));
await page.goto(`${url}/?replay=${encodeURIComponent('/test/realface/user-scan.json')}`);
await page.waitForFunction(() => !!window.__merror?.avatar?.body, null, { timeout: 90000 });
await page.waitForTimeout(1500);
const views = {
  face: `v.frame('face', 172)`,
  face34: `v.frame('face', 172); { const t = v.controls.target; v.camera.position.set(t.x + 38, t.y + 2, t.z + 48); }`,
  upper: `v.frame('upper', 172)`,
  full: `v.frame('full', 172)`,
};
for (const [name, set] of Object.entries(views)) for (const on of [false, true]) {
  await page.evaluate(`(() => { const v = window.__merror.view; v.post.enabled = ${on}; ${set}; })()`);
  await page.waitForTimeout(600);
  await page.locator('.viewer').screenshot({ path: `${out}/${name}-${on ? 'post' : 'raw'}.png` });
}
await browser.close();
