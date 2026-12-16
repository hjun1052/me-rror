// Debug-only: export a finished scan (landmarks + keyframe images) to a local file the user chooses to share,
// and replay it through reconstruction without a camera (?replay=/test/realface/<file>.json, dev server only).
import type { FaceFrame } from '../face/tracker';
import type { KeyFrame, Observation, Scanner } from '../recon/scanner';
import type { ScanResult } from '../ui/ScanStep';

const fr = (f: FaceFrame) => ({ ...f, lm: Array.from(f.lm) });
const unfr = (f: FaceFrame): FaceFrame => ({ ...f, lm: Float32Array.from(f.lm as unknown as number[]) });

export function downloadScan(scan: ScanResult) {
  const kf = scan.scanner.keyframes.filter((k): k is KeyFrame => k !== null);
  const dump = {
    hfov: scan.hfov,
    obs: scan.scanner.obs.flat().map(o => ({ ...o, frame: fr(o.frame) })),
    keyframes: kf.map(k => ({ frame: fr(k.frame), quality: k.quality, bin: k.bin, image: k.image.toDataURL('image/jpeg', 0.95) })),
    neutral: scan.neutral.map(fr),
    captures: scan.captures.map(c => ({ ...c, frame: fr(c.frame) })),
  };
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(dump)], { type: 'application/json' }));
  a.download = `merror-scan-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-')}.json`;
  a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

export async function loadScan(url: string): Promise<ScanResult> {
  const d = await (await fetch(url)).json();
  const toCanvas = async (src: string) => {
    const img = new Image(); img.src = src; await img.decode();
    const c = document.createElement('canvas'); c.width = img.naturalWidth; c.height = img.naturalHeight;
    c.getContext('2d')!.drawImage(img, 0, 0); return c;
  };
  const obs: Observation[] = d.obs.map((o: Observation) => ({ ...o, frame: unfr(o.frame) }));
  const keyframes: KeyFrame[] = await Promise.all(d.keyframes.map(async (k: KeyFrame & { image: string }) => ({ ...k, frame: unfr(k.frame), image: await toCanvas(k.image) })));
  return {
    hfov: d.hfov,
    scanner: { obs: [obs], keyframes } as unknown as Scanner,
    neutral: d.neutral.map(unfr),
    captures: d.captures.map((c: { frame: FaceFrame }) => ({ ...c, frame: unfr(c.frame) })),
  };
}
