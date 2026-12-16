import { useEffect, useState } from 'react';
import * as THREE from 'three';
import { reconstruct, type AvatarData } from '../recon/reconstruct';
import type { ScanResult } from './ScanStep';

export function ReconStep({ scan, onDone }: { scan: ScanResult; onDone: (d: AvatarData) => void }) {
  const [stage, setStage] = useState({ label: '준비 중', p: 0 });
  const [log, setLog] = useState<string[]>([]);
  const [err, setErr] = useState('');
  useEffect(() => {
    let cancelled = false;
    const renderer = new THREE.WebGLRenderer({ antialias: false });
    const { scanner } = scan;
    (window as unknown as Record<string, unknown>).__lastScan = scan; // dev/eval hook
    const observations = scanner.obs.flat();
    const keyframes = scanner.keyframes.filter(k => k !== null);
    setLog([`관측 프레임 ${observations.length}개, 텍스처 키프레임 ${keyframes.length}개, 표정 ${scan.captures.length}개`]);
    reconstruct(observations, keyframes, scan.hfov, renderer, (label, p) => {
      if (cancelled) return;
      setStage({ label, p }); setLog(l => [...l, label]);
    }, { neutral: scan.neutral, captures: scan.captures })
      .then(d => { if (!cancelled) onDone(d); })
      .catch(e => { console.error(e); setErr(String(e?.message ?? e)); })
      .finally(() => renderer.dispose());
    return () => { cancelled = true; };
  }, [scan]); // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <div className="card stack" style={{ maxWidth: 560, margin: '8vh auto' }}>
      <h2>3D 복원 중</h2>
      <div className="bar"><i style={{ width: `${stage.p * 100}%` }} /></div>
      <p>{stage.label}</p>
      <ul className="muted">{log.map((l, i) => <li key={i}>{l}</li>)}</ul>
      {err && <p style={{ color: 'var(--warn)' }}>복원 실패: {err}</p>}
    </div>
  );
}
