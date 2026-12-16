import { useEffect, useRef, useState } from 'react';
import { FACE_OVAL } from '../face/canonical';
import { openSynthetic, openVideoFile, openVideoUrl, openWebcam, type FrameSource } from '../face/sources';
import { createTracker, type FaceFrame, type Tracker } from '../face/tracker';
import type { ExpressionCapture, ExpressionName } from '../recon/expressions';
import { BINS, Scanner } from '../recon/scanner';

export interface ScanResult {
  scanner: Scanner;
  hfov: number;
  neutral: FaceFrame[];
  captures: ExpressionCapture[];
}

const EXPRESSIONS: { name: ExpressionName; prompt: string; score: (b: Record<string, number>) => number; th: number }[] = [
  { name: 'smile', prompt: '활짝 웃어 주세요', score: b => ((b.mouthSmileLeft ?? 0) + (b.mouthSmileRight ?? 0)) / 2, th: 0.55 },
  { name: 'jawOpen', prompt: '입을 크게 벌려 "아—" 해 주세요', score: b => b.jawOpen ?? 0, th: 0.45 },
  { name: 'pucker', prompt: '입술을 모아 "우—" 해 주세요', score: b => b.mouthPucker ?? 0, th: 0.55 },
  { name: 'browUp', prompt: '눈썹을 크게 올려 주세요', score: b => ((b.browInnerUp ?? 0) + (b.browOuterUpLeft ?? 0) + (b.browOuterUpRight ?? 0)) / 3, th: 0.45 },
  { name: 'browDown', prompt: '미간을 찡그려 주세요', score: b => ((b.browDownLeft ?? 0) + (b.browDownRight ?? 0)) / 2, th: 0.35 },
];

type Phase = 'pick' | 'loading' | 'angles' | 'expr' | 'error';

export function ScanStep({ onDone, autoSource }: { onDone: (r: ScanResult) => void; autoSource?: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [phase, setPhase] = useState<Phase>('pick');
  const [ui, setUi] = useState({ hint: '', issues: [] as string[], progress: BINS.map(() => 0), pose: { yaw: 0, pitch: 0 }, next: -1, total: 0, face: false, exprIdx: 0, exprScore: 0 });
  const [err, setErr] = useState('');
  const live = useRef<{ source: FrameSource; tracker: Tracker; scanner: Scanner; raf: number; neutral: FaceFrame[]; captures: ExpressionCapture[]; exprIdx: number; exprBest: { score: number; frame: FaceFrame | null; t0: number }; phase: Phase } | null>(null);

  async function start(kind: 'webcam' | 'video' | 'synthetic' | 'url', file?: File, url?: string) {
    setPhase('loading'); setErr('');
    try {
      const [source, tracker] = await Promise.all([
        kind === 'webcam' ? openWebcam() : kind === 'video' ? openVideoFile(file!) : kind === 'url' ? openVideoUrl(url!) : openSynthetic(),
        createTracker(),
      ]);
      const scanner = new Scanner(kind !== 'synthetic');
      if (kind === 'url') scanner.relaxed = true; // test clips: accept their fixed framing
      live.current = { source, tracker, scanner, raf: 0, neutral: [], captures: [], exprIdx: 0, exprBest: { score: 0, frame: null, t0: 0 }, phase: 'angles' };
      setPhase('angles');
      loop();
    } catch (e) {
      setErr(kind === 'webcam' ? `카메라를 열 수 없습니다: ${(e as Error).message}` : String((e as Error).message ?? e));
      setPhase('error');
    }
  }

  useEffect(() => () => { const l = live.current; if (l) { cancelAnimationFrame(l.raf); l.source.stop(); l.tracker.close(); } }, []);
  useEffect(() => { if (autoSource) (autoSource === 'synthetic' ? start('synthetic') : start('url', undefined, autoSource)); }, [autoSource]); // eslint-disable-line react-hooks/exhaustive-deps

  function loop() {
    const l = live.current!;
    const snap = document.createElement('canvas');
    let lastUi = 0;
    const tick = () => {
      l.raf = requestAnimationFrame(tick);
      const { source } = l;
      if (snap.width !== source.width) { snap.width = source.width; snap.height = source.height; }
      const sctx = snap.getContext('2d', { willReadFrequently: true })!;
      sctx.drawImage(source.el, 0, 0, snap.width, snap.height);
      const f = l.tracker.detect(snap, snap.width, snap.height);
      let rep = { issues: [] as string[] };
      if (f && l.phase === 'angles') rep = l.scanner.add(f, snap);
      if (autoSource && l.phase === 'angles' && l.scanner.complete) { finish(); return; }
      if (f && l.phase === 'expr') handleExpression(f);
      draw(snap, f);
      const now = performance.now();
      if (now - lastUi > 120) {
        lastUi = now;
        const next = l.scanner.nextTarget();
        setUi({
          hint: f ? guidance(f, next, l) : '얼굴을 화면 가운데에 맞춰 주세요',
          issues: f ? rep.issues : [],
          progress: BINS.map((_, i) => l.scanner.progress(i)),
          pose: f ? { yaw: f.yaw, pitch: f.pitch } : { yaw: 0, pitch: 0 },
          next, total: l.scanner.totalProgress, face: !!f, exprIdx: l.exprIdx, exprScore: l.exprBest.score,
        });
      }
    };
    tick();
  }

  function handleExpression(f: FaceFrame) {
    const l = live.current!;
    const ex = EXPRESSIONS[l.exprIdx];
    if (!ex) return;
    const frontal = Math.abs(f.yaw) < 12 && Math.abs(f.pitch) < 12;
    const b = l.exprBest;
    if (!b.t0) b.t0 = f.time;
    if (frontal) {
      const sc = ex.score(f.blend);
      if (sc > b.score) { b.score = sc; b.frame = f; }
    }
    // Hold ~1.5 s after reaching the threshold to catch the peak; give up after 9 s.
    if ((b.score >= ex.th && f.time - b.t0 > 1500) || f.time - b.t0 > 9000) nextExpression(b.score >= ex.th * 0.7);
  }

  function nextExpression(keep: boolean) {
    const l = live.current!;
    const ex = EXPRESSIONS[l.exprIdx];
    if (keep && ex && l.exprBest.frame) l.captures.push({ name: ex.name, frame: l.exprBest.frame });
    l.exprIdx++; l.exprBest = { score: 0, frame: null, t0: 0 };
    if (l.exprIdx >= EXPRESSIONS.length) finish();
  }

  function startExpressions() {
    const l = live.current!;
    // Neutral reference: best frontal observations.
    l.neutral = [...l.scanner.obs[0]].sort((a, b) => b.quality - a.quality).slice(0, 4).map(o => o.frame);
    l.phase = 'expr'; setPhase('expr');
  }

  function finish() {
    const l = live.current!;
    cancelAnimationFrame(l.raf); l.source.stop(); l.tracker.close();
    live.current = null;
    onDone({ scanner: l.scanner, hfov: l.source.hfov, neutral: l.neutral, captures: l.captures });
  }

  function draw(img: HTMLCanvasElement, f: FaceFrame | null) {
    const cv = canvasRef.current; if (!cv) return;
    if (cv.width !== img.width) { cv.width = img.width; cv.height = img.height; }
    const ctx = cv.getContext('2d')!;
    ctx.save(); ctx.translate(cv.width, 0); ctx.scale(-1, 1); // mirror for a natural selfie view
    ctx.drawImage(img, 0, 0);
    if (f) {
      ctx.fillStyle = 'rgba(143,211,199,.55)';
      for (let i = 0; i < 468; i += 3) ctx.fillRect(f.lm[i * 3] * cv.width - 1.5, f.lm[i * 3 + 1] * cv.height - 1.5, 3, 3);
      ctx.strokeStyle = 'rgba(143,211,199,.9)'; ctx.lineWidth = 2; ctx.beginPath();
      FACE_OVAL.forEach((i, k) => { const x = f.lm[i * 3] * cv.width, y = f.lm[i * 3 + 1] * cv.height; if (k) ctx.lineTo(x, y); else ctx.moveTo(x, y); });
      ctx.closePath(); ctx.stroke();
    }
    ctx.restore();
  }

  const exIdx = ui.exprIdx;
  return (
    <div className="grid2">
      <div className="stack">
        <div className="stage">
          <canvas ref={canvasRef} />
          {phase === 'pick' || phase === 'error' ? (
            <div style={{ position: 'absolute', inset: 0, display: 'grid', placeItems: 'center' }}>
              <div className="stack" style={{ textAlign: 'center', maxWidth: 420 }}>
                <h2>얼굴 스캔</h2>
                <p className="muted">카메라 앞에서 고개를 천천히 좌우·상하로 돌리면 여러 각도의 얼굴을 모아 3D로 복원합니다. 영상은 이 브라우저 안에서만 처리되며 서버로 전송되지 않습니다.</p>
                {err && <p style={{ color: 'var(--warn)' }}>{err}</p>}
                <div className="row" style={{ justifyContent: 'center' }}>
                  <button className="primary" onClick={() => start('webcam')}>웹캠으로 스캔</button>
                  <label className="row" style={{ display: 'inline-flex' }}>
                    <button onClick={e => (e.currentTarget.nextElementSibling as HTMLInputElement).click()}>영상 파일</button>
                    <input type="file" accept="video/*" hidden onChange={e => e.target.files?.[0] && start('video', e.target.files[0])} />
                  </label>
                  <button onClick={() => start('synthetic')} title="카메라가 없는 환경용 테스트 입력 (CC-BY 3D 스캔 모델)">테스트 모드</button>
                </div>
              </div>
            </div>
          ) : null}
          {phase === 'loading' && <div className="hint">카메라와 얼굴 인식 모델을 준비하는 중…</div>}
          {(phase === 'angles' || phase === 'expr') && <div className="hint">{phase === 'expr' ? (EXPRESSIONS[exIdx]?.prompt ?? '처리 중…') : ui.hint}</div>}
          {phase === 'angles' && ui.issues.length > 0 && <div className="issues">{ui.issues.map(s => <span key={s}>{s}</span>)}</div>}
          {phase !== 'pick' && <div className="badge">{live.current?.source.kind === 'synthetic' ? '테스트 입력 (합성 얼굴)' : ''}</div>}
        </div>
      </div>
      <div className="stack">
        <div className="card stack">
          <h3>{phase === 'expr' ? '표정 캡처 (선택)' : '각도별 수집'}</h3>
          {phase !== 'expr' ? (
            <>
              <AngleMap progress={ui.progress} pose={ui.pose} next={ui.next} face={ui.face} />
              <div className="bar"><i style={{ width: `${ui.total * 100}%` }} /></div>
              <p className="muted">{BINS.filter((b, i) => b.required && ui.progress[i] < 1).map(b => b.label).join(' · ') || '필수 각도 수집 완료'}</p>
              <div className="row">
                <button className="primary" disabled={phase !== 'angles' || ui.progress.filter((p, i) => BINS[i].required && p >= 1).length < 3}
                  onClick={startExpressions}>다음: 표정 캡처</button>
                <button disabled={phase !== 'angles' || ui.progress[0] < 1} onClick={finish}>표정 없이 복원</button>
              </div>
              <p className="muted">실선 원은 필수, 점선 원은 선택 각도입니다. 많이 채울수록 형상과 텍스처가 정확해집니다. 옆얼굴(±60°)과 정수리·턱 밑까지 채우면 머리 전체 품질이 좋아집니다.</p>
            </>
          ) : (
            <>
              <p className="muted">내 표정을 직접 캡처하면 디지털 휴먼이 나만의 방식으로 웃고 말합니다. 정면을 보고 따라 해 주세요.</p>
              {EXPRESSIONS.map((e, i) => (
                <div key={e.name} className="row" style={{ justifyContent: 'space-between', opacity: i === exIdx ? 1 : 0.5 }}>
                  <span>{i < exIdx ? '✓ ' : ''}{e.prompt}</span>
                  {i === exIdx && <span className="muted">{Math.round(Math.min(1, ui.exprScore / e.th) * 100)}%</span>}
                </div>
              ))}
              <div className="row">
                <button onClick={() => nextExpression(false)}>이 표정 건너뛰기</button>
                <button onClick={finish}>나머지 건너뛰고 복원</button>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

function guidance(f: FaceFrame, next: number, l: { scanner: Scanner }) {
  if (next < 0) return '좋아요! 모든 각도를 수집했습니다';
  const b = BINS[next];
  const dy = b.yaw - f.yaw, dp = b.pitch - f.pitch;
  void l;
  if (Math.hypot(dy, dp) < 6) return '그대로 잠시 멈춰 주세요';
  const parts: string[] = [];
  if (Math.abs(dy) > 5) parts.push(dy > 0 ? '왼쪽' : '오른쪽');
  if (Math.abs(dp) > 5) parts.push(dp > 0 ? '위' : '아래');
  return `고개를 천천히 ${parts.join(' ')}${parts.length ? '으로' : ''} 돌려 주세요`.replace('위으로', '위로').replace('아래으로', '아래로');
}

/** 2D map of head-angle targets, mirrored so "my left" is on the left. */
function AngleMap({ progress, pose, next, face }: { progress: number[]; pose: { yaw: number; pitch: number }; next: number; face: boolean }) {
  const W = 300, H = 150;
  const X = (yaw: number) => W / 2 - (yaw / 66) * (W / 2 - 14);
  const Y = (pitch: number) => H / 2 - (pitch / 29) * (H / 2 - 12);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', background: 'var(--panel-2)', borderRadius: 10 }}>
      <line x1={W / 2} y1={6} x2={W / 2} y2={H - 6} stroke="#2a2e38" />
      <line x1={6} y1={H / 2} x2={W - 6} y2={H / 2} stroke="#2a2e38" />
      {BINS.map((b, i) => (
        <g key={i}>
          <circle cx={X(b.yaw)} cy={Y(b.pitch)} r={10} fill="none" stroke={i === next ? '#f2c48d' : '#3a404c'} strokeWidth={i === next ? 2.5 : 1.5} strokeDasharray={b.required ? '' : '3 3'} />
          <circle cx={X(b.yaw)} cy={Y(b.pitch)} r={10 * progress[i]} fill={progress[i] >= 1 ? '#8fd3c7' : 'rgba(143,211,199,.45)'} />
        </g>
      ))}
      {face && <circle cx={X(pose.yaw)} cy={Y(pose.pitch)} r={5} fill="#fff" />}
      <text x={10} y={H - 8} fill="#9298a6" fontSize={10}>← 왼쪽</text>
      <text x={W - 48} y={H - 8} fill="#9298a6" fontSize={10}>오른쪽 →</text>
    </svg>
  );
}
