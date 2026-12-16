import { useEffect, useState } from 'react';
import type { AvatarData } from './recon/reconstruct';
import { hasSavedAvatar, loadAvatar } from './store';
import { AvatarStage } from './ui/AvatarStage';
import { ReconStep } from './ui/ReconStep';
import { ScanStep, type ScanResult } from './ui/ScanStep';

type Step = 'intro' | 'scan' | 'recon' | 'preview' | 'chat';
const STEPS: [Step, string][] = [['scan', '1 얼굴 스캔'], ['recon', '2 3D 복원'], ['preview', '3 미리보기'], ['chat', '4 대화']];
const params = new URLSearchParams(location.search);
// Test adapters: ?auto=synthetic or ?auto=/test/realface/clip.mp4 (dev-served files only).
const autoParam = params.get('auto');
const AUTO = autoParam === 'synthetic' || autoParam?.startsWith('/test/') ? autoParam : undefined;

export default function App() {
  const [step, setStep] = useState<Step>(AUTO ? 'scan' : 'intro');
  const [scan, setScan] = useState<ScanResult | null>(null);
  const [avatar, setAvatar] = useState<AvatarData | null>(null);
  const [saved, setSaved] = useState(false);
  const [hasSaved, setHasSaved] = useState(false);
  useEffect(() => { hasSavedAvatar().then(setHasSaved).catch(() => setHasSaved(false)); }, []);
  // Dev: ?replay=/test/realface/<scan>.json re-runs reconstruction on an exported scan.
  useEffect(() => {
    const r = params.get('replay');
    if (r?.startsWith('/test/')) import('./dev/scanDump').then(m => m.loadScan(r)).then(s => { setScan(s); setStep('recon'); });
  }, []);
  const idx = STEPS.findIndex(s => s[0] === step);

  return (
    <div className="app">
      <header className="top">
        <div className="brand">Me<span>-</span>rror</div>
        {step !== 'intro' && (
          <nav className="steps">{STEPS.map(([k, label], i) => <b key={k} className={i === idx ? 'on' : i < idx ? 'done' : ''}>{label}</b>)}</nav>
        )}
      </header>
      {step === 'intro' && (
        <section className="intro">
          <h1>화면 속의 나와 대화하기</h1>
          <p>일반 웹캠 하나로 얼굴을 여러 각도에서 스캔해 3D로 복원하고, 그 얼굴에 표정과 목소리, 대화 능력을 입힙니다.</p>
          <div className="row">
            <button className="primary" onClick={() => setStep('scan')}>새로 스캔하기</button>
            {hasSaved && <button onClick={async () => { const d = await loadAvatar(); if (d) { setAvatar(d); setSaved(true); setStep('preview'); } }}>저장된 디지털 휴먼 불러오기</button>}
          </div>
          <div className="card note">
            <b>개인정보</b> · 카메라 영상과 얼굴 데이터는 이 브라우저 안에서만 처리됩니다. 저장은 직접 선택할 때만 이 기기에 하며, 언제든 삭제할 수 있습니다.
            대화할 때는 텍스트만 OpenRouter와 음성 합성 서비스로 전송됩니다.<br />
            <b>한계</b> · RGB 카메라는 깊이를 직접 측정하지 않습니다. 형상은 여러 시점의 2D 관측을 결합해 추정하며, 카메라에 보이지 않은 뒷머리·귀·목은 추정(일반형)으로 채워집니다.
          </div>
        </section>
      )}
      {step === 'scan' && <ScanStep autoSource={AUTO} onDone={r => { setScan(r); setStep('recon'); }} />}
      {step === 'recon' && scan && <ReconStep scan={scan} onDone={d => { setAvatar(d); setSaved(false); setScan(null); setStep('preview'); }} />}
      {(step === 'preview' || step === 'chat') && avatar && (
        <AvatarStage data={avatar} mode={step} saved={saved}
          onChat={() => setStep('chat')}
          onRescan={() => { setAvatar(null); setStep('scan'); }}
          onDeleted={() => { setAvatar(null); setHasSaved(false); setStep('intro'); }} />
      )}
    </div>
  );
}
