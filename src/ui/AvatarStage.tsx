import { useEffect, useRef, useState } from 'react';
import { Avatar, AvatarView } from '../avatar/avatar';
import { AVATARS, GENDERS, avatarOf, type BodyOptions } from '../avatar/body';
import { Conversation } from '../llm/conversation';
import { listModels, type ModelInfo } from '../llm/openrouter';
import type { AvatarData } from '../recon/reconstruct';
import { Animator } from '../rig/animator';
import { getMouthState } from '../speech/lipsync';
import { isSttSupported } from '../speech/stt';
import { enqueue, stopAll, synthesize, unlockAudio } from '../speech/tts';
import { deleteAllData, loadSettings, saveAvatar, saveSettings } from '../store';
import type { ConvState, Emotion, Gesture, TtsEngine } from '../types';

const VOICES: Record<TtsEngine, [string, string][]> = {
  edge: [['ko-KR-SunHiNeural', '선희 (여성)'], ['ko-KR-InJoonNeural', '인준 (남성)'], ['ko-KR-HyunsuMultilingualNeural', '현수 (남성)']],
  openai: [['nova', 'nova'], ['coral', 'coral'], ['shimmer', 'shimmer'], ['sage', 'sage'], ['alloy', 'alloy'], ['echo', 'echo'], ['onyx', 'onyx'], ['ash', 'ash']],
  browser: [],
};
const STATE_LABEL: Record<ConvState, string> = { idle: '대기 중', listening: '듣는 중', thinking: '생각 중', speaking: '말하는 중', error: '오류' };

interface Msg { role: 'u' | 'a'; text: string; interim?: boolean }

export function AvatarStage({ data, mode, saved, onChat, onRescan, onDeleted }: {
  data: AvatarData; mode: 'preview' | 'chat'; saved: boolean;
  onChat: () => void; onRescan: () => void; onDeleted: () => void;
}) {
  const box = useRef<HTMLDivElement>(null);
  const rt = useRef<{ view: AvatarView; avatar: Avatar; anim: Animator; conv: Conversation } | null>(null);
  const [settings, setSettings] = useState(loadSettings);
  const settingsRef = useRef(settings); settingsRef.current = settings;
  const [state, setState] = useState<ConvState>('idle');
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [subtitle, setSubtitle] = useState('');
  const [error, setError] = useState('');
  const [listening, setListening] = useState(false);
  const [coverage, setCoverage] = useState(false);
  const [framing, setFraming] = useState<'face' | 'upper' | 'full'>(mode === 'chat' ? 'upper' : 'face');
  const [bodyStatus, setBodyStatus] = useState('');
  const [isSaved, setIsSaved] = useState(saved);
  const [text, setText] = useState('');
  const [health, setHealth] = useState<{ openrouterKey: boolean; openaiKey: boolean; edge: boolean } | null>(null);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelFilter, setModelFilter] = useState('');
  const logRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const view = new AvatarView(box.current!);
    const avatar = new Avatar(data);
    view.setAvatar(avatar);
    const anim = new Animator(avatar);
    anim.getMouth = getMouthState;
    anim.lookTarget = view.camera.position; // look at the viewer
    view.onFrame = dt => anim.update(dt);
    const conv = new Conversation({
      onState: s => {
        setState(s); anim.state = s;
        if (s === 'thinking') setMsgs(m => [...m, { role: 'a', text: '' }]);
        if (s === 'idle' || s === 'listening') setTimeout(() => setSubtitle(''), 1500);
      },
      onUserText: (t, final) => setMsgs(m => {
        const rest = m.filter(x => !x.interim);
        if (!final && t && anim.state === 'listening' && Math.random() < 0.04) anim.gesture('nod', 0.35); // occasional back-channel nod
        return final ? [...rest, { role: 'u', text: t }] : [...rest, { role: 'u', text: t, interim: true }];
      }),
      onAssistantText: t => {
        setMsgs(m => { const c = m.slice(); for (let i = c.length - 1; i >= 0; i--) if (c[i].role === 'a') { c[i] = { role: 'a', text: t }; break; } return c; });
      },
      onSpoken: sentence => setSubtitle(sentence),
      onCue: c => anim.cue(c),
      onError: e => setError(e),
    }, () => settingsRef.current);
    rt.current = { view, avatar, anim, conv };
    (window as unknown as Record<string, unknown>).__merror = rt.current;
    return () => { conv.interrupt(); stopAll(); view.dispose(); rt.current = null; };
  }, [data]);

  useEffect(() => { rt.current?.avatar.showCoverage(coverage); }, [coverage]);
  // Body: (re)load when the options change; keep the current framing.
  useEffect(() => { if (mode === 'chat') setFraming('upper'); }, [mode]);
  const bodyKey = JSON.stringify(settings.body ?? null);
  useEffect(() => {
    const r = rt.current; if (!r) return;
    const b = settings.body ?? null;
    setBodyStatus(b ? '몸 불러오는 중…' : '');
    r.avatar.setBody(b).then(() => setBodyStatus('')).catch(e => { console.warn('body load failed', e); setBodyStatus('몸 모델을 불러오지 못했습니다'); r.avatar.setBody(null); });
  }, [data, bodyKey]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { rt.current?.view.frame(settings.body ? framing : 'face', settings.body?.heightCm); }, [framing, data, bodyKey]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { logRef.current?.scrollTo(0, 1e6); }, [msgs]);
  useEffect(() => {
    if (mode !== 'chat') return;
    fetch('/api/health').then(r => r.json()).then(setHealth).catch(() => setHealth(null));
    listModels(settings).then(setModels).catch(() => setModels([]));
  }, [mode]); // eslint-disable-line react-hooks/exhaustive-deps

  const update = (p: Partial<typeof settings>) => { const s = { ...settings, ...p }; setSettings(s); saveSettings(s); };

  async function speakTest() {
    await unlockAudio(); setError('');
    const lines = ['안녕하세요. 저는 당신의 얼굴로 만들어진 디지털 휴먼이에요.', '입 모양이 발음에 맞춰 움직이는지 확인해 보세요.'];
    try {
      const prepared = lines.map(l => synthesize(l, settingsRef.current));
      rt.current?.anim.cue({ emotion: 'happy', intensity: 0.5 });
      for (const p of prepared) enqueue(p);
      setSubtitle(lines.join(' '));
    } catch (e) { setError(String((e as Error).message)); }
  }
  async function toggleMic() {
    await unlockAudio();
    const c = rt.current!.conv;
    if (listening) { c.stopListening(); setListening(false); } else { c.startListening(); setListening(true); }
  }
  async function send() { await unlockAudio(); setError(''); const t = text; setText(''); await rt.current?.conv.sendText(t); }

  const emo = (e: Emotion) => rt.current?.anim.setEmotion(e, 0.9, 2.5);
  const ges = (g: Gesture) => rt.current?.anim.gesture(g);
  const s = data.stats;
  const keyMissing = mode === 'chat' && health && !health.openrouterKey && !settings.apiKey;
  const shownModels = models.filter(m => !modelFilter || (m.id + m.name).toLowerCase().includes(modelFilter.toLowerCase())).slice(0, 200);

  return (
    <div className="grid2">
      <div className="viewer" ref={box}>
        {mode === 'chat' && <div className={`state-pill ${state}`}><i />{STATE_LABEL[state]}</div>}
        {settings.body && (
          <div className="framing">
            {([['face', '얼굴'], ['upper', '상반신'], ['full', '전신']] as const).map(([k, l]) => (
              <button key={k} className={`small${framing === k ? ' on' : ''}`} onClick={() => setFraming(k)}>{l}</button>
            ))}
          </div>
        )}
        {bodyStatus && <div className="body-status">{bodyStatus}</div>}
        {subtitle && <div className="subtitle">{subtitle}</div>}
      </div>
      <div className="stack">
        {mode === 'preview' ? (
          <>
            <div className="card stack">
              <h3>복원 결과</h3>
              <dl className="kv">
                <dt>사용 프레임</dt><dd>{s.frames} (키프레임 {s.keyframes})</dd>
                <dt>재투영 오차 · 다중 시점 융합</dt><dd>{s.errFused.toFixed(2)} px</dd>
                <dt>재투영 오차 · 정면 1장 기준</dt><dd>{s.errSingle.toFixed(2)} px</dd>
                <dt>실제 관측된 텍스처 비율</dt><dd>{(s.observedFraction * 100).toFixed(0)}%</dd>
                <dt>실루엣 보정 정점</dt><dd>{s.carvedVerts}</dd>
                <dt>개인 표정 블렌드셰이프</dt><dd>{Object.keys(data.expressions ?? {}).length}개</dd>
              </dl>
              <label className="check"><input type="checkbox" checked={coverage} onChange={e => setCoverage(e.target.checked)} />관측되지 않은(추정) 영역 표시</label>
              <p className="muted">마우스 드래그로 회전, 휠로 확대/축소. 뒷머리·귀·목처럼 카메라에 보이지 않은 부분은 추정이며, 분홍색으로 표시됩니다.</p>
            </div>
            <BodyCard body={settings.body ?? null} onChange={b => update({ body: b })} />
            <div className="card stack">
              <h3>표정 · 동작 테스트</h3>
              <div className="row">
                <button className="small" onClick={() => emo('happy')}>미소</button>
                <button className="small" onClick={() => emo('angry')}>찡그림</button>
                <button className="small" onClick={() => emo('surprised')}>놀람</button>
                <button className="small" onClick={() => { emo('curious'); ges('browRaise'); }}>의문</button>
                <button className="small" onClick={() => emo('sad')}>슬픔</button>
                <button className="small" onClick={() => ges('nod')}>끄덕임</button>
                <button className="small" onClick={() => ges('shake')}>도리도리</button>
                <button className="small" onClick={() => ges('tilt')}>갸웃</button>
              </div>
              <button onClick={speakTest}>말하기 테스트 (립싱크)</button>
            </div>
            <div className="card stack">
              <h3>데이터</h3>
              <div className="row">
                <button disabled={isSaved} onClick={async () => { await saveAvatar(data); setIsSaved(true); }}>{isSaved ? '이 기기에 저장됨' : '이 기기에 저장'}</button>
                <button className="danger" onClick={async () => { if (confirm('저장된 얼굴 데이터와 설정을 모두 삭제할까요?')) { await deleteAllData(); onDeleted(); } }}>모든 데이터 삭제</button>
              </div>
              {'__lastScan' in window && <button onClick={async () => (await import('../dev/scanDump')).downloadScan((window as unknown as { __lastScan: Parameters<typeof import('../dev/scanDump').downloadScan>[0] }).__lastScan)}>디버그용 스캔 파일 내보내기</button>}
              <p className="muted">저장은 이 브라우저(IndexedDB)에만 됩니다. 촬영 프레임 원본은 저장하지 않습니다. 디버그 파일에는 촬영 프레임이 포함되며, 내 컴퓨터에 파일로만 저장됩니다.</p>
            </div>
            <div className="row">
              <button onClick={onRescan}>다시 스캔</button>
              <button className="primary" onClick={onChat}>대화 시작 →</button>
            </div>
          </>
        ) : (
          <>
            <div className="card stack">
              <div className="row" style={{ justifyContent: 'space-between' }}>
                <h3>대화</h3>
                <div className="row">
                  <button className="small" onClick={() => { rt.current?.conv.interrupt(); }} disabled={state !== 'speaking' && state !== 'thinking'}>중단</button>
                  <button className="small" onClick={() => { rt.current?.conv.reset(); setMsgs([]); setSubtitle(''); }}>초기화</button>
                </div>
              </div>
              {keyMissing && <p style={{ color: 'var(--warn)', fontSize: 13 }}>OpenRouter API 키가 필요합니다. 아래 설정에서 입력하세요.</p>}
              <div className="chatlog" ref={logRef}>
                {msgs.length === 0 && <p className="muted">마이크 버튼을 누르고 말을 걸거나, 아래에 입력하세요.</p>}
                {msgs.map((m, i) => <div key={i} className={`${m.role}${m.interim ? ' interim' : ''}`}>{m.text || '…'}</div>)}
              </div>
              {error && <p style={{ color: 'var(--warn)', fontSize: 13 }}>{error}</p>}
              <div className="row" style={{ flexWrap: 'nowrap' }}>
                <button className={`mic ${listening ? 'on' : ''}`} onClick={toggleMic} disabled={!isSttSupported()} title={isSttSupported() ? '' : '이 브라우저는 음성 인식을 지원하지 않습니다 (Chrome/Edge/Safari 사용)'}>{listening ? '듣는 중' : '마이크'}</button>
                <form className="row" style={{ flex: 1, flexWrap: 'nowrap' }} onSubmit={e => { e.preventDefault(); send(); }}>
                  <input value={text} onChange={e => setText(e.target.value)} placeholder="메시지 입력" />
                  <button type="submit" disabled={!text.trim()}>전송</button>
                </form>
              </div>
              {!isSttSupported() && <p className="muted">이 브라우저에서는 음성 인식이 지원되지 않아 텍스트 입력만 가능합니다.</p>}
            </div>
            <details className="card" open={!!keyMissing}>
              <summary>설정 (모델 · API 키 · 음성)</summary>
              <div className="stack" style={{ marginTop: 12 }}>
                <label>OpenRouter 모델
                  <input placeholder="모델 검색" value={modelFilter} onChange={e => setModelFilter(e.target.value)} />
                  <select value={settings.model} onChange={e => update({ model: e.target.value })}>
                    {!models.some(m => m.id === settings.model) && <option value={settings.model}>{settings.model}</option>}
                    {shownModels.map(m => <option key={m.id} value={m.id}>{m.name || m.id}</option>)}
                  </select>
                </label>
                <label>OpenRouter API 키 {health?.openrouterKey ? '(비워두면 서버 환경변수 키 사용)' : ''}
                  <input type="password" autoComplete="off" value={settings.apiKey} onChange={e => update({ apiKey: e.target.value.trim() })} placeholder="sk-or-..." />
                </label>
                <label className="check"><input type="checkbox" checked={settings.rememberKey} onChange={e => update({ rememberKey: e.target.checked })} />이 기기에 키 기억하기 (기본: 탭을 닫으면 삭제)</label>
                <label>음성 엔진
                  <select value={settings.ttsEngine} onChange={e => { const ttsEngine = e.target.value as TtsEngine; update({ ttsEngine, voice: VOICES[ttsEngine][0]?.[0] ?? '' }); }}>
                    <option value="edge">Edge 뉴럴 (로컬 서버, 무료·비공식)</option>
                    <option value="openai" disabled={health ? !health.openaiKey : false}>OpenAI TTS (서버 키 필요)</option>
                    <option value="browser">브라우저 내장 음성</option>
                  </select>
                </label>
                {VOICES[settings.ttsEngine].length > 0 && (
                  <label>목소리
                    <select value={settings.voice} onChange={e => update({ voice: e.target.value })}>
                      {VOICES[settings.ttsEngine].map(([id, name]) => <option key={id} value={id}>{name}</option>)}
                    </select>
                  </label>
                )}
                <label>말하기 속도 {settings.rate.toFixed(2)}×
                  <input type="range" min={0.7} max={1.4} step={0.05} value={settings.rate} onChange={e => update({ rate: +e.target.value })} />
                </label>
                <p className="muted">대화 텍스트는 OpenRouter로, 음성 합성용 문장은 선택한 TTS 서비스로 전송됩니다. 음성 인식(Chrome)은 Google 서버를 사용합니다. 얼굴 데이터는 전송되지 않습니다.</p>
              </div>
            </details>
          </>
        )}
      </div>
    </div>
  );
}


const DEFAULT_BODY: BodyOptions = { gender: 'male', avatar: AVATARS.male[0][0], heightCm: 172, headScale: 1 };

function BodyCard({ body, onChange }: { body: BodyOptions | null; onChange: (b: BodyOptions | null) => void }) {
  const set = (p: Partial<BodyOptions>) => onChange({ ...(body ?? DEFAULT_BODY), ...p });
  return (
    <div className="card stack">
      <h3>몸</h3>
      <label className="check"><input type="checkbox" checked={!!body} onChange={e => onChange(e.target.checked ? DEFAULT_BODY : null)} />전신 표시</label>
      {body && (
        <>
          <div className="row">
            {GENDERS.map(([g, l]) => <button key={g} className={`small${body.gender === g ? ' on' : ''}`} onClick={() => set({ gender: g, avatar: AVATARS[g][0][0] })}>{l}</button>)}
          </div>
          <label>옷
            <select value={avatarOf(body)} onChange={e => set({ avatar: e.target.value })}>
              {AVATARS[body.gender].map(([id, l]) => <option key={id} value={id}>{l}</option>)}
            </select>
          </label>
          <label>키 {body.heightCm} cm
            <input type="range" min={145} max={200} step={1} value={body.heightCm} onChange={e => set({ heightCm: +e.target.value })} />
          </label>
          <label>머리 크기 {Math.round((body.headScale ?? 1) * 100)}%
            <input type="range" min={0.9} max={1.3} step={0.02} value={body.headScale ?? 1} onChange={e => set({ headScale: +e.target.value })} />
          </label>
          <p className="muted">몸은 Microsoft Rocketbox(MIT) 아바타이며 스캔한 몸이 아닙니다. 피부색은 얼굴에서 가져옵니다.</p>
        </>
      )}
    </div>
  );
}
