// Web Speech API recognition wrapper (ko-KR). Chrome/Edge/Safari only; Chrome streams audio to Google.

interface RecAlt { transcript: string }
interface RecResult { isFinal: boolean; 0: RecAlt }
interface RecEvent { resultIndex: number; results: ArrayLike<RecResult> }
interface Rec {
  lang: string; continuous: boolean; interimResults: boolean;
  onresult: ((e: RecEvent) => void) | null;
  onerror: ((e: { error: string }) => void) | null;
  onend: (() => void) | null;
  start(): void; stop(): void; abort(): void;
}
type RecCtor = new () => Rec;

function ctor(): RecCtor | undefined {
  const w = globalThis as unknown as { SpeechRecognition?: RecCtor; webkitSpeechRecognition?: RecCtor };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition;
}

export function isSttSupported(): boolean { return !!ctor(); }

export interface SttCallbacks {
  onInterim?(text: string): void;
  onFinal?(text: string): void;
  onError?(error: string): void;
  onEnd?(): void;
}

export class Stt {
  private rec: Rec | null = null;
  private wanted = false;   // continuous-listen mode
  private muted = false;    // e.g. while the avatar speaks (echo)
  private failures = 0;
  private cb: SttCallbacks;

  constructor(cb: SttCallbacks) { this.cb = cb; }

  get listening(): boolean { return !!this.rec; }

  /** Start continuous listening (auto-restarts until `stop()`). */
  start(): void {
    this.wanted = true;
    this.failures = 0;
    this.open();
  }

  stop(): void {
    this.wanted = false;
    this.close();
  }

  /** Pause recognition without leaving continuous mode. */
  setMuted(m: boolean): void {
    this.muted = m;
    if (m) this.close();
    else if (this.wanted) this.open();
  }

  private open() {
    const C = ctor();
    if (!C) { this.cb.onError?.('SpeechRecognition not supported in this browser'); return; }
    if (this.rec || this.muted || !this.wanted) return;
    const rec = new C();
    rec.lang = 'ko-KR';
    rec.continuous = true;
    rec.interimResults = true;
    rec.onresult = (e) => {
      this.failures = 0;
      let interim = '';
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const r = e.results[i], t = r[0].transcript;
        if (r.isFinal) { if (t.trim()) this.cb.onFinal?.(t.trim()); }
        else interim += t;
      }
      if (interim) this.cb.onInterim?.(interim);
    };
    rec.onerror = (e) => {
      if (e.error === 'no-speech' || e.error === 'aborted') return;
      this.failures++;
      if (e.error === 'not-allowed' || e.error === 'service-not-allowed' || this.failures > 3) this.wanted = false;
      this.cb.onError?.(e.error);
    };
    rec.onend = () => {
      if (this.rec !== rec) return;
      this.rec = null;
      if (this.wanted && !this.muted) setTimeout(() => this.open(), 250 * (1 + this.failures));
      else this.cb.onEnd?.();
    };
    this.rec = rec;
    try { rec.start(); } catch (err) { this.rec = null; this.cb.onError?.(String(err)); }
  }

  private close() {
    const rec = this.rec;
    this.rec = null;
    if (rec) { rec.onresult = null; rec.abort(); }
  }
}
