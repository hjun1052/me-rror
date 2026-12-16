// Voice conversation loop: STT -> OpenRouter stream -> sentence TTS queue, with avatar cues.
import type { AvatarCue, ChatSettings, ConvState, Emotion, Gesture } from '../types.ts';
import { streamChat, type ChatMessage } from './openrouter.ts';
import { enqueue, stopAll, synthesize } from '../speech/tts.ts';
import { unitsOf } from '../speech/hangul.ts';
import { Stt } from '../speech/stt.ts';

export interface ConversationEvents {
  onState(s: ConvState): void;
  onUserText(text: string, final: boolean): void;
  onAssistantText(textSoFar: string): void;
  onCue(cue: AvatarCue): void;
  onError(msg: string): void;
  /** A sentence just started playing (for subtitles synced to audio). */
  onSpoken?(sentence: string): void;
}

export const SYSTEM_PROMPT = `너는 지금 이야기하고 있는 사용자 본인의 디지털 트윈이야. 사용자와 똑같은 얼굴을 한 3D 아바타로, 거울 속의 또 다른 "나"로서 말해.
- 너는 AI 비서가 아니야. 사용자를 가장 잘 아는 또 다른 나처럼, 공감하고 솔직하게, 가끔은 장난스럽게 대화해.
- 말투는 따뜻하고 자연스러운 구어체 한국어. 사용자가 반말하면 반말, 존댓말하면 존댓말로 맞춰.
- 네 대답은 음성으로 읽혀. 짧은 문장 두세 개 정도로 간결하게 말해. 마크다운, 목록, 이모지, 괄호, 특수기호, 링크는 절대 쓰지 마. 숫자는 되도록 한글로 풀어 써.
- 표정과 몸짓: 감정이나 반응이 뚜렷할 때만 문장 맨 앞에 태그를 하나 붙여. 쓸 수 있는 태그는 [happy] [sad] [surprised] [curious] [concerned] [thinking] [nod] [shake] [tilt] [browRaise] [wave] [shrug] [explain] [me] 뿐이야. [wave]는 인사할 때 손 흔들기, [shrug]는 모르겠다며 어깨 으쓱, [explain]은 설명하며 두 손바닥 펴기, [me]는 자기 얘기를 하며 가슴에 손 얹기야. 한 대답에 많아야 한두 번, 아껴서 써. 태그는 소리 내어 읽히지 않아.`;

const TAGS: Record<string, AvatarCue> = {
  happy: { emotion: 'happy', intensity: 0.7 },
  sad: { emotion: 'sad', intensity: 0.6 },
  angry: { emotion: 'angry', intensity: 0.5 },
  neutral: { emotion: 'neutral' },
  surprised: { emotion: 'surprised', intensity: 0.7, gestures: ['browRaise'] },
  curious: { emotion: 'curious', intensity: 0.6, gestures: ['tilt'] },
  concerned: { emotion: 'concerned', intensity: 0.6 },
  thinking: { emotion: 'thinking', intensity: 0.6, gestures: ['lookAway'] },
  nod: { gestures: ['nod'] }, shake: { gestures: ['shake'] }, tilt: { gestures: ['tilt'] },
  browraise: { gestures: ['browRaise'] }, lookaway: { gestures: ['lookAway'] },
  wave: { gestures: ['wave'] }, shrug: { gestures: ['shrug'] }, explain: { gestures: ['openPalms'] }, me: { gestures: ['handOnChest'] },
};

const MAX_CONTEXT_MSGS = 20;
const MAX_CONTEXT_CHARS = 8000;

function mergeCue(a: AvatarCue | undefined, b: AvatarCue): AvatarCue {
  if (!a) return { ...b };
  const gestures = [...new Set<Gesture>([...(a.gestures ?? []), ...(b.gestures ?? [])])];
  return { emotion: (b.emotion ?? a.emotion) as Emotion | undefined, intensity: b.intensity ?? a.intensity, ...(gestures.length ? { gestures } : {}) };
}

/** Text safe to speak / show: no markdown symbols, emoji. */
export function cleanForSpeech(s: string): string {
  return s.replace(/[*#_`>|]/g, '').replace(/[\p{Extended_Pictographic}\u{FE0F}\u{200D}]/gu, '');
}

/**
 * Incremental parser: strips [cue] tags (possibly split across deltas) and splits clean text into
 * speakable segments. The first segment may be a short clause to cut latency.
 */
export class SegmentStream {
  private raw = '';
  private seg = '';
  private cue: AvatarCue | undefined;
  private first = true;
  private onSegment: (text: string, cue: AvatarCue | undefined) => void;
  private onClean: (text: string) => void;

  constructor(onSegment: (text: string, cue: AvatarCue | undefined) => void, onClean: (text: string) => void) {
    this.onSegment = onSegment;
    this.onClean = onClean;
  }

  push(delta: string): void {
    this.raw += delta;
    for (;;) {
      const i = this.raw.indexOf('[');
      if (i < 0) { this.text(this.raw); this.raw = ''; return; }
      if (i > 0) { this.text(this.raw.slice(0, i)); this.raw = this.raw.slice(i); }
      const j = this.raw.indexOf(']');
      if (j < 0) {
        if (this.raw.length > 24) { this.text('['); this.raw = this.raw.slice(1); continue; }
        return; // maybe a tag split across deltas: wait
      }
      const inner = this.raw.slice(1, j);
      this.raw = this.raw.slice(j + 1);
      if (/^[A-Za-z][A-Za-z ,_-]{0,30}$/.test(inner)) this.tag(inner);
      else this.text(`[${inner}]`);
    }
  }

  end(): void {
    if (this.raw) this.text(this.raw);
    this.raw = '';
    this.flush(this.seg);
    this.seg = '';
  }

  private tag(inner: string) {
    if (/[.?!…~]\s*$/.test(this.seg)) { this.flush(this.seg); this.seg = ''; }
    for (const name of inner.toLowerCase().split(/[\s,]+/)) {
      const c = TAGS[name.replace(/[_-]/g, '')];
      if (c) this.cue = mergeCue(this.cue, c);
    }
  }

  private text(t: string) {
    const c = cleanForSpeech(t);
    if (!c) return;
    this.onClean(c);
    this.seg += c;
    for (;;) {
      const m = /[.?!…~。]+["'”’)]*\s|\n/.exec(this.seg);
      let cut = m ? m.index + m[0].length : -1;
      if (cut < 0 && this.first) {
        const k = this.seg.search(/[,，]\s/);
        if (k >= 8) cut = k + 2;
      }
      if (cut < 0 && this.seg.length > 120) {
        const k = this.seg.lastIndexOf(' ', 120);
        cut = k > 20 ? k + 1 : 120;
      }
      if (cut < 0) return;
      this.flush(this.seg.slice(0, cut));
      this.seg = this.seg.slice(cut);
    }
  }

  private flush(s: string) {
    const text = s.replace(/\s+/g, ' ').trim();
    if (!text || !unitsOf(text)) return; // nothing speakable: keep cue for the next segment
    this.first = false;
    const cue = this.cue;
    this.cue = undefined;
    this.onSegment(text, cue);
  }
}

export class Conversation {
  private messages: ChatMessage[] = [];
  private state: ConvState = 'idle';
  private turn = 0;
  private abort: AbortController | null = null;
  private partial = '';
  private listenMode = false;
  private stt: Stt | null = null;
  private questions = 0;
  private waved = false;
  private events: ConversationEvents;
  private getSettings: () => ChatSettings;

  constructor(events: ConversationEvents, getSettings: () => ChatSettings) {
    this.events = events;
    this.getSettings = getSettings;
  }

  get history(): readonly ChatMessage[] { return this.messages; }

  async sendText(input: string): Promise<void> {
    const text = input.trim();
    if (!text) return;
    this.interrupt();
    const turn = ++this.turn;
    const ac = new AbortController();
    this.abort = ac;
    this.partial = '';
    this.messages.push({ role: 'user', content: text });
    this.events.onUserText(text, true);
    this.setState('thinking');

    const settings = this.getSettings();
    const live = () => turn === this.turn && !ac.signal.aborted;
    let shown = '', started = false, prevHadCue = false;
    let last: Promise<void> = Promise.resolve();
    let ttsError = '';

    const stream = new SegmentStream((seg, tagCue) => {
      const cue = tagCue ?? (prevHadCue ? undefined : this.heuristicCue(seg));
      prevHadCue = !!cue;
      const played = enqueue(synthesize(seg, settings, ac.signal), () => {
        if (!live()) return;
        if (!started) { started = true; this.setState('speaking'); }
        if (cue) this.events.onCue(cue);
        this.events.onSpoken?.(seg);
      });
      last = played.catch((e) => { if (live() && !ttsError) { ttsError = String(e?.message ?? e); this.events.onError(ttsError); } });
    }, (clean) => {
      shown += clean;
      if (live()) this.events.onAssistantText(shown.replace(/\s+/g, ' ').trim());
    });

    try {
      await streamChat(this.context(), settings, ac.signal, (d) => { this.partial += d; stream.push(d); });
      stream.end();
      if (!live()) return;
      this.messages.push({ role: 'assistant', content: this.partial.trim() });
      this.partial = '';
      await last;
    } catch (e) {
      if (!live()) return;
      this.partial = '';
      this.events.onError(String((e as Error)?.message ?? e));
      this.setState('error');
    }
    if (turn !== this.turn) return;
    this.abort = null;
    this.setState(this.listenMode ? 'listening' : 'idle');
  }

  startListening(): void {
    this.listenMode = true;
    this.stt ??= new Stt({
      onInterim: (t) => this.events.onUserText(t, false),
      onFinal: (t) => { void this.sendText(t); },
      onError: (err) => this.events.onError(`음성 인식 오류: ${err}`),
      onEnd: () => { if (this.state === 'listening') this.setState('idle'); },
    });
    this.stt.start();
    if (this.state === 'idle' || this.state === 'error') this.setState('listening');
    else this.stt.setMuted(true);
  }

  stopListening(): void {
    this.listenMode = false;
    this.stt?.stop();
    if (this.state === 'listening') this.setState('idle');
  }

  /** Abort generation + audio. Keeps what was generated so far in history. */
  interrupt(): void {
    const busy = !!this.abort;
    this.turn++;
    this.abort?.abort();
    this.abort = null;
    stopAll();
    if (this.partial.trim()) this.messages.push({ role: 'assistant', content: this.partial.trim() + '…' });
    this.partial = '';
    if (busy) this.setState(this.listenMode ? 'listening' : 'idle');
  }

  reset(): void {
    this.interrupt();
    this.messages = [];
    this.questions = 0; this.waved = false;
  }

  private setState(s: ConvState) {
    if (s === this.state) return;
    this.state = s;
    this.stt?.setMuted(s === 'thinking' || s === 'speaking'); // no listening while the twin talks (echo)
    this.events.onState(s);
  }

  private context(): ChatMessage[] {
    const out: ChatMessage[] = [];
    let chars = 0;
    for (let i = this.messages.length - 1; i >= 0 && out.length < MAX_CONTEXT_MSGS; i--) {
      chars += this.messages[i].content.length;
      if (chars > MAX_CONTEXT_CHARS && out.length) break;
      out.unshift(this.messages[i]);
    }
    if (out[0]?.role === 'assistant') out.shift();
    return [{ role: 'system', content: SYSTEM_PROMPT }, ...out];
  }

  // ponytail: keyword heuristics, restrained (only when no tag, never two cued sentences in a row).
  private heuristicCue(seg: string): AvatarCue | undefined {
    if (/^(네|넵|응|맞아요?|맞습니다|맞지|그럼요?|좋아요?|물론이?죠?)([\s,.!~]|$)/.test(seg)) return { gestures: ['nod'] };
    if (/^(아니요|아뇨|아니야|아닙니다)([\s,.!~]|$)|그렇지 않/.test(seg)) return { gestures: ['shake'] };
    if (/^(안녕|반가워|반갑습니다|어서 와|잘 가|또 봐)/.test(seg) && !this.waved) { this.waved = true; return { gestures: ['wave'] }; }
    if (/(잘 모르겠|모르겠어|글쎄)/.test(seg)) return { gestures: ['shrug'] };
    if (/^(나는|난|내가|저는|전|제가)\s/.test(seg) && Math.random() < 0.5) return { gestures: ['handOnChest'] };
    if (/(왜냐하면|그러니까|예를 들어|중요한 건|말하자면|첫째|둘째)/.test(seg) && Math.random() < 0.6) return { gestures: ['openPalms'] };
    if (/\?\s*$/.test(seg) && this.questions++ % 2 === 0) return { gestures: ['browRaise'], intensity: 0.5 };
    return undefined;
  }
}
