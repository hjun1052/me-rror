// Shared contracts between the 3D avatar side and the speech/LLM side.

// Oculus/Meta 15-viseme set (language-agnostic mouth shapes).
export type Viseme =
  | 'sil' | 'PP' | 'FF' | 'TH' | 'DD' | 'kk' | 'CH' | 'SS' | 'nn' | 'RR'
  | 'aa' | 'E' | 'I' | 'O' | 'U';
export const VISEMES: Viseme[] = ['sil', 'PP', 'FF', 'TH', 'DD', 'kk', 'CH', 'SS', 'nn', 'RR', 'aa', 'E', 'I', 'O', 'U'];

/** One timed mouth target. `time`/`dur` in seconds from the start of the audio chunk. */
export interface VisemeKey { time: number; dur: number; viseme: Viseme; weight: number; /** Syllable vowel (timing anchor). */ nuc?: boolean }

/** Sampled every animation frame by the avatar. */
export interface MouthState {
  speaking: boolean;
  /** 0..1 loudness of the audio currently playing (0 when not measurable). */
  level: number;
  /** Coarticulated weights, 0..1, already smoothed. Missing keys = 0. */
  visemes: Partial<Record<Viseme, number>>;
}

export type Emotion = 'neutral' | 'happy' | 'sad' | 'surprised' | 'angry' | 'thinking' | 'curious' | 'concerned';
export type Gesture = 'nod' | 'shake' | 'tilt' | 'browRaise' | 'lookAway' | 'wave' | 'shrug' | 'openPalms' | 'handOnChest';

/** Non-verbal cue attached to a sentence; fired when that sentence starts playing. */
export interface AvatarCue { emotion?: Emotion; intensity?: number; gestures?: Gesture[] }

export type ConvState = 'idle' | 'listening' | 'thinking' | 'speaking' | 'error';

export type TtsEngine = 'edge' | 'openai' | 'browser';

export interface ChatSettings {
  model: string;
  /** Optional user-entered OpenRouter key. If empty, the local server's env key is used. */
  apiKey: string;
  ttsEngine: TtsEngine;
  voice: string;
  /** Speech rate multiplier, 1 = normal. */
  rate: number;
  /** Full body under the scanned head; null = head and shoulders only. */
  body?: import('./avatar/body').BodyOptions | null;
}
