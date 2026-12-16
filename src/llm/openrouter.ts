// OpenRouter chat streaming + model list, via the local /api proxy.
import type { ChatSettings } from '../types.ts';

export interface ChatMessage { role: 'system' | 'user' | 'assistant'; content: string }
export interface ModelInfo { id: string; name: string; context_length: number | null }

function headers(settings: Pick<ChatSettings, 'apiKey'>): Record<string, string> {
  const h: Record<string, string> = { 'Content-Type': 'application/json' };
  if (settings.apiKey?.trim()) h['X-OpenRouter-Key'] = settings.apiKey.trim();
  return h;
}

/** Streams the completion; calls onDelta per content delta. Resolves with the full text. */
export async function streamChat(
  messages: ChatMessage[], settings: ChatSettings, signal: AbortSignal, onDelta: (delta: string) => void,
): Promise<string> {
  const res = await fetch('/api/chat', {
    method: 'POST', headers: headers(settings), signal,
    body: JSON.stringify({ model: settings.model, messages, stream: true, temperature: 0.8, max_tokens: 600 }),
  });
  if (!res.ok || !res.body) {
    const body = await res.text().catch(() => '');
    let msg = body;
    try { msg = JSON.parse(body).error?.message ?? body; } catch { /* plain text */ }
    throw new Error(`chat ${res.status}: ${msg.slice(0, 300)}`);
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = '', full = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += value;
    let nl: number;
    while ((nl = buf.indexOf('\n')) >= 0) {
      const line = buf.slice(0, nl).replace(/\r$/, '');
      buf = buf.slice(nl + 1);
      if (!line.startsWith('data:')) continue; // blank lines, ": OPENROUTER PROCESSING" comments
      const data = line.slice(5).trim();
      if (data === '[DONE]') return full;
      let json;
      try { json = JSON.parse(data); } catch { continue; }
      if (json.error) throw new Error(`chat: ${json.error.message ?? JSON.stringify(json.error)}`);
      const delta: string | undefined = json.choices?.[0]?.delta?.content;
      if (delta) { full += delta; onDelta(delta); }
    }
  }
  return full;
}

export async function listModels(settings?: Pick<ChatSettings, 'apiKey'>): Promise<ModelInfo[]> {
  const res = await fetch('/api/models', { headers: settings ? headers(settings) : undefined });
  if (!res.ok) throw new Error(`models ${res.status}`);
  return res.json();
}
