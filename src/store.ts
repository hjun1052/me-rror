// Local-only persistence. Face data lives in this browser's IndexedDB and only if the user saves it.
// The OpenRouter key stays in sessionStorage unless the user opts into remembering it.
import type { AvatarData } from './recon/reconstruct';
import type { ChatSettings } from './types';

const DB = 'merror', STORE = 'kv', KEY = 'avatar';

function open(): Promise<IDBDatabase> {
  return new Promise((res, rej) => {
    const r = indexedDB.open(DB, 1);
    r.onupgradeneeded = () => r.result.createObjectStore(STORE);
    r.onsuccess = () => res(r.result); r.onerror = () => rej(r.error);
  });
}
async function tx<T>(mode: IDBTransactionMode, f: (s: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const db = await open();
  return new Promise((res, rej) => {
    const req = f(db.transaction(STORE, mode).objectStore(STORE));
    req.onsuccess = () => { res(req.result); db.close(); }; req.onerror = () => { rej(req.error); db.close(); };
  });
}

const toBlob = (c: HTMLCanvasElement | Blob) => c instanceof Blob ? Promise.resolve(c) :
  new Promise<Blob>((res, rej) => c.toBlob(b => (b ? res(b) : rej(new Error('toBlob failed'))), 'image/png'));
async function toCanvas(b: HTMLCanvasElement | Blob) {
  if (!(b instanceof Blob)) return b;
  const bmp = await createImageBitmap(b);
  const c = document.createElement('canvas'); c.width = bmp.width; c.height = bmp.height;
  c.getContext('2d')!.drawImage(bmp, 0, 0); bmp.close();
  return c;
}

export async function saveAvatar(d: AvatarData) {
  const rec = { ...d, texture: await toBlob(d.texture), coverage: await toBlob(d.coverage), irisL: d.irisL ? await toBlob(d.irisL) : null, irisR: d.irisR ? await toBlob(d.irisR) : null, ears: d.ears ? await Promise.all(d.ears.map(async e => ({ ...e, image: await toBlob(e.image as HTMLCanvasElement | Blob) }))) : undefined };
  await tx('readwrite', s => s.put(rec, KEY));
}
export async function loadAvatar(): Promise<AvatarData | null> {
  const d = await tx<AvatarData | undefined>('readonly', s => s.get(KEY));
  if (!d) return null;
  return { ...d, texture: await toCanvas(d.texture), coverage: await toCanvas(d.coverage), irisL: d.irisL ? await toCanvas(d.irisL) : null, irisR: d.irisR ? await toCanvas(d.irisR) : null, ears: d.ears ? await Promise.all(d.ears.map(async e => ({ ...e, image: await toCanvas(e.image) }))) : undefined };
}
export async function hasSavedAvatar() { return (await tx<number>('readonly', s => s.count(KEY))) > 0; }
/** Removes every trace of face data and stored keys from this browser. */
export async function deleteAllData() {
  await new Promise<void>((res, rej) => { const r = indexedDB.deleteDatabase(DB); r.onsuccess = () => res(); r.onerror = () => rej(r.error); r.onblocked = () => res(); });
  localStorage.removeItem(SETTINGS_KEY); localStorage.removeItem(API_KEY); sessionStorage.removeItem(API_KEY);
}

const SETTINGS_KEY = 'merror.settings', API_KEY = 'merror.openrouterKey';
export const DEFAULT_SETTINGS: ChatSettings = { model: 'google/gemini-2.5-flash', apiKey: '', ttsEngine: 'edge', voice: 'ko-KR-SunHiNeural', rate: 1,
  body: { gender: 'male', avatar: 'Male_Adult_08', heightCm: 172, headScale: 1 } };

export function loadSettings(): ChatSettings & { rememberKey: boolean } {
  let s: Partial<ChatSettings> = {};
  try { s = JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? '{}'); } catch { /* corrupt -> defaults */ }
  const remembered = localStorage.getItem(API_KEY);
  return { ...DEFAULT_SETTINGS, ...s, apiKey: remembered ?? sessionStorage.getItem(API_KEY) ?? '', rememberKey: remembered !== null };
}
export function saveSettings(s: ChatSettings & { rememberKey: boolean }) {
  const { apiKey, rememberKey, ...rest } = s;
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(rest));
  localStorage.removeItem(API_KEY); sessionStorage.removeItem(API_KEY);
  if (apiKey) (rememberKey ? localStorage : sessionStorage).setItem(API_KEY, apiKey);
}
