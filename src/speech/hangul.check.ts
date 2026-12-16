/// <reference types="node" />
// Self-check: node src/speech/hangul.check.ts
import assert from 'node:assert/strict';
import { alignToRegions, alignToWords, sinoKorean, textToPhones, textToVisemes } from './hangul.ts';

const vs = (t: string) => textToPhones(t).filter((p) => p.v).map((p) => p.v).join(' ');

assert.equal(vs('밤'), 'PP aa PP');
assert.equal(vs('우유'), 'U I U');                 // ㅇ silent, ㅠ = I glide -> U
assert.equal(vs('와'), 'U aa');                    // rounded start, glide to open
assert.equal(vs('먹어'), 'PP aa kk aa');           // liaison: coda ㄱ moves to next onset; ㅓ unrounded
assert.equal(vs('좋아'), 'CH O aa');               // ㅎ coda dropped before ㅇ
assert.equal(vs('😀 !!'), '');
assert.equal(sinoKorean('2024'), '이천이십사');
assert.equal(sinoKorean('10000'), '만');
assert.equal(sinoKorean('115'), '백십오');
assert.equal(vs('3'), 'SS aa PP');                 // 삼
assert.ok(vs('Hello AI').length > 0);

const keys = textToVisemes('안녕하세요, 오늘 기분 어때요?', 2.5);
assert.ok(keys.length > 10);
for (let i = 1; i < keys.length; i++) assert.ok(keys[i].time >= keys[i - 1].time);
const end = keys[keys.length - 1].time + keys[keys.length - 1].dur;
assert.ok(Math.abs(end - 2.5) < 1e-6, `ends at duration (${end})`);
// comma pause leaves a gap after 세요
const gaps = keys.slice(1).map((k, i) => k.time - (keys[i].time + keys[i].dur));
assert.ok(Math.max(...gaps) > 0.1);

const words = [{ text: '안녕하세요', start: 0.1, dur: 0.96 }, { text: '오늘', start: 1.34, dur: 0.33 }];
const wk = alignToWords(words);
for (const k of wk) {
  const w = words.find((w) => k.time >= w.start - 1e-9 && k.time + k.dur <= w.start + w.dur + 1e-9);
  assert.ok(w, `key ${k.viseme}@${k.time} inside a word span`);
}

const regions = [{ start: 0.1, end: 0.9 }, { start: 1.2, end: 1.8 }];
const rk = alignToRegions('안녕하세요 오늘', regions);
assert.ok(rk.length > 5);
for (const k of rk) assert.ok(regions.some((r) => k.time >= r.start - 1e-9 && k.time + k.dur <= r.end + 1e-9), 'key inside voiced region');

console.log('hangul.check: ok', { phones: vs('안녕하세요'), keys: keys.length, wordKeys: wk.length, regionKeys: rk.length });
