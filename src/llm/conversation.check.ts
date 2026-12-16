/// <reference types="node" />
// Self-check: node src/llm/conversation.check.ts
import assert from 'node:assert/strict';
import { SegmentStream } from './conversation.ts';

const segs: [string, string | undefined][] = [];
let clean = '';
const s = new SegmentStream((t, c) => segs.push([t, c ? JSON.stringify(c) : undefined]), (t) => { clean += t; });
// tags split across deltas, short first clause, markdown/emoji stripped
for (const d of ['[ha', 'ppy] 안녕, 반가', '워! **오늘**은 😀 어땠어', '? [n', 'od]그래', ' 좋아. 그럼 [1] 끝'])
  s.push(d);
s.end();
console.log(segs, JSON.stringify(clean));
assert.equal(segs[0][0], '안녕, 반가워!');               // clause too short to split early
assert.ok(!clean.includes('[happy]') && !clean.includes('*') && !clean.includes('😀'));
assert.match(segs[0][1]!, /happy/);
const nod = segs.find(([t]) => t.startsWith('그래'));
assert.ok(nod && nod[1]?.includes('nod'), 'nod cue on the sentence after the tag');
assert.ok(segs.some(([t]) => t.includes('[1]')), 'non-tag brackets kept');
const first: string[] = [];
const s2 = new SegmentStream((t) => first.push(t), () => {});
s2.push('그러니까 내 말은 말이야, 오늘 하루가 길었다는 거지, 알지');
assert.equal(first[0], '그러니까 내 말은 말이야,');       // first chunk = early clause for latency
assert.equal(first.length, 1);                           // later commas don't split
console.log('conversation.check: ok');
