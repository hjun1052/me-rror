// Converts MediaPipe's canonical_face_model.obj into compact JSON used by the app.
// Source: google-ai-edge/mediapipe (Apache-2.0) modules/face_geometry/data/canonical_face_model.obj
import fs from 'fs';
const [src, out] = process.argv.slice(2);
const V = [], T = [], F = [], map = [];
for (const l of fs.readFileSync(src, 'utf8').split('\n')) {
  const p = l.trim().split(/\s+/);
  if (p[0] === 'v') V.push(...p.slice(1, 4).map(Number));
  if (p[0] === 'vt') T.push(...p.slice(1, 3).map(Number));
  if (p[0] === 'f') {
    const vs = p.slice(1).map(s => s.split('/').map(Number));
    for (const [v, t] of vs) {
      if (map[v - 1] !== undefined && map[v - 1] !== t - 1) throw new Error('vertex has 2 uvs');
      map[v - 1] = t - 1;
    }
    F.push(...vs.map(([v]) => v - 1));
  }
}
const r = (a, d) => a.map(x => +x.toFixed(d));
const uvs = map.flatMap(t => [T[t * 2], T[t * 2 + 1]]);
fs.writeFileSync(out, JSON.stringify({ positions: r(V, 5), uvs: r(uvs, 6), triangles: F }));
console.log('verts', V.length / 3, 'uvs', T.length / 2, 'tris', F.length / 3);
