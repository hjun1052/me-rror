// One step of Loop subdivision with boundary rules. The operator is linear in vertex data, so
// positions and every blendshape delta are subdivided with the same weights (morphs stay exact).
export interface SubdivAttr { data: Float32Array; size: number; smooth: boolean }

/** `corners`: vertices kept fixed (where two boundary curves meet, e.g. a UV seam hitting the face oval). */
export function loopSubdivide(index: ArrayLike<number>, nVerts: number, attrs: SubdivAttr[], corners = new Set<number>()) {
  const edgeKey = (a: number, b: number) => (a < b ? a * nVerts + b : b * nVerts + a);
  const opp = new Map<number, number[]>(); // edge -> opposite vertices
  const nb = Array.from({ length: nVerts }, () => new Set<number>());
  for (let t = 0; t < index.length; t += 3) for (let k = 0; k < 3; k++) {
    const a = index[t + k], b = index[t + (k + 1) % 3], c = index[t + (k + 2) % 3];
    const key = edgeKey(a, b);
    (opp.get(key) ?? opp.set(key, []).get(key)!).push(c);
    nb[a].add(b); nb[b].add(a);
  }
  const edgeId = new Map<number, number>();
  let next = nVerts;
  for (const key of opp.keys()) edgeId.set(key, next++);
  const bnb: number[][] = Array.from({ length: nVerts }, () => []); // boundary neighbours
  for (const [key, o] of opp) if (o.length === 1) {
    const a = Math.floor(key / nVerts), b = key % nVerts; bnb[a].push(b); bnb[b].push(a);
  }

  const out = attrs.map(at => {
    const { data: d, size: n } = at;
    const o = new Float32Array(next * n);
    for (let v = 0; v < nVerts; v++) {
      if (!at.smooth || !nb[v].size || corners.has(v) || bnb[v].length > 2) { for (let c = 0; c < n; c++) o[v * n + c] = d[v * n + c]; continue; }
      if (bnb[v].length >= 2) {
        const [a, b] = bnb[v];
        for (let c = 0; c < n; c++) o[v * n + c] = 0.75 * d[v * n + c] + 0.125 * (d[a * n + c] + d[b * n + c]);
        continue;
      }
      const k = nb[v].size;
      const beta = k === 3 ? 3 / 16 : 3 / (8 * k);
      for (let c = 0; c < n; c++) {
        let sum = 0; for (const u of nb[v]) sum += d[u * n + c];
        o[v * n + c] = (1 - k * beta) * d[v * n + c] + beta * sum;
      }
    }
    for (const [key, op] of opp) {
      const a = Math.floor(key / nVerts), b = key % nVerts, e = edgeId.get(key)!;
      for (let c = 0; c < n; c++) {
        o[e * n + c] = !at.smooth || op.length !== 2
          ? 0.5 * (d[a * n + c] + d[b * n + c])
          : 0.375 * (d[a * n + c] + d[b * n + c]) + 0.125 * (d[op[0] * n + c] + d[op[1] * n + c]);
      }
    }
    return o;
  });

  const idx = new Uint32Array(index.length * 4);
  for (let t = 0, w = 0; t < index.length; t += 3) {
    const [a, b, c] = [index[t], index[t + 1], index[t + 2]];
    const ab = edgeId.get(edgeKey(a, b))!, bc = edgeId.get(edgeKey(b, c))!, ca = edgeId.get(edgeKey(c, a))!;
    idx.set([a, ab, ca, ab, b, bc, ca, bc, c, ab, bc, ca], w); w += 12;
  }
  return { index: idx, nVerts: next, attrs: out };
}

/** Average normals of vertices that share a position (UV seams, face/shell seam). */
export function weldNormals(pos: ArrayLike<number>, normals: Float32Array) {
  const groups = new Map<string, number[]>();
  for (let i = 0; i < pos.length / 3; i++) {
    const k = `${pos[i * 3].toFixed(3)},${pos[i * 3 + 1].toFixed(3)},${pos[i * 3 + 2].toFixed(3)}`;
    (groups.get(k) ?? groups.set(k, []).get(k)!).push(i);
  }
  for (const g of groups.values()) {
    if (g.length < 2) continue;
    let x = 0, y = 0, z = 0;
    for (const i of g) { x += normals[i * 3]; y += normals[i * 3 + 1]; z += normals[i * 3 + 2]; }
    const l = Math.hypot(x, y, z) || 1;
    for (const i of g) normals.set([x / l, y / l, z / l], i * 3);
  }
}

/** Vertices whose position is shared by 3+ vertices: seam junctions that must not move. */
export function seamCorners(pos: ArrayLike<number>): Set<number> {
  const groups = new Map<string, number[]>();
  for (let i = 0; i < pos.length / 3; i++) {
    const k = `${pos[i * 3].toFixed(3)},${pos[i * 3 + 1].toFixed(3)},${pos[i * 3 + 2].toFixed(3)}`;
    (groups.get(k) ?? groups.set(k, []).get(k)!).push(i);
  }
  return new Set([...groups.values()].filter(g => g.length >= 3).flat());
}
