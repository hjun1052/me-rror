// The dense render/refinement mesh: the base head mesh (landmarks + skull shell) after `LEVELS` Loop
// subdivision steps. Loop is linear, so any per-vertex quantity on the base mesh (morph deltas, per-view
// image positions) maps onto the dense mesh with the same operator.
import { loopSubdivide, seamCorners, type SubdivAttr } from '../avatar/subdivide';
import type { HeadMesh } from './head';

export const LEVELS = 2;

export interface RenderMesh {
  index: Uint32Array; nVerts: number; positions: Float32Array; uvs: Float32Array;
  /** Subdivide extra base-mesh attributes onto this mesh (smooth=true for geometric quantities). */
  apply(attrs: SubdivAttr[]): Float32Array[];
}

export function buildRenderMesh(head: HeadMesh, basePositions = head.positions): RenderMesh {
  // Topology + seam corners per level are fixed by the base mesh; recompute them once.
  const levels: { index: Uint32Array | ArrayLike<number>; n: number; corners: Set<number> }[] = [];
  let index: ArrayLike<number> = head.index, n = head.nVerts, pos = basePositions;
  for (let l = 0; l < LEVELS; l++) {
    const corners = seamCorners(pos);
    levels.push({ index, n, corners });
    const r = loopSubdivide(index, n, [{ data: pos, size: 3, smooth: true }], corners);
    index = r.index; n = r.nVerts; pos = r.attrs[0];
  }
  const apply = (attrs: SubdivAttr[]) => {
    let cur = attrs.map(a => a.data);
    for (const lv of levels) {
      cur = loopSubdivide(lv.index, lv.n, cur.map((d, i) => ({ data: d, size: attrs[i].size, smooth: attrs[i].smooth })), lv.corners).attrs;
    }
    return cur;
  };
  const uvs = apply([{ data: head.uvs, size: 2, smooth: false }])[0];
  return { index: index as Uint32Array, nVerts: n, positions: pos, uvs, apply };
}

/** Vertex adjacency for smoothing / harmonic solves. */
export function adjacency(index: ArrayLike<number>, n: number): Int32Array[] {
  const nb = Array.from({ length: n }, () => new Set<number>());
  for (let t = 0; t < index.length; t += 3) for (let k = 0; k < 3; k++) {
    const a = index[t + k], b = index[t + (k + 1) % 3]; nb[a].add(b); nb[b].add(a);
  }
  return nb.map(s => Int32Array.from(s));
}

/** Boundary loops (ordered vertex rings) of a triangle mesh. */
export function boundaryLoops(index: ArrayLike<number>): number[][] {
  const count = new Map<string, number>(), dir = new Map<number, number>();
  for (let t = 0; t < index.length; t += 3) for (let k = 0; k < 3; k++) {
    const a = index[t + k], b = index[t + (k + 1) % 3];
    const key = a < b ? `${a},${b}` : `${b},${a}`;
    count.set(key, (count.get(key) ?? 0) + 1);
  }
  for (let t = 0; t < index.length; t += 3) for (let k = 0; k < 3; k++) {
    const a = index[t + k], b = index[t + (k + 1) % 3];
    if (count.get(a < b ? `${a},${b}` : `${b},${a}`) === 1) dir.set(a, b);
  }
  const seen = new Set<number>(), loops: number[][] = [];
  for (const s of dir.keys()) {
    if (seen.has(s)) continue;
    const loop: number[] = []; let v = s;
    while (!seen.has(v) && dir.has(v)) { seen.add(v); loop.push(v); v = dir.get(v)!; }
    loops.push(loop);
  }
  return loops;
}
