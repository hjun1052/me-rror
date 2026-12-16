// MediaPipe canonical face mesh (468 verts, cm, +x = person's left, +y up, +z forward)
// plus semantic landmark groups. "L" / "R" always mean the PERSON's left / right.
import data from './canonicalData.json';

export const N_FACE = 468;
export const N_LM = 478; // + 10 iris landmarks
export const CANON_POS = new Float32Array(data.positions);
export const CANON_UV = new Float32Array(data.uvs);
export const CANON_TRIS: number[] = data.triangles;

export const FACE_OVAL = [356, 389, 251, 284, 332, 297, 338, 10, 109, 67, 103, 54, 21, 162, 127, 234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454];

export const LIPS = {
  outerUpper: [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291],
  outerLower: [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291],
  innerUpper: [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308],
  innerLower: [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308],
  cornerR: 61, cornerL: 291, innerCornerR: 78, innerCornerL: 308,
};

// Eye contours, ordered outer corner -> inner corner. Upper/lower share the corners.
export const EYE_R = {
  outer: 33, inner: 133,
  upper: [33, 246, 161, 160, 159, 158, 157, 173, 133],
  lower: [33, 7, 163, 144, 145, 153, 154, 155, 133],
  upper2: [130, 247, 30, 29, 27, 28, 56, 190, 243],
  lower2: [130, 25, 110, 24, 23, 22, 26, 112, 243],
  iris: [468, 469, 470, 471, 472],
};
export const EYE_L = {
  outer: 263, inner: 362,
  upper: [263, 466, 388, 387, 386, 385, 384, 398, 362],
  lower: [263, 249, 390, 373, 374, 380, 381, 382, 362],
  upper2: [359, 467, 260, 259, 257, 258, 286, 414, 463],
  lower2: [359, 255, 339, 254, 253, 252, 256, 341, 463],
  iris: [473, 474, 475, 476, 477],
};

export const BROW_R = { inner: [107, 66, 55, 65], mid: [105, 52, 53], outer: [70, 63, 46] };
export const BROW_L = { inner: [336, 296, 285, 295], mid: [334, 282, 283], outer: [300, 293, 276] };
export const FOREHEAD = [10, 151, 9, 109, 338, 67, 297, 108, 337, 69, 299];
export const NOSE = [1, 2, 4, 5, 6, 19, 94, 97, 98, 326, 327, 168, 195, 197, 48, 278, 64, 294, 129, 358];
export const NOSTRIL_R = [64, 98, 129, 48, 102];
export const NOSTRIL_L = [294, 327, 358, 278, 331];
export const CHEEK_R = [50, 101, 118, 117, 123, 205, 36, 187];
export const CHEEK_L = [280, 330, 347, 346, 352, 425, 266, 411];
export const CHIN = [152, 175, 199, 200, 18, 171, 396, 208, 428, 32, 262, 140, 369, 377, 148];
// Rigid-ish upper-face points used for pose alignment when expressions change the lower face.
export const STABLE = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 33, 133, 263, 362, 234, 454, 127, 356, 21, 251, 54, 284, 103, 332, 70, 300];

export function canonVertex(i: number): [number, number, number] {
  return [CANON_POS[i * 3], CANON_POS[i * 3 + 1], CANON_POS[i * 3 + 2]];
}

/** Triangles of the canonical mesh with the eye openings and the mouth slit removed. */
export function openedTriangles(): number[] {
  const sets = [
    new Set([...EYE_R.upper, ...EYE_R.lower]),
    new Set([...EYE_L.upper, ...EYE_L.lower]),
    new Set([...LIPS.innerUpper, ...LIPS.innerLower]),
  ];
  const out: number[] = [];
  for (let t = 0; t < CANON_TRIS.length; t += 3) {
    const a = CANON_TRIS[t], b = CANON_TRIS[t + 1], c = CANON_TRIS[t + 2];
    if (sets.some(s => s.has(a) && s.has(b) && s.has(c))) continue;
    out.push(a, b, c);
  }
  return out;
}
