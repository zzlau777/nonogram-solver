import { mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
interface Line {
  n: number;
  states: number;
  transE: Int32Array;
  transF: Int32Array;
  accept: Uint8Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  alpha: Float64Array;
  beta: Float64Array;
  memo: Map<string, Int8Array>;
}
function buildLine(clue: number[], n: number): Line {
  const k = clue.length;
  const runBase: number[] = [];
  let s = k + 1;
  for (let j = 0; j < k; j++) {
    runBase.push(s);
    s += clue[j]!;
  }
  const transE = new Int32Array(s).fill(-1);
  const transF = new Int32Array(s).fill(-1);
  for (let j = 0; j <= k; j++) {
    transE[j] = j;
    if (j < k) transF[j] = runBase[j]!;
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let t = 1; t <= len; t++) {
      const idx = runBase[j]! + t - 1;
      if (t < len) transF[idx] = idx + 1;
      else transE[idx] = j + 1;
    }
  }
  const accept = new Uint8Array(s);
  accept[k] = 1;
  if (k > 0) accept[runBase[k - 1]! + clue[k - 1]! - 1] = 1;
  return {
    n,
    states: s,
    transE,
    transF,
    accept,
    fwd: new Uint8Array((n + 1) * s),
    bwd: new Uint8Array((n + 1) * s),
    alpha: new Float64Array((n + 1) * s),
    beta: new Float64Array((n + 1) * s),
    memo: new Map(),
  };
}
let lineSolveCalls = 0;
const BP_WEIGHT = 20;
let memoMisses = 0;
const MISS_WEIGHT = 8;
function workUsed(): number {
  return lineSolveCalls + memoMisses * MISS_WEIGHT + bpCalls * BP_WEIGHT;
}
let liveLines: Line[] = [];
let memoTotal = 0;
const MEMO_TOTAL_CAP = 250000;
const changedScratch = new Int32Array(8192);
function solveLine(line: Line, grid: Int8Array, off: number, stride: number): number {
  lineSolveCalls++;
  let key = '';
  for (let i = 0; i < line.n; i++) key += grid[off + i * stride]! + 1;
  const hit = line.memo.get(key);
  if (hit !== undefined) {
    if (hit.length === 1) return -1;
    for (let j = 0; j < hit.length; j += 2) {
      const pos = hit[j]!;
      grid[off + pos * stride] = hit[j + 1]!;
      changedScratch[j / 2] = pos;
    }
    return hit.length / 2;
  }
  memoMisses++;
  const r = solveLineRaw(line, grid, off, stride);
  if (memoTotal >= MEMO_TOTAL_CAP) {
    for (const L of liveLines) L.memo.clear();
    memoTotal = 0;
  }
  if (r < 0) {
    line.memo.set(key, new Int8Array(1));
    memoTotal++;
    return r;
  }
  const rec = new Int8Array(r * 2);
  for (let j = 0; j < r; j++) {
    const pos = changedScratch[j]!;
    rec[j * 2] = pos;
    rec[j * 2 + 1] = grid[off + pos * stride]!;
  }
  line.memo.set(key, rec);
  memoTotal++;
  return r;
}
function solveLineRaw(line: Line, grid: Int8Array, off: number, stride: number): number {
  const { n, states: S, transE, transF, accept, fwd, bwd } = line;
  fwd.fill(0);
  fwd[0] = 1;
  for (let i = 0; i < n; i++) {
    const c = grid[off + i * stride]!;
    const o = i * S;
    const no = (i + 1) * S;
    for (let st = 0; st < S; st++) {
      if (!fwd[o + st]) continue;
      if (c !== 1) { const t = transE[st]!; if (t >= 0) fwd[no + t] = 1; }
      if (c !== 0) { const t = transF[st]!; if (t >= 0) fwd[no + t] = 1; }
    }
  }
  let alive = false;
  for (let st = 0; st < S; st++) if (fwd[n * S + st] && accept[st]) { alive = true; break; }
  if (!alive) return -1;
  bwd.fill(0);
  for (let st = 0; st < S; st++) if (accept[st]) bwd[n * S + st] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const c = grid[off + i * stride]!;
    const o = i * S;
    const no = (i + 1) * S;
    for (let st = 0; st < S; st++) {
      let ok = false;
      if (c !== 1) { const t = transE[st]!; if (t >= 0 && bwd[no + t]) ok = true; }
      if (!ok && c !== 0) { const t = transF[st]!; if (t >= 0 && bwd[no + t]) ok = true; }
      bwd[o + st] = ok ? 1 : 0;
    }
  }
  let changed = 0;
  for (let i = 0; i < n; i++) {
    const gi = off + i * stride;
    if (grid[gi] !== -1) continue;
    const o = i * S;
    const no = (i + 1) * S;
    let canE = false;
    let canF = false;
    for (let st = 0; st < S; st++) {
      if (!fwd[o + st]) continue;
      const te = transE[st]!;
      if (te >= 0 && bwd[no + te]) canE = true;
      const tf = transF[st]!;
      if (tf >= 0 && bwd[no + tf]) canF = true;
      if (canE && canF) break;
    }
    if (!canE && !canF) return -1;
    if (!canE) { grid[gi] = 1; changedScratch[changed++] = i; }
    else if (!canF) { grid[gi] = 0; changedScratch[changed++] = i; }
  }
  return changed;
}
const failLines = new Set<number>();
interface Puzzle {
  w: number;
  h: number;
  rowLines: Line[];
  colLines: Line[];
}
function propagate(
  p: Puzzle,
  grid: Int8Array,
  seedRows: Set<number>,
  seedCols: Set<number>,
  budget: number,
): boolean {
  const rowQ: number[] = [...seedRows];
  const colQ: number[] = [...seedCols];
  const inRow = new Uint8Array(p.h);
  const inCol = new Uint8Array(p.w);
  for (const r of rowQ) inRow[r] = 1;
  for (const c of colQ) inCol[c] = 1;
  let ri = 0;
  let ci = 0;
  let used = 0;
  while (ri < rowQ.length || ci < colQ.length) {
    while (ri < rowQ.length) {
      if (used >= budget) return true;
      const r = rowQ[ri++]!;
      inRow[r] = 0;
      used++;
      const ch = solveLine(p.rowLines[r]!, grid, r * p.w, 1);
      if (ch < 0) { failLines.add(r); return false; }
      for (let k = 0; k < ch; k++) {
        const c = changedScratch[k]!;
        if (!inCol[c]) { inCol[c] = 1; colQ.push(c); }
      }
    }
    while (ci < colQ.length) {
      if (used >= budget) return true;
      const c = colQ[ci++]!;
      inCol[c] = 0;
      used++;
      const ch = solveLine(p.colLines[c]!, grid, c, p.w);
      if (ch < 0) { failLines.add(p.h + c); return false; }
      for (let k = 0; k < ch; k++) {
        const r = changedScratch[k]!;
        if (!inRow[r]) { inRow[r] = 1; rowQ.push(r); }
      }
    }
  }
  return true;
}
function allRows(p: Puzzle): Set<number> {
  return new Set(Array.from({ length: p.h }, (_, i) => i));
}
function allCols(p: Puzzle): Set<number> {
  return new Set(Array.from({ length: p.w }, (_, i) => i));
}
const BP_DAMP = 0.5;
const LOGIT_CAP = 25;
let bpCalls = 0;
function lineMessages(
  line: Line,
  grid: Int8Array,
  off: number,
  stride: number,
  cav: Float64Array,
  out: Float64Array,
): void {
  const { n, states: S, transE, transF, accept, alpha, beta } = line;
  bpCalls++;
  const wf = new Float64Array(n);
  const we = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const c = grid[off + i * stride]!;
    if (c === 1) { wf[i] = 1; we[i] = 0; }
    else if (c === 0) { wf[i] = 0; we[i] = 1; }
    else {
      const q = 1 / (1 + Math.exp(-cav[off + i * stride]!));
      wf[i] = q;
      we[i] = 1 - q;
    }
  }
  alpha.fill(0);
  alpha[0] = 1;
  for (let i = 0; i < n; i++) {
    const o = i * S;
    const no = (i + 1) * S;
    let mx = 0;
    for (let st = 0; st < S; st++) {
      const v = alpha[o + st]!;
      if (v === 0) continue;
      const te = transE[st]!;
      if (te >= 0 && we[i]! > 0) alpha[no + te] = alpha[no + te]! + v * we[i]!;
      const tf = transF[st]!;
      if (tf >= 0 && wf[i]! > 0) alpha[no + tf] = alpha[no + tf]! + v * wf[i]!;
    }
    for (let st = 0; st < S; st++) if (alpha[no + st]! > mx) mx = alpha[no + st]!;
    if (mx > 0) for (let st = 0; st < S; st++) alpha[no + st] = alpha[no + st]! / mx;
  }
  beta.fill(0);
  for (let st = 0; st < S; st++) if (accept[st]) beta[n * S + st] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const o = i * S;
    const no = (i + 1) * S;
    let mx = 0;
    for (let st = 0; st < S; st++) {
      let ways = 0;
      const te = transE[st]!;
      if (te >= 0) ways += we[i]! * beta[no + te]!;
      const tf = transF[st]!;
      if (tf >= 0) ways += wf[i]! * beta[no + tf]!;
      beta[o + st] = ways;
      if (ways > mx) mx = ways;
    }
    if (mx > 0) for (let st = 0; st < S; st++) beta[o + st] = beta[o + st]! / mx;
  }
  for (let i = 0; i < n; i++) {
    if (grid[off + i * stride] !== -1) { out[i] = 0; continue; }
    const o = i * S;
    const no = (i + 1) * S;
    let fillW = 0;
    let emptyW = 0;
    for (let st = 0; st < S; st++) {
      const v = alpha[o + st]!;
      if (v === 0) continue;
      const tf = transF[st]!;
      if (tf >= 0) fillW += v * beta[no + tf]!;
      const te = transE[st]!;
      if (te >= 0) emptyW += v * beta[no + te]!;
    }
    if (fillW === 0 && emptyW === 0) out[i] = 0;
    else if (emptyW === 0) out[i] = LOGIT_CAP;
    else if (fillW === 0) out[i] = -LOGIT_CAP;
    else out[i] = Math.max(-LOGIT_CAP, Math.min(LOGIT_CAP, Math.log(fillW / emptyW)));
  }
}
function runBP(p: Puzzle, grid: Int8Array, mR: Float64Array, mC: Float64Array, sweeps: number): Float64Array {
  const out = new Float64Array(Math.max(p.w, p.h));
  const bel = new Float64Array(grid.length);
  for (let sweep = 0; sweep < sweeps; sweep++) {
    if (workUsed() > WORK_LIMIT) { workLimitHit = true; break; }
    let maxDelta = 0;
    for (let y = 0; y < p.h; y++) {
      lineMessages(p.rowLines[y]!, grid, y * p.w, 1, mC, out);
      for (let x = 0; x < p.w; x++) {
        const idx = y * p.w + x;
        if (grid[idx] !== -1) continue;
        const nv = mR[idx]! + BP_DAMP * (out[x]! - mR[idx]!);
        const d = Math.abs(nv - mR[idx]!);
        if (d > maxDelta) maxDelta = d;
        mR[idx] = nv;
      }
    }
    for (let x = 0; x < p.w; x++) {
      lineMessages(p.colLines[x]!, grid, x, p.w, mR, out);
      for (let y = 0; y < p.h; y++) {
        const idx = y * p.w + x;
        if (grid[idx] !== -1) continue;
        const nv = mC[idx]! + BP_DAMP * (out[y]! - mC[idx]!);
        const d = Math.abs(nv - mC[idx]!);
        if (d > maxDelta) maxDelta = d;
        mC[idx] = nv;
      }
    }
    if (maxDelta < 1e-3) break;
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== -1) bel[i] = grid[i]!;
    else bel[i] = 1 / (1 + Math.exp(-(mR[i]! + mC[i]!)));
  }
  return bel;
}
let dfsNodes = 0;
let workLimitHit = false;
let searchNodes = 0;
const FULL_NODE_LIMIT = 6;
let repairCap = 600000;
const DFS_NODE_LIMIT = 200000;
let WORK_LIMIT = 2500000;
const DECIMATE_WORK_CAP = 900000;
function unknownsOf(grid: Int8Array): number {
  let u = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === -1) u++;
  return u;
}
function decimateToStall(
  p: Puzzle,
  grid: Int8Array,
  bel0: Float64Array,
  mR: Float64Array,
  mC: Float64Array,
  threshold: number,
  bpSweeps = 12,
): { kind: 'solved' | 'stalled' | 'contra'; work: Int8Array; bel: Float64Array } {
  let work = Int8Array.from(grid);
  const wmR = Float64Array.from(mR);
  const wmC = Float64Array.from(mC);
  let bel = bel0;
  for (let round = 0; round < 200; round++) {
    if (workUsed() > DECIMATE_WORK_CAP) return { kind: 'stalled', work, bel };
    const roundStart = Int8Array.from(work);
    const cand: number[] = [];
    for (let i = 0; i < work.length; i++) {
      if (work[i] === -1 && Math.abs(bel[i]! - 0.5) >= threshold) cand.push(i);
    }
    if (cand.length === 0) return { kind: 'stalled', work, bel };
    cand.sort((a, b) => Math.abs(bel[b]! - 0.5) - Math.abs(bel[a]! - 0.5));
    let k = cand.length;
    let committed = false;
    while (k >= 1) {
      const trial = Int8Array.from(work);
      const seedR = new Set<number>();
      const seedC = new Set<number>();
      for (let j = 0; j < k; j++) {
        const i = cand[j]!;
        trial[i] = bel[i]! > 0.5 ? 1 : 0;
        seedR.add(Math.floor(i / p.w));
        seedC.add(i % p.w);
      }
      if (propagate(p, trial, seedR, seedC, Infinity)) {
        work = trial;
        committed = true;
        break;
      }
      if (k === 1) {
        const i = cand[0]!;
        work[i] = bel[i]! > 0.5 ? 0 : 1;
        if (!propagate(p, work, new Set([Math.floor(i / p.w)]), new Set([i % p.w]), Infinity)) {
          return { kind: 'stalled', work: roundStart, bel };
        }
        committed = true;
        break;
      }
      k = Math.floor(k / 2);
    }
    if (!committed) return { kind: 'stalled', work, bel };
    if (unknownsOf(work) === 0) return { kind: 'solved', work, bel };
    if (bpSweeps > 0) {
      bel = runBP(p, work, wmR, wmC, bpSweeps);
      if (workLimitHit) return { kind: 'stalled', work, bel };
    }
  }
  return { kind: 'stalled', work, bel };
}
function componentsOf(p: Puzzle, variable: Set<number>): { order: number[]; compOf: Int32Array } {
  const parent = new Map<number, number>();
  const find = (a: number): number => {
    let r = a;
    while (parent.get(r) !== r) r = parent.get(r)!;
    let x = a;
    while (parent.get(x) !== x) {
      const nxt = parent.get(x)!;
      parent.set(x, r);
      x = nxt;
    }
    return r;
  };
  for (const i of variable) parent.set(i, i);
  const union = (a: number, b: number) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent.set(ra, rb);
  };
  const byRow = new Map<number, number>();
  const byCol = new Map<number, number>();
  for (const i of variable) {
    const y = Math.floor(i / p.w);
    const x = i % p.w;
    const pr = byRow.get(y);
    if (pr === undefined) byRow.set(y, i);
    else union(pr, i);
    const pc = byCol.get(x);
    if (pc === undefined) byCol.set(x, i);
    else union(pc, i);
  }
  const groups = new Map<number, number[]>();
  for (const i of variable) {
    const r = find(i);
    const arr = groups.get(r);
    if (arr) arr.push(i);
    else groups.set(r, [i]);
  }
  const comps = [...groups.values()].sort((a, b) => a.length - b.length);
  const order: number[] = [];
  const compOf = new Int32Array(p.w * p.h).fill(-1);
  comps.forEach((cells, id) => {
    for (const i of cells) {
      order.push(i);
      compOf[i] = id;
    }
  });
  return { order, compOf };
}
function repairDFS(
  p: Puzzle,
  g: Int8Array,
  bel: Float64Array,
  cand: Int8Array,
  order: number[],
  compOf: Int32Array,
): Int8Array | null {
  if (dfsNodes > DFS_NODE_LIMIT || workUsed() > WORK_LIMIT) {
    workLimitHit = true;
    return null;
  }
  dfsNodes++;
  let best = -1;
  let bestAbs = -1;
  let curComp = -1;
  for (const i of order) {
    const c = compOf[i]!;
    if (curComp === -1) curComp = c;
    if (c !== curComp) {
      if (best >= 0) break;
      curComp = c;
    }
    if (g[i] !== -1) continue;
    const a = Math.abs(bel[i]! - 0.5);
    if (a > bestAbs) {
      bestAbs = a;
      best = i;
    }
  }
  if (best < 0) {
    return unknownsOf(g) === 0 ? g : null;
  }
  const bx = best % p.w;
  const by = Math.floor(best / p.w);
  const first = cand[best] !== -1 ? cand[best]! : bel[best]! >= 0.5 ? 1 : 0;
  for (const v of [first, 1 - first]) {
    const copy = Int8Array.from(g);
    copy[best] = v;
    if (propagate(p, copy, new Set([by]), new Set([bx]), Infinity)) {
      const solved = repairDFS(p, copy, bel, cand, order, compOf);
      if (solved) return solved;
    }
    if (workLimitHit) return null;
  }
  return null;
}
function repairSolve(p: Puzzle, cand: Int8Array, bel: Float64Array): Int8Array | null {
  const variable = new Set<number>();
  for (let i = 0; i < cand.length; i++) if (cand[i] === -1) variable.add(i);
  for (let expansion = 0; expansion < 8; expansion++) {
    if (workUsed() > repairCap) return null;
    const g = Int8Array.from(cand);
    for (const i of variable) g[i] = -1;
    const { order, compOf } = componentsOf(p, variable);
    failLines.clear();
    const solved = repairDFS(p, g, bel, cand, order, compOf);
    if (solved) return solved;
    if (workLimitHit) return null;
    let grew = false;
    for (const ln of failLines) {
      if (ln < p.h) {
        for (let x = 0; x < p.w; x++) {
          const i = ln * p.w + x;
          if (cand[i] !== -1 && !variable.has(i)) { variable.add(i); grew = true; }
        }
      } else {
        const c = ln - p.h;
        for (let y = 0; y < p.h; y++) {
          const i = y * p.w + c;
          if (cand[i] !== -1 && !variable.has(i)) { variable.add(i); grew = true; }
        }
      }
    }
    if (!grew) return null;
  }
  return null;
}
function branchFrom(
  p: Puzzle,
  grid: Int8Array,
  bel: Float64Array,
  mR: Float64Array,
  mC: Float64Array,
): Int8Array | null {
  let best = -1;
  let bestAbs = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== -1) continue;
    const a = Math.abs(bel[i]! - 0.5);
    if (a > bestAbs) {
      bestAbs = a;
      best = i;
    }
  }
  if (best < 0) return grid;
  const bx = best % p.w;
  const by = Math.floor(best / p.w);
  const first = bel[best]! >= 0.5 ? 1 : 0;
  for (const v of [first, 1 - first]) {
    const copy = Int8Array.from(grid);
    copy[best] = v;
    if (propagate(p, copy, new Set([by]), new Set([bx]), Infinity)) {
      const solved = searchNodes < FULL_NODE_LIMIT
        ? search(p, copy, Float64Array.from(mR), Float64Array.from(mC))
        : dfsExact(p, copy, bel);
      if (solved) return solved;
    }
    if (workLimitHit) return null;
  }
  return null;
}
function dfsExact(p: Puzzle, grid: Int8Array, bel: Float64Array): Int8Array | null {
  if (dfsNodes > DFS_NODE_LIMIT || workUsed() > WORK_LIMIT) {
    workLimitHit = true;
    return null;
  }
  dfsNodes++;
  if (unknownsOf(grid) === 0) return grid;
  const d = decimateToStall(p, grid, bel, new Float64Array(0), new Float64Array(0), 0.48, 0);
  if (d.kind === 'solved') return d.work;
  if (workLimitHit) return null;
  let best = -1;
  let bestAbs = -1;
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] !== -1) continue;
    const a = Math.abs(bel[i]! - 0.5);
    if (a > bestAbs) {
      bestAbs = a;
      best = i;
    }
  }
  if (best < 0) return grid;
  const bx = best % p.w;
  const by = Math.floor(best / p.w);
  const first = bel[best]! >= 0.5 ? 1 : 0;
  for (const v of [first, 1 - first]) {
    const copy = Int8Array.from(grid);
    copy[best] = v;
    if (propagate(p, copy, new Set([by]), new Set([bx]), Infinity)) {
      const solved = dfsExact(p, copy, bel);
      if (solved) return solved;
    }
    if (workLimitHit) return null;
  }
  return null;
}
function search(p: Puzzle, grid: Int8Array, mR: Float64Array, mC: Float64Array): Int8Array | null {
  if (dfsNodes > DFS_NODE_LIMIT || workUsed() > WORK_LIMIT) {
    workLimitHit = true;
    return null;
  }
  dfsNodes++;
  searchNodes++;
  if (unknownsOf(grid) === 0) return grid;
  const bel0 = runBP(p, grid, mR, mC, 40);
  const d = decimateToStall(p, grid, bel0, mR, mC, 0.48);
  if (d.kind === 'solved') return d.work;
  if (d.kind === 'stalled') {
    const repaired = repairSolve(p, d.work, d.bel);
    if (repaired) return repaired;
    if (workLimitHit) return null;
  }
  return branchFrom(p, grid, bel0, mR, mC);
}
function solvePuzzle(p: Puzzle): Int8Array {
  liveLines = [...p.rowLines, ...p.colLines];
  memoTotal = 0;
  const grid = new Int8Array(p.w * p.h).fill(-1);
  dfsNodes = 0;
  searchNodes = 0;
  memoMisses = 0;
  lineSolveCalls = 0;
  bpCalls = 0;
  workLimitHit = false;
  if (!propagate(p, grid, allRows(p), allCols(p), Infinity)) return grid;
  if (grid.includes(-1)) {
    const solved = search(p, grid, new Float64Array(grid.length), new Float64Array(grid.length));
    if (solved) return solved;
  }
  return grid;
}
function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  const rowClues = lines.slice(1, 1 + h).map(clue);
  const colClues = lines.slice(1 + h, 1 + h + w).map(clue);
  return {
    w,
    h,
    rowLines: rowClues.map((c) => buildLine(c, w)),
    colLines: colClues.map((c) => buildLine(c, h)),
  };
}
function gridText(p: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let row = '';
    for (let x = 0; x < p.w; x++) row += grid[y * p.w + x] === 1 ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}
const SET_CALL_BUDGET = 6000000;
const ids = readdirSync(INPUT_DIR).sort().filter((id) => {
  try {
    return statSync(join(INPUT_DIR, id)).isDirectory();
  } catch {
    return false;
  }
});
let setSpent = 0;
for (let idx = 0; idx < ids.length; idx++) {
  const id = ids[idx]!;
  const dir = join(INPUT_DIR, id);
  let text: string;
  try {
    text = readFileSync(join(dir, 'puzzle.txt'), 'utf8');
  } catch {
    continue;
  }
  const remaining = ids.length - idx;
  const share = Math.floor(((SET_CALL_BUDGET - setSpent) / remaining) * 1.8);
  WORK_LIMIT = Math.max(350000, Math.min(2500000, share));
  repairCap = Math.min(400000, Math.floor(WORK_LIMIT * 0.3));
  const puzzle = readPuzzle(text);
  const grid = solvePuzzle(puzzle);
  setSpent += workUsed();
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
