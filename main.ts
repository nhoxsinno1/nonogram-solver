// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
//
// Approach (written from scratch for this entry):
//   1. Exact line solving: for every row/column, a forward/backward DP over
//      the clue blocks finds the cells that are the same in EVERY placement
//      consistent with the cells already known. Applied to a fixed point,
//      tracking only the lines a change touches (incremental propagation).
//   2. Probing: at a stuck node, unknown cells on the lines the last
//      branch/propagation touched are tried both ways on scratch copies,
//      propagating only from the tried cell's row and column. A value that
//      contradicts is ruled out (adopting the other trial's grid wholesale,
//      cascades included); when both trials survive, every cell they agree
//      on is fixed. Passes repeat until one moves nothing.
//   3. Depth-first search: branch on the first unknown cell of the line
//      with the fewest unknown cells, FILLED first. Every choice is ordered,
//      so the search is fully deterministic.
//   4. The search budget is counted in work (line solves and search nodes),
//      never in wall-clock time, so two runs write identical bytes.
//
// Node 22, standard library only, one self-contained file. Reads
// MAKEFUN_INPUT_DIR (default /input), writes /output/<id>/solution.txt
// (MAKEFUN_OUTPUT_DIR, default /output).

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Per-puzzle work budget (line solves / search nodes). A puzzle that
// exhausts its own share is answered with its propagated partial grid so
// later puzzles still get their share.
const PER_PUZZLE_LINE_SOLVES = 150000;
const PER_PUZZLE_NODES = 200000;

// Probing is work-bounded, never time-bounded. Per node, only cells on
// lines the last branch/propagation touched are trialled (see search).

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((s) => s.trim()).filter((s) => s.length > 0);
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clue = (s: string): number[] => (s === '0' ? [] : s.split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height!; y++) rows.push(clue(lines[1 + y]!));
  for (let x = 0; x < width!; x++) cols.push(clue(lines[1 + height! + x]!));
  return { width: width!, height: height!, rows, cols };
}

class Solver {
  p: Puzzle;
  lineSolves = 0;
  nodes = 0;
  // Scratch buffers, reused across calls.
  emptyPref: Int32Array;
  filledPref: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  rowBuf: Int8Array;
  colBuf: Int8Array;
  rowDirty: Uint8Array;
  colDirty: Uint8Array;
  // Cells propagate() fixed (each at most once per call).
  changed: Int32Array;
  changedCount = 0;
  // Trial scratch grids and their changed-cell lists.
  trialGridA: Int8Array;
  trialGridB: Int8Array;
  changedA: Int32Array;
  changedB: Int32Array;
  // Lines whose cells are worth trialling in the current probe call.
  activeRows: Uint8Array;
  activeCols: Uint8Array;
  changedACount = 0;
  changedBCount = 0;

  constructor(p: Puzzle) {
    this.p = p;
    const maxLen = Math.max(p.width, p.height);
    let maxBlocks = 1;
    for (const c of p.rows) maxBlocks = Math.max(maxBlocks, c.length);
    for (const c of p.cols) maxBlocks = Math.max(maxBlocks, c.length);
    this.emptyPref = new Int32Array(maxLen + 1);
    this.filledPref = new Int32Array(maxLen + 1);
    this.fwd = new Uint8Array((maxBlocks + 1) * (maxLen + 1));
    this.bwd = new Uint8Array((maxBlocks + 1) * (maxLen + 2));
    this.canEmpty = new Uint8Array(maxLen);
    this.fillMark = new Int32Array(maxLen + 1);
    this.rowBuf = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.rowDirty = new Uint8Array(p.height);
    this.colDirty = new Uint8Array(p.width);
    const n = p.width * p.height;
    this.changed = new Int32Array(n);
    this.trialGridA = new Int8Array(n);
    this.trialGridB = new Int8Array(n);
    this.changedA = new Int32Array(n);
    this.changedB = new Int32Array(n);
    this.activeRows = new Uint8Array(p.height);
    this.activeCols = new Uint8Array(p.width);
  }

  overBudget(): boolean {
    return this.lineSolves > PER_PUZZLE_LINE_SOLVES || this.nodes > PER_PUZZLE_NODES;
  }

  // Exact line solve. `line` is read, `out` receives forced cells (the two
  // may be the same buffer). Returns false on contradiction.
  solveLine(line: Int8Array, clue: number[], out: Int8Array): { ok: boolean; changed: boolean } {
    this.lineSolves++;
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const emptyPref = this.emptyPref;
    const filledPref = this.filledPref;
    const fwd = this.fwd;
    const bwd = this.bwd;
    const canEmpty = this.canEmpty;
    const fillMark = this.fillMark;
    // Reused buffers: the DP writes fwd[j][i] for i >= 1 (j >= 1) and
    // bwd[j][i] for i < L, but reads the boundary entries fwd[j][0] and
    // bwd[j][L] too, so both tables must start zeroed every call.
    fwd.fill(0);
    bwd.fill(0);
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) fwd[i] = filledPref[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W;
      const prev = (j - 1) * W;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
        if (!ok) {
          const s = i - len;
          if (s >= 0 && emptyPref[i] - emptyPref[s] === 0) {
            if (j === 1) ok = fwd[s] === 1;
            else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
          }
        }
        fwd[base + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W + L] !== 1) return { ok: false, changed: false };

    const W2 = L + 2;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledPref[L] - filledPref[i] === 0 ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W2;
      const next = (j + 1) * W2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
        if (!ok) {
          const e = i + len;
          if (e <= L && emptyPref[e] - emptyPref[i] === 0) {
            if (j === k - 1) ok = bwd[k * W2 + e] === 1;
            else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
          }
        }
        bwd[base + i] = ok ? 1 : 0;
      }
    }

    for (let c = 0; c < L; c++) canEmpty[c] = 0;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
      }
    }
    for (let c = 0; c <= L; c++) fillMark[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (emptyPref[s + len] - emptyPref[s] !== 0) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]++;
        fillMark[e]--;
      }
    }
    let changed = false;
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c];
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return { ok: false, changed: false };
      if (line[c] === UNKNOWN) {
        if (f && !e) { out[c] = FILLED; changed = true; }
        else if (e && !f) { out[c] = EMPTY; changed = true; }
      }
    }
    return { ok: true, changed };
  }

  // Does a fully-known line satisfy its clue? (Linear scan, cheaper than
  // the DP when there is nothing left to force.)
  lineMatches(line: Int8Array, clue: number[]): boolean {
    let bi = 0;
    let run = 0;
    for (let i = 0; i < line.length; i++) {
      if (line[i] === FILLED) run++;
      else if (run > 0) {
        if (bi >= clue.length || clue[bi] !== run) return false;
        bi++;
        run = 0;
      }
    }
    if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
    }
    return bi === clue.length;
  }

  // Propagation to a fixed point, in place, starting from the dirty lines
  // given (all of them when the arguments are null). Records every cell it
  // fixes in this.changed. Returns 'solved' | 'stuck' | 'contradiction'.
  propagate(grid: Int8Array, dirtyRows: Uint8Array | null, dirtyCols: Uint8Array | null): string {
    const p = this.p;
    const { width: W, height: H } = p;
    const rowDirty = this.rowDirty;
    const colDirty = this.colDirty;
    const rowBuf = this.rowBuf;
    const colBuf = this.colBuf;
    if (dirtyRows) rowDirty.set(dirtyRows); else rowDirty.fill(1);
    if (dirtyCols) colDirty.set(dirtyCols); else colDirty.fill(1);
    this.changedCount = 0;
    for (;;) {
      let moved = false;
      for (let y = 0; y < H; y++) {
        if (!rowDirty[y]) continue;
        rowDirty[y] = 0;
        if (this.overBudget()) return 'stuck';
        let unknown = 0;
        for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unknown++; }
        if (unknown === 0) {
          if (!this.lineMatches(rowBuf, p.rows[y]!)) return 'contradiction';
          continue;
        }
        const r = this.solveLine(rowBuf, p.rows[y]!, rowBuf);
        if (!r.ok) return 'contradiction';
        if (r.changed) {
          moved = true;
          for (let x = 0; x < W; x++) {
            if (grid[y * W + x] === UNKNOWN && rowBuf[x] !== UNKNOWN) {
              grid[y * W + x] = rowBuf[x];
              this.changed[this.changedCount++] = y * W + x;
              colDirty[x] = 1;
            }
          }
        }
      }
      for (let x = 0; x < W; x++) {
        if (!colDirty[x]) continue;
        colDirty[x] = 0;
        if (this.overBudget()) return 'stuck';
        let unknown = 0;
        for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unknown++; }
        if (unknown === 0) {
          if (!this.lineMatches(colBuf, p.cols[x]!)) return 'contradiction';
          continue;
        }
        const r = this.solveLine(colBuf, p.cols[x]!, colBuf);
        if (!r.ok) return 'contradiction';
        if (r.changed) {
          moved = true;
          for (let y = 0; y < H; y++) {
            if (grid[y * W + x] === UNKNOWN && colBuf[y] !== UNKNOWN) {
              grid[y * W + x] = colBuf[y];
              this.changed[this.changedCount++] = y * W + x;
              rowDirty[y] = 1;
            }
          }
        }
      }
      if (!moved) break;
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return 'solved';
  }

  // One trial: grid copy with `cell` set to `value`, propagated only from
  // that cell's row and column. `which` selects the scratch grid and its
  // changed-cell list. Returns the status.
  trial(grid: Int8Array, cell: number, value: number, which: 0 | 1): string {
    const p = this.p;
    const W = p.width;
    const g = which === 0 ? this.trialGridA : this.trialGridB;
    g.set(grid);
    g[cell] = value;
    const rowDirty = this.rowDirty;
    const colDirty = this.colDirty;
    rowDirty.fill(0);
    colDirty.fill(0);
    rowDirty[(cell / W) | 0] = 1;
    colDirty[cell % W] = 1;
    const st = this.propagate(g, rowDirty, colDirty);
    const dst = which === 0 ? this.changedA : this.changedB;
    const n = this.changedCount;
    for (let i = 0; i < n; i++) dst[i] = this.changed[i]!;
    if (which === 0) this.changedACount = n; else this.changedBCount = n;
    return st;
  }

  // Probing on `grid` (changed in place; the grid must already be at a
  // fixed point). Trials only unknown cells on active lines
  // (this.activeRows / this.activeCols, set by the caller from the last
  // branch/propagation cascade), in increasing slack order, at most `cap`
  // trials per call. A value that contradicts is ruled out (adopting the
  // other trial's grid wholesale); when both trials survive, cells they
  // agree on are fixed, and the lines of every fix become active.
  probe(grid: Int8Array, cap: number): string {
    const p = this.p;
    const { width: W, height: H } = p;
    const n = grid.length;
    const activeRows = this.activeRows;
    const activeCols = this.activeCols;
    const rowUnknown = new Int32Array(H);
    const colUnknown = new Int32Array(W);
    const markLines = (cells: Int32Array, count: number): void => {
      for (let i = 0; i < count; i++) {
        const c = cells[i]!;
        activeRows[(c / W) | 0] = 1;
        activeCols[c % W] = 1;
      }
    };
    let trials = 0;
    for (let pass = 0; pass < 200; pass++) {
      rowUnknown.fill(0);
      colUnknown.fill(0);
      for (let i = 0; i < n; i++) {
        if (grid[i] === UNKNOWN) { rowUnknown[(i / W) | 0]++; colUnknown[i % W]++; }
      }
      const cand: number[] = [];
      for (let i = 0; i < n; i++) {
        if (grid[i] === UNKNOWN && (activeRows[(i / W) | 0] || activeCols[i % W])) cand.push(i);
      }
      cand.sort((a, b) => {
        const ka = Math.min(rowUnknown[(a / W) | 0]!, colUnknown[a % W]!);
        const kb = Math.min(rowUnknown[(b / W) | 0]!, colUnknown[b % W]!);
        return ka - kb || a - b;
      });
      let moved = false;
      const limit = Math.min(cap, cand.length);
      for (let ci = 0; ci < limit; ci++) {
        const cell = cand[ci]!;
        if (grid[cell] !== UNKNOWN) continue;
        if (this.overBudget()) return 'stuck';
        trials++;
        const a = this.trial(grid, cell, FILLED, 0);
        if (a === 'solved') { grid.set(this.trialGridA); return 'solved'; }
        const b = this.trial(grid, cell, EMPTY, 1);
        if (b === 'solved' && a === 'contradiction') { grid.set(this.trialGridB); return 'solved'; }
        if (a === 'contradiction' && b === 'contradiction') return 'contradiction';
        if (a === 'contradiction') {
          grid.set(this.trialGridB);
          markLines(this.changedB, this.changedBCount);
          moved = true;
          continue;
        }
        if (b === 'contradiction') {
          grid.set(this.trialGridA);
          markLines(this.changedA, this.changedACount);
          moved = true;
          continue;
        }
        let changed = false;
        const fixed: number[] = [];
        for (let i = 0; i < this.changedACount; i++) {
          const c = this.changedA[i]!;
          if (grid[c] === UNKNOWN && this.trialGridA[c] === this.trialGridB[c]) {
            grid[c] = this.trialGridA[c]!;
            fixed.push(c);
            changed = true;
          }
        }
        for (let i = 0; i < this.changedBCount; i++) {
          const c = this.changedB[i]!;
          if (grid[c] === UNKNOWN && this.trialGridA[c] === this.trialGridB[c]) {
            grid[c] = this.trialGridA[c]!;
            fixed.push(c);
            changed = true;
          }
        }
        if (grid[cell] === UNKNOWN && this.trialGridA[cell] === this.trialGridB[cell]) {
          grid[cell] = this.trialGridA[cell]!;
          fixed.push(cell);
          changed = true;
        }
        if (changed) {
          moved = true;
          const rd = this.rowDirty;
          const cd = this.colDirty;
          rd.fill(0);
          cd.fill(0);
          for (const c of fixed) { rd[(c / W) | 0] = 1; cd[c % W] = 1; }
          const st = this.propagate(grid, rd, cd);
          if (st !== 'stuck') return st;
          markLines(this.changed, this.changedCount);
          for (const c of fixed) { activeRows[(c / W) | 0] = 1; activeCols[c % W] = 1; }
        }
      }
      if (!moved) break;
      if (trials >= cap) return 'stuck';
    }
    return 'stuck';
  }

  // First unknown cell of the line with the fewest unknown cells.
  // First unknown cell of the line with the fewest unknown cells.
  branchCell(grid: Int8Array): number {
    const p = this.p;
    const { width: W, height: H } = p;
    let best = -1;
    let bestCount = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
      if (n > 0 && n < bestCount) { bestCount = n; best = first; }
    }
    return best;
  }

  search(grid: Int8Array, depth: number, bRow: number, bCol: number): Int8Array | null {
    this.nodes++;
    if (this.overBudget()) return null;
    const p = this.p;
    const W = p.width;
    let st: string;
    if (depth === 0) {
      st = this.propagate(grid, null, null);
    } else {
      const rd = this.rowDirty;
      const cd = this.colDirty;
      rd.fill(0);
      cd.fill(0);
      rd[bRow] = 1;
      cd[bCol] = 1;
      st = this.propagate(grid, rd, cd);
    }
    if (st === 'contradiction') return null;
    if (st === 'solved') return grid;
    if (depth > 500) return null;
    const activeRows = this.activeRows;
    const activeCols = this.activeCols;
    if (depth === 0) {
      activeRows.fill(1);
      activeCols.fill(1);
    } else {
      activeRows.fill(0);
      activeCols.fill(0);
      for (let i = 0; i < this.changedCount; i++) {
        const c = this.changed[i]!;
        activeRows[(c / W) | 0] = 1;
        activeCols[c % W] = 1;
      }
      activeRows[bRow] = 1;
      activeCols[bCol] = 1;
    }
    const pst = this.probe(grid, Infinity);
    if (pst === 'contradiction') return null;
    if (pst === 'solved') return grid;
    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    const crow = (cell / W) | 0;
    const ccol = cell % W;
    for (const v of [FILLED, EMPTY]) {
      const next = Int8Array.from(grid);
      next[cell] = v;
      const r = this.search(next, depth + 1, crow, ccol);
      if (r) return r;
      if (this.overBudget()) return null;
    }
    return null;
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const grid = new Int8Array(this.p.width * this.p.height);
    const r = this.search(grid, 0, -1, -1);
    if (r) return { grid: r, solved: true };
    const partial = new Int8Array(this.p.width * this.p.height);
    const g2 = new Int8Array(this.p.width * this.p.height);
    const savedLS = this.lineSolves;
    const savedN = this.nodes;
    this.lineSolves = 0;
    this.nodes = 0;
    this.propagate(g2, null, null);
    this.lineSolves = savedLS;
    this.nodes = savedN;
    for (let i = 0; i < g2.length; i++) partial[i] = g2[i] === FILLED ? FILLED : EMPTY;
    return { grid: partial, solved: false };
  }
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(s);
  }
  return out.join('\n') + '\n';
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8'));
  const solver = new Solver(puzzle);
  const { grid, solved } = solver.solve();
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), gridText(puzzle, grid));
}
