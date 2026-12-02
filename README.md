# Nonogram Solver

Deterministic nonogram solver for make.fun's
“Build the best nonogram solver, 2 December 2026” bounty.

## How it works

`main.ts` (Node 22, standard library only, one self-contained file) reads
`MAKEFUN_INPUT_DIR` (default `/input`) and writes
`/output/<id>/solution.txt` for instances `i001`–`i010`
(`#` filled, `.` empty, one line per row).

1. **Exact line solving.** For every row and column, a forward/backward
   dynamic program over the clue blocks finds the cells that are the same
   in *every* placement consistent with the cells already known. Applied
   to a fixed point, tracking only the lines a change touches (incremental
   propagation).
2. **Probing.** At a stuck node, unknown cells on the lines the last
   branch/propagation touched are tried both ways on scratch copies,
   propagating only from the tried cell's row and column. A value that
   contradicts is ruled out (adopting the other trial's grid wholesale,
   cascades included); when both trials survive, every cell they agree on
   is fixed. Passes repeat until one moves nothing.
3. **Depth-first search.** Branches on the first unknown cell of the line
   with the fewest unknown cells, filled first. Every choice is ordered,
   so the search is fully deterministic.
4. **Work budget, never wall-clock.** The search budget is counted in line
   solves and search nodes, so two runs write identical bytes.

## Results (practice set, kit scorer)

| instance | size | result |
|----------|------|--------|
| i001 | 22×17 | solved |
| i002 | 23×20 | solved |
| i003 | 30×24 | solved |
| i004 | 26×21 | solved |
| i005 | 44×43 | solved |
| i006 | 49×40 | solved |
| i007 | 61×66 | not solved |
| i008 | 60×67 | not solved |
| i009 | 65×69 | not solved |
| i010 | 65×68 | not solved |

Practice score **600,000 / 1,000,000** (house baseline line-guess 1.0.0
scores 200,000). Two runs are byte-identical; a full run takes ~15 s
(wall budget 60 s).

On a freshly drawn set (same generator, new seed) it scores 500,000.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=path/to/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT. See `LICENSE`.
