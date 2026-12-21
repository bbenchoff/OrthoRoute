<table width="100%">
  <tr>
    <td align="center" width="300">
      <img src="graphics/icon200.png" alt="GPU-BlazeRoute Logo" width="200" />
    </td>
    <td align="left">
      <h2>GPU-BlazeRoute - A General-Purpose GPU-Accelerated Autorouter for KiCad</h2>
      <p><strong>GPU-BlazeRoute is a fork of <a href="https://github.com/bbenchoff/OrthoRoute">bbenchoff/OrthoRoute</a>, repurposed to route ordinary two-layer PCBs instead of OrthoRoute's original narrow target of huge backplanes and BGA escape patterns. It reuses OrthoRoute's CUDA/CuPy GPU engine and PathFinder negotiated-congestion algorithm, but runs them over a plain, unconstrained grid graph instead of a fixed Manhattan lattice.</strong></p>
    </td>
  </tr>
</table>

> [!NOTE]
> **This is a work in progress, not a finished autorouter.**
>
> A first end-to-end route has been produced and verified on a small real
> test board, but the output is not yet DRC-clean and the fast GPU pathfinding
> path is not yet working (see [Status](#status) below). Treat this as an
> active prototype, not something to route a real board you intend to
> fabricate with yet.

## Why this fork exists

OrthoRoute's own README is explicit that it is **not** a general-purpose
autorouter: it's built for a narrow class of enormous, highly regular
backplanes and BGA escape patterns, routed on a fixed "Manhattan lattice"
(horizontal traces on one layer, vertical on the next). The
[PCBWorld benchmark](https://arxiv.org/abs/2607.05915) backs this up directly:
on 99 ordinary open-source boards, upstream OrthoRoute gets only a **2%
clean-pass rate**, far behind Freerouting.

At the same time, KiCad's own built-in/Freerouting-based autorouting has felt
increasingly unreliable after recent updates, and this machine has a far
stronger GPU than CPU. That's the gap this fork tries to close: keep
OrthoRoute's actual engineering win — a real CUDA-accelerated parallel
Dijkstra/PathFinder implementation — but drive it from a general grid graph
built straight from any `.kicad_pcb` board outline and pad layout, the way
Freerouting targets any board rather than one fixed topology.

## How it works

The new code lives entirely under
[`orthoroute/algorithms/general2layer/`](orthoroute/algorithms/general2layer/)
and does not touch OrthoRoute's original Manhattan-lattice routing path:

- **`kicad_board.py`** — reads a `.kicad_pcb` file with OrthoRoute's existing
  generic S-expression parser (`orthoroute/infrastructure/kicad/sexpr.py`) and
  extracts the board outline, pads, and net names.
- **`grid_graph.py`** — builds a uniform 2-layer (F.Cu/B.Cu) grid over the
  board outline at a configurable pitch, 4-connected within each layer plus
  one via edge per cell between layers, encoded as a CSR
  (compressed-sparse-row) graph — the same representation OrthoRoute's GPU
  engine already expects.
- **`pathfinder_router.py`** — runs the classic
  [PathFinder](https://dl.acm.org/doi/10.1145/201310.201328) negotiated-congestion
  loop (route all nets, raise the cost of overused edges, repeat until nothing
  is shared) on top of OrthoRoute's own `CUDADijkstra` GPU engine
  (`orthoroute/algorithms/manhattan/pathfinder/cuda_dijkstra.py`), with a
  CPU fallback when no CUDA GPU is available. Per-net legality (don't route
  through another net's pad) is applied as a dynamic cost penalty per query
  rather than baked into the graph, so one shared CSR graph serves every net
  and every PathFinder iteration.
- **`emit_tracks.py`** — converts routed grid paths back into real KiCad
  `(segment ...)` / `(via ...)` S-expressions and writes them into a copy of
  the original board file.
- **`route_board_cli.py`** — ties the above into a single command:

  ```bash
  export PYTHONPATH=/path/to/GPU-BlazeRoute
  python3 orthoroute/algorithms/general2layer/route_board_cli.py \
      board_in.kicad_pcb board_out.kicad_pcb --pitch 0.5
  ```

## Status

**First real route: achieved.** On a small real test board (`ams1117`, 11
pads / 3 nets, 30×25mm outline) at a 0.5mm grid pitch, the router built a
7150-node / 35270-edge grid, ran OrthoRoute's real GPU Dijkstra engine, and
the PathFinder loop converged after 7 iterations with zero overused edges —
3 of 3 multi-pad nets routed, 8 point-to-point connections, in 456 seconds.

**Known problems, measured, not assumed:**

- Running `kicad-cli pcb drc` on that routed output reports **78 violations**
  (mostly `solder_mask_bridge` — the grid currently only enforces "don't share
  a cell with another net's pad," not real copper-to-copper clearance between
  different nets) and **6 unconnected items**. The grid graph needs a
  clearance-aware cost model before this is usable on a real board.
- OrthoRoute's documented "production", ~75-100x-faster GPU path,
  `find_paths_on_rois`, turns out to have a latent, non-optional dependency on
  Manhattan-lattice geometry (it divides by `Nx`, a lattice dimension that's
  never set for a plain grid, raising `ZeroDivisionError`). The router
  currently falls back to the slower, naive `find_path_single` API, which is
  why the small board above took ~7.6 minutes. Fixing or bypassing that
  dependency is the main remaining performance work.
- The new router is a standalone script, not yet registered as a
  `RoutingStrategy` in OrthoRoute's own `RoutingEngine`/`RoutingEngineFactory`
  abstraction (which already has a `LEE_WAVEFRONT` strategy slot that would be
  a natural home for this).

## Relationship to upstream OrthoRoute

This fork keeps OrthoRoute's KiCad plugin, Manhattan-lattice router, and
backplane/BGA use case completely intact — nothing in
`orthoroute/algorithms/manhattan/` or the plugin UI was changed. The new
general-purpose router is an additional, independent algorithm module that
happens to reuse the same GPU infrastructure (`cuda_provider.py`,
`cuda_dijkstra.py`). If you need to route a huge regular backplane, upstream
OrthoRoute (and its original README, further down this fork's history) is
still the right tool. All credit for the original engine, the PathFinder GPU
implementation, and the KiCad IPC integration goes to
[bbenchoff/OrthoRoute](https://github.com/bbenchoff/OrthoRoute).

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE)
file for details, same as upstream.
