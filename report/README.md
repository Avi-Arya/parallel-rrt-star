# 16-350 Final Report

LaTeX source for the project final report. To compile on Overleaf:

1. Zip this whole `report/` directory.
2. New project → Upload Project → drop the zip.
3. Set `main.tex` as the main document. It already uses `pdflatex` and only
   stock CTAN packages (`amsmath`, `graphicx`, `booktabs`, `algorithm`,
   `algpseudocode`, `hyperref`, `subcaption`, `microtype`, `titlesec`).

Things to fill in before submitting:

- **Author block** at the top of `main.tex` (currently placeholders).
- **Date / venue** if needed.
- The bib is hand-written (3 entries) so there's no `.bib` file to manage.

## Files

```
report/
├── main.tex
├── README.md         (this file)
└── figures/
    ├── map3_preview.png          — 2D arm map
    ├── maze3d_preview.png        — 3D maze
    ├── summary_speedup.png       — cross-env speedup vs. threads
    ├── map3_speedup_ttfs.png     — TTFS speedup on map3
    ├── map3_speedup_nearest.png  — nearest-phase speedup on map3
    ├── map3_anytime_cost.png     — anytime cost curves on map3
    ├── maze3d_speedup_ttfs.png   — TTFS speedup on maze3d
    └── convergence.png           — 4-panel convergence figure
```

If you regenerate plots (via `make plots` in the parent directory), copy
the new PNGs over these and recompile.
