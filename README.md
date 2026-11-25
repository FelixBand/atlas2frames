# Adobe Animate spritemap atlases to individual reassembled PNG sequence converter!

Exported symbol paths are preserved as folders beneath the output directory.
For example, `Hypno Sprites/AIdle` exports frames to
`out/Hypno Sprites/AIdle/AIdle0000.png`, `AIdle0001.png`, and so on.
When no exported paths are present, named symbols referenced by the main
timeline are exported individually. Use `--whole` to export the main timeline
as one animation instead.

Symbol exports retain their main-timeline placement transforms, and all
animations share a canvas origin by default to match whole-timeline alignment.
Use `--local-bounds` (or `--no-global-bounds`) to crop each animation
independently; `--pad` controls the additional pixel border.
