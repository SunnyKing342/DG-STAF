# Labelled sample

A 60-pair subset of the open reconstruction (BjTT roads matched to OpenStreetMap ways by geometric overlap).
Selection: 60 source roads drawn at random (seed 0) from the 570 labelled sources; targets are their 60 matched
ways plus 140 unmatched ways as distractors. Street-level images are not redistributed (Mapillary licence); the
sample contains metadata only and is meant to show the label and entity formats, not to reproduce the results.

| file | columns |
|---|---|
| `pairs.csv` | `src_id`, `tgt_id` (ground truth) |
| `source_entities.csv` | `id`, `name`, `lat`, `lon`, `spatial_ctx`, `temporal_ctx` |
| `target_entities.csv` | `id`, `name`, `lat`, `lon` |
| `source_edges.csv`, `target_edges.csv` | `src`, `dst` (graph adjacency inside the sample) |

Sources: BjTT (follow its licence) and OpenStreetMap (ODbL, (c) OpenStreetMap contributors).
