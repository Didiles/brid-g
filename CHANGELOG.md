# Changelog

## Unreleased

Documentation and export locks only. The directed `edge_index` for `BridGConfig()` and for the paper point (`mandatory=5`, `triangulation=5`) is the same graph as 0.1.0. `tests/test_golden.py` records that hash.

Patch versions on the 0.1 line do not change the graph. A minor version is required before any change to edge construction, including parallel query execution.

## 0.1.0

Research release of the BRID-G constructor: ranking, anchors, influence, triangulation, and mandatory edges.
