# Successful continuation and transport confirmation

This archive completed at 08:46 New York time on November 28, 2026. It contains
48 restored seed-17 training/selection records and 93 newly executed episodes:
the smoke check, fresh seed-27 training/selection, both continuation seeds'
frozen validation and test comparisons, and fresh seed-7 8x confirmation.
All 141 valid episode records have zero request errors.

See [the complete three-seed report](../real-training-three-seeds-20261128/README.md)
for the primary results and their limitations. In particular, the earlier
single-run burst-switching improvement did not reproduce.

`plan.json` records the transport change, restored seed-17 lineage, and the
predeclared fresh seed-7 confirmation. Original selected weights were retained;
restored checkpoint metadata records both the current and parent plan hashes.
No partial seed-27 optimizer state or replay buffer was reused.
