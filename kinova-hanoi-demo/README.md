# Kinova Tower of Hanoi Demo

EECS 4421

This submission packages the live four-ring runner, its Python package and calibration
files, and one complete four-ring journal from the `demo-full` branch at commit
`e6e74a73244c2344e78257e4baee147a2d37b006`.

## Preview the four-ring plan

From this directory, run the following with Python 3.10 or newer.

```bash
python3 -m runlogs.two_ring_live --rings 4 --ring3-close 0.56 --ring4-close 0.38
```

The preview prints the 15 pick-and-place transfers. Hold the physical demo on the
calibrated fixture using the installed Kinova Kortex Python SDK and the YorkCFR
`kinova_gen3` Python utilities. Adding `--execute` enables robot motion.

## Full run evidence

`runlogs/four-ring-_jis4ynd/run.jsonl` is the saved journal for the completed 15-transfer run
on December 8, 2026. `terminal-output.txt` in the same folder displays the progress
messages reconstructed from the journal in local time. The final expected board
state was A and B empty, with rings 4, 3, 2, and 1 on C from bottom to top.
