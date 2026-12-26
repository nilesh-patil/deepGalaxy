# Rebuild the tables

Every table of this project can be computed again from the stored records and predictions and the Galaxy Zoo labels, on
a machine without a graphics card. Three commands do it for 74 of the 75 tables.

## Fetch the labels

```bash
pixi run --frozen fetch-data
```

This downloads the dataset `mwalmsley/gz2` from Hugging Face, about 2.5 GB, and prints where it is. I left out the front
of the path.

```text
{
 "dataset": "mwalmsley/gz2",
 "revision": "7d1040db6ae5da099c710e3a6114349d846481d4",
 "folder": ".../snapshots/7d1040db6ae5da099c710e3a6114349d846481d4",
 "parquet_files": 6
}
```

The pictures come along with the labels, but nothing on this page opens them.

## Check

```bash
pixi run --frozen check
```

This command draws the 2,000 validation galaxies and the test subset again, and compares them and the scorer with the
recorded ones. It took 10 seconds. The last lines should be these:

```text
 "splits_fingerprint": "81f1a89d728db5ab",
 "splits_fingerprint_recorded": "81f1a89d728db5ab",
 "scorer_fingerprint": "fec35226a697c964",
 "scorer_fingerprint_recorded": "fec35226a697c964",
 "ok": true
}
```

If `ok` is false, your numbers can't be compared with mine.

## Reproduce

```bash
pixi run --frozen reproduce
```

The tables are written into a temporary folder and compared with those in `results/tables/`, first byte for byte, then
cell by cell with room for rounding in the last digits. Your files stay as they are. To look at the new tables, add
`--keep <folder>`; the folder is emptied first.

Two runs took 39 and 57 minutes on 8 cores that were busy with other work, and about 2 GB of memory. Nothing is printed
until the end. Then you get the number of identical tables and a line for each one that differs.

On a fresh machine there is one such line, and the command ends with status 1. `leakage_check.csv` is reported as "in
the repository, not rebuilt". That is expected.

## The missing table

`leakage_check.csv` looks for training rows of three other Galaxy Zoo campaigns that lie too close to a test or
validation galaxy, and counts second pictures of training galaxies. It needs their sky positions, so it needs their
files, 26 GB.

```bash
pixi run --frozen fetch-extra
```

The leakage check expects the three sets side by side in one folder. Symbolic links are enough. Start
`pixi run --frozen python` and run:

```python
from pathlib import Path
from extra import sets

folder = Path("build/extra")
folder.mkdir(parents=True)
for name in ("gz_desi", "gz_hubble", "gz_candels"):
    (folder / name).symlink_to(sets.root(name))
```

Exit Python, then run `reproduce` again with that folder named:

```bash
GZ_EXTRA_DIR=$PWD/build/extra pixi run --frozen reproduce
```

What the comparison allows, and the commands for single tables, are in the
[command reference](../reference/commands.md#rebuilding-the-tables).

Next: [score a trained model](score-a-model.md), if you have a GPU.
