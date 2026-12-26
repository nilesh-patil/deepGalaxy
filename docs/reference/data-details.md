# Data details

The parts of the data handling that the [guide](../guide/data.md) leaves out: the pinned files, the scorer and its
fingerprints, how four Galaxy Zoo campaigns were matched on the sky, and the image loader of the runs with more data.

## Galaxy Zoo 2

The images and votes come from `mwalmsley/gz2` on Hugging Face, pinned to one revision in `vlm/data.py`. It is the
slice of Galaxy Zoo Evo from the Sloan Digital Sky Survey (SDSS). The pictures are 424 px jpegs. Each galaxy has ten
questions and 30 answers, and the target is the share of volunteers behind each answer. A cell is one galaxy and one
answer.

When no volunteer was asked a question about a galaxy, that question has no votes and no shares. Those cells are left
out of the loss and out of the score. The one exception is text training: the model always writes all ten lines, so a
question without votes gets the training average as its target (`vlm/train_lora.py`).

The repository has no record of whether the pretrained models had already seen these SDSS images.

`pixi run --frozen fetch-data` downloads the pinned revision (about 2.5 GB) and prints the folder. Tasks that need the
labels read that folder from `GZ2_DIR`.

The validation pool was drawn with seed 20180402, the test subset with 20180403 and the program pool with 20180404
(`vlm/data.py`). The ids are in `vlm/splits/`.

## The scorer and the fingerprints

`vlm/score.py` takes the root mean square error over all cells with at least one vote, each with the same weight:
457,013 cells on the full test split, 48,739 on the test subset. A value that could not be parsed counts as 1/k for a
question with k answers, and predictions are clipped to [0, 1]. The scorer and the splits are fixed inputs. No search
step edits them and nothing trains on them.

`pixi run --frozen check` compares both with these recorded values. The runs write the first two into their records.

| what | fingerprint |
|---|---|
| splits: `val_ids.txt` and `test_subset_ids.txt` | `81f1a89d728db5ab` |
| scorer | `fec35226a697c964` |
| program pool, drawn later | its sha256 is in `vlm/prepare.py` |

Generated text was too slow to score on all 18,797 test galaxies at every stage, so every stage of every model job has a
score on one fixed subset of 2,000 (`vlm/splits/test_subset_ids.txt`). The full split came later for the prompt stages
and is what this site quotes. Which galaxies choose what is drawn in the [glossary](glossary.md#which-galaxies).

## Four campaigns, one split

The more-data runs add the published train splits of Galaxy Zoo DESI, Galaxy Zoo Hubble and Galaxy Zoo CANDELS
(`mwalmsley/gz_desi`, `gz_hubble`, `gz_candels`; revisions and file hashes are pinned in `extra/sets.py`). The four sets
overlap on the sky and their splits were never drawn together. Four Hubble training rows are galaxies of the Galaxy Zoo
2 test split, and 1,430 DESI training rows lie so close to a held-out galaxy that their picture may show it. So all
735,134 rows, from both published splits of each set, are sorted again by position into `train`, `eval`, `test` or
`dropped`.

The Galaxy Zoo 2 splits stay as they are. Their rows keep their ids, and where a row of another campaign conflicts with
them, that row is moved or dropped. The rules are in the header of `extra/manifest.py`:

* Two rows are the same galaxy when they are at most 3 arcsec apart and at least one image is from the ground (Galaxy
  Zoo 2 or DESI), or at most 0.5 arcsec apart when both are Hubble images. Rows linked through a third row count as one
  galaxy too. The Hubble catalogues list separate objects of a deep field one arcsecond apart, and a single radius of 3
  would chain them into "galaxies" of up to 18 rows.
* A row whose galaxy is in the Galaxy Zoo 2 test split is `test`. In the validation pool it is `eval`.
* A row of a published test split is `test`, or `dropped` when its galaxy is a Galaxy Zoo 2 training galaxy.
* A row of a published train split is `dropped` when its galaxy has a `test` row by the rule above, or when it lies
  within 60 arcsec of a held-out Galaxy Zoo 2 galaxy, because its picture may show that galaxy.
* From what is left, 2,000 galaxies per other set go into `eval`, drawn by a hash of their group key.
* The build stops if a pair falls within 0.001 arcsec of a radius, or if a galaxy has more than 8 rows. The closest
  pairs were 0.0112 arcsec from 3, 0.0029 from 0.5 and 0.0014 from 60. The largest galaxy has 4 rows (539,339 galaxies
  have one row, 97,673 two, 139 three, 8 four).

| set | published split | rows | train | eval | test | dropped |
|---|---|---:|---:|---:|---:|---:|
| Galaxy Zoo 2 | train | 172,377 | 170,377 | 2,000 | 0 | 0 |
| Galaxy Zoo 2 | test | 18,797 | 0 | 0 | 18,797 | 0 |
| Galaxy Zoo DESI | train | 319,530 | 315,233 | 2,856 | 0 | 1,441 |
| Galaxy Zoo DESI | test | 79,883 | 0 | 0 | 79,882 | 1 |
| Galaxy Zoo Hubble | train | 77,158 | 74,141 | 2,062 | 4 | 951 |
| Galaxy Zoo Hubble | test | 19,291 | 0 | 0 | 19,288 | 3 |
| Galaxy Zoo CANDELS | train | 38,478 | 35,934 | 2,057 | 0 | 487 |
| Galaxy Zoo CANDELS | test | 9,620 | 0 | 0 | 9,620 | 0 |
| all | | 735,134 | 595,685 | 8,975 | 127,591 | 2,883 |

Runs named `moredata_desi` train on Galaxy Zoo 2 and DESI. Runs named `moredata_all` train on all four, which adds
425,308 extra rows. Of the `eval` and `test` rows of the other campaigns only ids and positions are read. No image or
vote of theirs is opened and no score on them is reported.

Of the 425,308 extra rows, 73,983 lie within 3 arcsec of a Galaxy Zoo 2 training galaxy, nearly all of them DESI images.
They are second pictures of galaxies already in training. That is no leak, but it does mean the extra data is less new
than its size suggests (`leakage_check.csv`, part d).

`extra/splits/` has `manifest.json` (rules, pins, counts, fingerprints) and the sorted keys of the `eval`, `test` and
`dropped` rows with the rule that put each there, 5.7 MB of text. Everything else is `train`. `pixi run --frozen
fetch-extra` downloads the sets (26 GB), `pixi run --frozen build-manifest` builds the split and `pixi run --frozen
check-manifest` builds it again and exits with a diff if anything moved.

### Separations between the sets

All of this is in `extra/splits/manifest.json`. The table counts pairs of rows by separation in arcsec. Each bin holds
separations above its lower edge up to and including its upper edge, and 0 is in the first bin.

| pair of sets | 0-0.1 | 0.1-0.2 | 0.2-0.5 | 0.5-1 | 1-2 | 2-3 | 3-5 | 5-10 | 10-20 | 20-30 | 30-60 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| gz2 / gz_desi | 68,286 | 18,243 | 6,143 | 1,046 | 260 | 72 | 96 | 244 | 265 | 1,395 | 7,877 |
| gz2 / gz_hubble | 5 | 8 | 6 | 1 | 3 | 0 | 3 | 17 | 102 | 169 | 833 |
| gz2 / gz_candels | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 6 | 59 |
| gz2 / gz2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 481 | 2,871 |
| gz_desi / gz_desi | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2,826 | 14,566 |
| gz_desi / gz_hubble | 28 | 26 | 24 | 0 | 5 | 0 | 9 | 70 | 307 | 555 | 2,876 |
| gz_candels / gz_desi | 0 | 2 | 1 | 0 | 0 | 0 | 6 | 15 | 70 | 130 | 687 |
| gz_candels / gz_hubble | 2,711 | 299 | 129 | 86 | 860 | 1,532 | 4,766 | 21,532 | 85,505 | 141,347 | 759,475 |
| gz_hubble / gz_hubble | 840 | 0 | 0 | 0 | 1,645 | 3,367 | 10,454 | 48,033 | 182,495 | 295,529 | 1,547,085 |
| gz_candels / gz_candels | 0 | 0 | 0 | 0 | 7,262 | 10,814 | 33,335 | 147,353 | 573,471 | 932,060 | 4,813,920 |

Galaxy Zoo Hubble has 840 pairs of rows at exactly the same coordinates (1,348 rows). In 283 of the pairs one row is in
its published train split and the other in its published test split. No other set has rows at identical coordinates, and
inside either Hubble set no two other rows are closer than 1.0 arcsec.

18,735 of the 18,797 Galaxy Zoo 2 test galaxies are also in the published test split of Galaxy Zoo DESI, and none is in
its train split. 74,459 Galaxy Zoo 2 training galaxies are in the published DESI train split, before rows were moved or
dropped. So are 855 galaxies of the validation pool, whose rows went to `eval`. One Galaxy Zoo 2 training galaxy is in
the DESI test split. Four Hubble training rows are Galaxy Zoo 2 test galaxies and went to `test`.

Between 3 and 10 arcsec there are 340 pairs of a Galaxy Zoo 2 row and a DESI row, 96 at 3 to 5 and 244 at 5 to 10. By
eye these are often one large galaxy that the two catalogues centre differently. The rule calls them two galaxies and
they were left that way. 61 of the pairs hold a Galaxy Zoo 2 test galaxy, and the DESI row is in its published test
split every time. 4 hold a validation galaxy, and there the 60 arcsec buffer drops the DESI row. The other 275 hold a
training galaxy (264 of the DESI rows train, 6 are `test`, 2 `eval`, 3 dropped by the buffer). No row of the other
campaigns within 60 arcsec of a held-out Galaxy Zoo 2 galaxy is trained on.

## The shared loader

A run with more data should differ from its control in the data and not in how images are read. The winning files of the
two searches each had their own input code, so they were rewritten once to take batches from one loader
(`extra/loader.py`, `extra/cache.py`). The rewritten files are `results/jobs/<job>/shared_loader/candidate.py`, and the
request that produced them is in `search/adapt.py`.

Images are decoded once into a uint8 cache, in the view the model file uses when it predicts (`cache_view` in the file).
Which rows a step holds and how each is augmented depend on the seed and the step number only. Each pass goes through
the rows in a new random order and cuts them into batches; the remainder is dropped. A control batch is all Galaxy Zoo
2. A more-data batch is half Galaxy Zoo 2 and half rows from one pool of the other campaigns, so at the same minute it
has seen about half as many Galaxy Zoo 2 images as its control. Cells that don't count (no votes, or an answer of
another campaign) are NaN in the target and masked.

A more-data model has one output head per campaign. Its loss is the Galaxy Zoo 2 loss plus the mean of the others. A
more-data run therefore differs from its control in the data and in the extra heads, and this design can't tell the two
apart.

The rewrite changed a few other things:

* The CNN's cache holds its evaluation view (the central 212 of 424 px, resized to 160 px), and the only augmentation
  left is one of the 8 symmetries of the square. The random scale, shift and free rotation its own file had are gone.
* The transformer keeps its augmentation, a turn and a mirror of a log-polar view. The view is computed without the
  library call of the winning file and differs from it by at most one grey level at a few grid points per image. Rows
  come in permutation passes from the host, where the winning file made one shuffled pass and then drew rows with
  replacement on the GPU.

The cache of the Galaxy Zoo 2 training split is 13.1 GB for the CNN (170,377 images of 160 x 160, about 100 seconds to
build with 7 processes) and 8.4 GB for the transformer (128 x 128, about 12 minutes). A run reads it once before its
clock starts. Each row is read with its own read call. On the disks used here, rows not yet in memory came at about
2,700 images a second that way and at about 580 through a memory map.

The runs that used the loader are listed under [later runs](experiments.md#later-runs-best-reading-and-more-data), and
the commands are under [the shared-loader runs](commands.md#the-shared-loader-runs).
