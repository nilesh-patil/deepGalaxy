"""The four sets of the combined table: Galaxy Zoo 2 and three other Galaxy Zoo campaigns.

    python -m extra.sets fetch [set ...]     download both splits at the pinned revision, check the hashes
    python -m extra.sets verify [set ...]    check the hashes of the files on this disk
    python -m extra.sets list                the pins, and the question tree of every campaign on the disk

All come from the Galaxy Zoo Evo collection and share a layout: image, id, sky coordinates, and per answer the votes
(``<question>-<campaign>_<answer>``) and their fraction (``..._fraction``, NaN when the question got no votes).
``<question>-<campaign>_total-votes`` holds the votes for the question.

``FILES`` pins each parquet file by sha256, because a local folder has no revision. From the test splits of the three
other campaigns only id and coordinates are read (``extra/coords.py``).

``GZ_EXTRA_DIR`` may name a folder with one sub-folder per set (``gz_desi/data/train-*.parquet`` ...). Without it the
files go to the Hugging Face cache. Galaxy Zoo 2 is found through ``vlm/data.py`` (``GZ2_DIR``).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import sys
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

NOT_LABELS = ("image", "id_str", "dataset_name", "ra", "dec", "summary")
LICENCE = "CC BY-NC-SA 4.0"


@dataclass(frozen=True)
class GalaxySet:
    key: str
    repo: str
    revision: str
    campaigns: tuple      # campaign tags in the column names, one output head each
    telescope: str        # source of the images
    licence: str = LICENCE


SETS: "OrderedDict[str, GalaxySet]" = OrderedDict(
    (s.key, s)
    for s in [
        GalaxySet("gz_desi", "mwalmsley/gz_desi", "b7583bb2ac445e93c5447a08063acd7c1477fd13", ("dr12", "dr5", "dr8"),
                  "DESI Legacy Imaging Surveys (DECam on the Blanco telescope; for dr8 also the Mayall and Bok telescopes), "
                  "optical grz"),
        GalaxySet("gz_hubble", "mwalmsley/gz_hubble", "5e888fb1540543f9ad5723968f5c944a3de183dd", ("hubble",),
                  "Hubble Space Telescope, ACS legacy surveys"),
        GalaxySet("gz_candels", "mwalmsley/gz_candels", "a6b0897e4efc0b608a4c91d6886d979510d84838", ("candels",),
                  "Hubble Space Telescope, CANDELS (near-infrared WFC3 with ACS)"),
    ]
)
GZ2 = GalaxySet("gz2", "mwalmsley/gz2", "", ("gz2",), "Sloan Digital Sky Survey, optical gri")
ALL = ("gz2",) + tuple(SETS)   # the order in which the manifest reads them

# sha256 of the parquet files of both published splits at the pinned revision
FILES: dict[str, dict[str, str]] = {
    "gz2": {
        "data/test-00000-of-00001.parquet": "0c592ae3a3b87ecfbf35ab6e4b853cb3b0fb16972559ea0f33ca894513024141",
        "data/train-00000-of-00005.parquet": "8962d56718d0c0ac5f5cbff66faead1cbe67cc0f75f11a02657eb12d2698f184",
        "data/train-00001-of-00005.parquet": "0b1a1bbbee4807b1f2b3fe986b7cdd7cccefed64188aa855d1683c86844a1780",
        "data/train-00002-of-00005.parquet": "1dc31cceb82519906c0ce97fca06f3f7e6940225ec698adf8134102428f3f19f",
        "data/train-00003-of-00005.parquet": "ffdc3db07b51f9f3804bff01890eb784595f2e87dd8f3fd88dfe7c5d9f9c6c60",
        "data/train-00004-of-00005.parquet": "c47245c5b9426ce026357ceef5910ae206d3b5d4209b226157cc3e880416c01e",
    },
    "gz_desi": {
        "data/test-00000-of-00008.parquet": "901d0c186a0f187c7553fc305adfffb5783f4ee6a08aff675eb2a0af01a0ca2d",
        "data/test-00001-of-00008.parquet": "34264babc8e4807f494c473c31bce5eac25ed19c8d6d2c49f3063f9ed794d12d",
        "data/test-00002-of-00008.parquet": "97d91b872bf74dc158cd824a2084524b1bc24f3c3bd645b0528facf4a6d74f9c",
        "data/test-00003-of-00008.parquet": "4ef2d0b9e85bd7f3080093343efd265e539f14977267f7df6ee8cacf76350c74",
        "data/test-00004-of-00008.parquet": "1bb3e2f0327a98165ae343e994d6c0b33083da0e760ebed229928a9cee59508b",
        "data/test-00005-of-00008.parquet": "d68a1c29c38db70393dcca1b08f22f1a9d23f34e536e647b1deba23f2becc3d2",
        "data/test-00006-of-00008.parquet": "872e03add3291d0aec729f7d9642b76ccee465efa513f73346ba4a6140dbefec",
        "data/test-00007-of-00008.parquet": "36dbe92cf2cbbf5985eee11fd1c8a0fd883979f5a83111f324438bc5499f02b3",
        "data/train-00000-of-00028.parquet": "db972d5d162696361e227ebeec95086dae899d68cc4d1b967b7b42bb2cf43f20",
        "data/train-00001-of-00028.parquet": "240a06aa79401152f5120a58b0e0233f3c1a979333364adca73625b99ee47506",
        "data/train-00002-of-00028.parquet": "9427fbd6362e4a4580c90775750614c4bd5116889141184381dcddca4eb3e5b7",
        "data/train-00003-of-00028.parquet": "19ebf47907f39d8e5493ef0706fb21ef3e815c6d2c25e68c9e985375a834b89d",
        "data/train-00004-of-00028.parquet": "e983a384a903976f104bd94d285dab0c4159b947d74368274347445e6deb8010",
        "data/train-00005-of-00028.parquet": "8c4e1defb7e77222ea00d21fc270fb4a3e0d55f75df46b8ee294cbf6a6363273",
        "data/train-00006-of-00028.parquet": "38704d91b457d458aefbbca9c2eaadfccf62a60bd87625c82389a1d46350a8cf",
        "data/train-00007-of-00028.parquet": "8842c1019b0fe8ff58c6851479c8cb8fb5bacf394e991032755ab3f2b81c8616",
        "data/train-00008-of-00028.parquet": "8144daa4dbffffad1f1eb326752ab4bb775637fa24d434ea17c095872e057aec",
        "data/train-00009-of-00028.parquet": "136ca5c84af8b82c5c39d0852f26918dcd63ce851b149e0504f125761445035f",
        "data/train-00010-of-00028.parquet": "e06062c6ad5096af73ef907ca9b911483b81f13c7a957e1981f2909e126feb54",
        "data/train-00011-of-00028.parquet": "dd7281bff16742afbf0fbffbed381f612d0e8116abc751c5f2b210de9c4f6ddd",
        "data/train-00012-of-00028.parquet": "d6818187c05c2dc2d3ab15f15e47000d48394437e6c6a94a54bcb18e80957bfd",
        "data/train-00013-of-00028.parquet": "7058e32a52b54dac475f07b309768dd9ba2f7849be46d9c44a75e7f169000b2d",
        "data/train-00014-of-00028.parquet": "ce33afcc3d2d5d8766dc884992c3d0f94160ac24d4d2d06e1e3d9c53b3e3d710",
        "data/train-00015-of-00028.parquet": "0250c9d8513e7bbd30cccd4dc19744a61fb9fbeaaedc9456e6f796222a4cc5b7",
        "data/train-00016-of-00028.parquet": "4253d968551865d2402ffb3b7ce92a649a1d2a8b3498055a274421fdbc8ea822",
        "data/train-00017-of-00028.parquet": "a06f6d908a7907854cdd87b772a683a0dd7c1520bad636510ebef43116ad69af",
        "data/train-00018-of-00028.parquet": "8f45319e167ca222aa1bb3e108bfa01c5089ca1df5489c739495f8d9b128ebc0",
        "data/train-00019-of-00028.parquet": "bdaad27b880111b06a5c4b7e0992826c2d7f2d0c596546288974c210b897f60d",
        "data/train-00020-of-00028.parquet": "e2b134db5afced6a7aca7855863fb6b399d94a2bfd28b6595a83a87e7c3ff58b",
        "data/train-00021-of-00028.parquet": "45d4f03705b43ab323b50e4db51b6ff4028650fc7dac3fbba8bcf9631be2f0ae",
        "data/train-00022-of-00028.parquet": "526b12e5d4a83aa6e4b6f3556765601e5fe5d25967732940e36dc2284e728dfb",
        "data/train-00023-of-00028.parquet": "b71892ca693c219f160c79b9830e46ecdc36533b474e3c565044f7cb7f69f6f3",
        "data/train-00024-of-00028.parquet": "f1aefe526755c4acc5183998f4586acaf6499a79fd341ba4842c56a3e7c00058",
        "data/train-00025-of-00028.parquet": "fb0b14cb440ec3bf3f0ebe61355a6edcd71f238cc4bd66a6e358c1f757d9bf3e",
        "data/train-00026-of-00028.parquet": "9afe2d7d0ab8b9f07ac9da5b99dd982257c69470c5b893fd9272264b727498d2",
        "data/train-00027-of-00028.parquet": "dc9e4a55cf280e354dfc3af088d57b52cf7ef3bc50d1d85c044a5f8b615dc94b",
    },
    "gz_hubble": {
        "data/test-00000-of-00002.parquet": "a5351931cdbb88c3ad095789da400327b5b9ed1fb2a2c5d0b9ce7799fae9421f",
        "data/test-00001-of-00002.parquet": "7fce44e414d58205bf20e0ef71e881f609c9411dca48b5b09ab5e080eafb55b5",
        "data/train-00000-of-00006.parquet": "85b8a8ad6d76fa6378dc58615c161bc6d44b41eff6e497f10ab5ac13c1964305",
        "data/train-00001-of-00006.parquet": "2854be298b58c84e178f0cd4c473ae1b8cd27d2f34fbd090d02e13b3adcc9065",
        "data/train-00002-of-00006.parquet": "a6bddae73898cd04f859c31df6416a537e979f8f701dad278f6a6150620ec2b8",
        "data/train-00003-of-00006.parquet": "d178c589ee2145f1348466e799ea89596493a6a7fb9b7a4d3672ad100a4d1728",
        "data/train-00004-of-00006.parquet": "09026cf16d4c2ead3de189af25acc2e41811cd118e174aeb0bdcac3c514b3bf6",
        "data/train-00005-of-00006.parquet": "23ca36ae98307d1d509abc70fc0a12b8cb174c2ae43b61c107256421dd432715",
    },
    "gz_candels": {
        "data/test-00000-of-00003.parquet": "77346b3f5b307b7f1879b197ad36a2743cb5f6c71dd6f3f2ff5c8dd512e571d3",
        "data/test-00001-of-00003.parquet": "1ae90e6a5bbd787995b2973a0693688cced9b3596504a659a79b5b779f253727",
        "data/test-00002-of-00003.parquet": "fe5131b5a76235dd0aa2310bdbaa0195ac3febf1008b093298cbf5e17784c10b",
        "data/train-00000-of-00011.parquet": "a9cf38ddc2f5df4ef063e9926a6140b1e282bc8a23d77516b4d6ceb0bc6edbc7",
        "data/train-00001-of-00011.parquet": "604428715971fa12bf91a4939241461cec78f5d93c6eff4689687adfc58cbd87",
        "data/train-00002-of-00011.parquet": "14ebc5d49ec98cc4ddbbf27a5e5861ac2d54624354e1d30014ef2c38e4397614",
        "data/train-00003-of-00011.parquet": "0a12c14968db4d3979701fb3703d7b0892bf8eb668b064cc14004205fc8838cb",
        "data/train-00004-of-00011.parquet": "adcd62f6e66b8dd6c7e635ea761bcad972e5a7298bfc988fac354125e9f9c7a1",
        "data/train-00005-of-00011.parquet": "671e06658fdec9837980d4c656520ae6be400098b398c8a6e9082ed9064dcb43",
        "data/train-00006-of-00011.parquet": "26613f28630a8e641f2f0ecd27eda40e6ea6ee6db5843e9bbe16cad249ce43dd",
        "data/train-00007-of-00011.parquet": "0eca1adb2fcd599666b008b3d5d72d4185b2052db2eb77e99a68820c2c8205b5",
        "data/train-00008-of-00011.parquet": "a02e6245657fdbe0969b3b07c26a54d09f0cbe29ddbf7e6054077c6aa2127f42",
        "data/train-00009-of-00011.parquet": "34490ccf4f5a9b88927aa8af34a2ce306ba448ecad028ba7f759377055af99e1",
        "data/train-00010-of-00011.parquet": "b359b94e70326914563ec8df63458c4207c9a1c8340355ecd6a141db87203708",
    },
}


def spec(key: str) -> GalaxySet:
    return GZ2 if key == "gz2" else SETS[key]


@functools.lru_cache(maxsize=None)
def root(key: str) -> Path:
    """Folder holding ``data/<split>-*.parquet`` of one set."""
    if key == "gz2":
        from vlm import data

        return data.data_root()
    env = os.environ.get("GZ_EXTRA_DIR")
    if env:
        return Path(env) / key
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(SETS[key].repo, repo_type="dataset", revision=SETS[key].revision, allow_patterns=["data/*.parquet"]))


def parquet_files(key: str, split: str = "train") -> list[str]:
    """The files of one published split, in the order of ``FILES``. Raises if one is missing."""
    wanted = sorted(name for name in FILES[key] if name.startswith(f"data/{split}-"))
    files = [root(key) / name for name in wanted]
    missing = [str(f) for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"{key}: {len(missing)} parquet files of the {split} split are not on this disk, e.g. {missing[0]}; "
                                "run `python -m extra.sets fetch`")
    return [str(f) for f in files]


def sha256_of(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(keys=ALL) -> list[dict]:
    """Check both splits against ``FILES``. Raises if a hash differs."""
    out, wrong = [], []
    for key in keys:
        for split in ("train", "test"):
            files = parquet_files(key, split)
            for name, path in zip(sorted(n for n in FILES[key] if n.startswith(f"data/{split}-")), files):
                if sha256_of(path) != FILES[key][name]:
                    wrong.append(f"{key}/{name}")
            out.append({"set": key, "split": split, "parquet_files": len(files),
                        "gigabytes": round(sum(os.path.getsize(f) for f in files) / 2**30, 2)})
    if wrong:
        raise RuntimeError(f"{len(wrong)} files do not have the pinned sha256: {wrong[:5]}")
    return out


def pins(key: str) -> dict:
    s = spec(key)
    return {"dataset": s.repo, "revision": revision(key), "licence": s.licence, "files": dict(sorted(FILES[key].items()))}


def revision(key: str) -> str:
    if key == "gz2":
        from vlm import data

        return data.REVISION
    return SETS[key].revision


def label_columns(key: str) -> list[str]:
    import pyarrow.parquet as pq

    return [c for c in pq.ParquetFile(parquet_files(key)[0]).schema_arrow.names if c != "image"]


def labels(key: str, columns: list[str] | None = None):
    """A set's published train split without the images, as a DataFrame in file order."""
    import pandas as pd
    import pyarrow.parquet as pq

    columns = columns or label_columns(key)
    return pd.concat([pq.read_table(f, columns=columns).to_pandas() for f in parquet_files(key)], ignore_index=True)


def tree(columns) -> "OrderedDict[str, OrderedDict[str, list[str]]]":
    """campaign -> question (as in the column names, with its campaign tag) -> answers"""
    out: "OrderedDict[str, OrderedDict[str, list[str]]]" = OrderedDict()
    questions = [c[: -len("_total-votes")] for c in columns if c.endswith("_total-votes")]
    for column in columns:
        if column in NOT_LABELS or column.endswith(("_fraction", "_total-votes")):
            continue
        question = next((q for q in questions if column.startswith(q + "_")), None)
        if question is None:
            raise ValueError(f"column {column!r} belongs to no question")
        campaign = re.fullmatch(r".+-([a-z0-9]+)", question).group(1)
        out.setdefault(campaign, OrderedDict()).setdefault(question, []).append(column[len(question) + 1:])
    return out


def listing() -> list[dict]:
    out = []
    for key, s in SETS.items():
        row = {"set": key, "dataset": s.repo, "revision": s.revision, "telescope": s.telescope, "licence": s.licence}
        try:
            row["campaigns"] = {c: {q: a for q, a in qs.items()} for c, qs in tree(label_columns(key)).items()}
        except FileNotFoundError:
            row["campaigns"] = "not on this disk; run `python -m extra.sets fetch`"
        out.append(row)
    return out


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "list"
    if action not in ("fetch", "verify", "list"):
        sys.exit("usage: python -m extra.sets fetch [set ...] | verify [set ...] | list")
    unknown = [k for k in sys.argv[2:] if k not in ALL]
    if unknown:
        sys.exit(f"unknown set {unknown}; the sets are {list(ALL)}")
    # root() downloads what is missing, so a fetch is the same call as verify
    print(json.dumps(listing() if action == "list" else verify(tuple(sys.argv[2:]) or ALL), indent=1))
