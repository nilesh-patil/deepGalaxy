# Licence and citation

The code is free to use under the MIT licence. The data, and everything computed from it, may not be used commercially.
This page is a summary; the files it links to are what counts.

## The code

The repository code is under the [MIT](https://github.com/nilesh-patil/deepGalaxy/blob/master/LICENSE) licence. Two of
the files from 2017, `resnet_utils.py` and `densenet_utils.py`, are adapted from other people's Keras code, also under
MIT. [`THIRD_PARTY.md`](https://github.com/nilesh-patil/deepGalaxy/blob/master/THIRD_PARTY.md) names the sources and has
the notice.

## The data

The votes and pictures of all four Galaxy Zoo sets are under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/): give credit, no commercial use, share under the
same terms. The same holds for what was computed from them, which here means the predictions, scores, tables and charts,
the lists of galaxy ids, and the votes of single galaxies that some records quote.

The dataset cards also require that all models trained on the data are released as source code by publication. Every
model file, config and training script of the runs reported here is in the repository.

The pictures of 24 test galaxies on this website come from the Sloan Digital Sky Survey through the Galaxy Zoo 2 set.
No other picture is in the repository, and no label file.

[`DATA_LICENCE.md`](https://github.com/nilesh-patil/deepGalaxy/blob/master/DATA_LICENCE.md) has the details: the pinned
sets, the wording on the cards, and the list of files that quote votes.

## The weights

As far as the trained weights derive from the data, they come under its terms. An adapter or a fine-tuned encoder also
derives from its base model and comes under that model's licence. For the weights kept here that is Apache-2.0 or the
LFM Open License v1.0.
[`weights/README.md`](https://github.com/nilesh-patil/deepGalaxy/blob/master/weights/README.md#terms) lists the licence
of each base model.

## Credits and citation

The votes are the work of the Galaxy Zoo volunteers, who are named at
[authors.galaxyzoo.org](http://authors.galaxyzoo.org). The Galaxy Zoo team collected and published them, and Mike
Walmsley put votes and images into the form used here.

If you use the data, or anything here that was computed from it, please cite:

* Galaxy Zoo: Lintott et al. 2008, [MNRAS 389, 1179](https://ui.adsabs.harvard.edu/abs/2008MNRAS.389.1179L)
* Galaxy Zoo 2: Willett et al. 2013, [MNRAS 435, 2835](https://doi.org/10.1093/mnras/stt1458)
* Galaxy Zoo Evo: Walmsley et al. 2025, [arXiv:2512.23691](https://arxiv.org/abs/2512.23691)

The Galaxy Zoo 2 images are from the [Sloan Digital Sky Survey](https://www.sdss.org). The runs with more data also use
Galaxy Zoo DESI, Hubble and CANDELS. Their papers, and what else the dataset cards ask to be cited, are in
[`DATA_LICENCE.md`](https://github.com/nilesh-patil/deepGalaxy/blob/master/DATA_LICENCE.md#citation).

Back to [the reference](index.md).
