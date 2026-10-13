"""The 2018 DenseNet on Keras 3.

``densenet_utils.DenseNet`` is imported as it was in 2018 and called with the arguments of
``model_densenet.get_densenet``. Differences:

* The classifier module is copied here, because ``utils.py`` imports ``keras.layers.core``, which is gone in Keras 3.
* 30 sigmoid outputs (10 questions of the GZ2 Hugging Face release) in place of the 37 Kaggle columns, without the 1x1
  spatial axes.
* ``AlwaysDropout`` keeps dropout on while predicting. In Keras 3 ``Dropout(...)(x, training=True)`` would put all later
  layers into training mode too, and batch normalisation would overwrite its statistics.
* The L2 penalty on layer outputs is off (``activity_l2=True`` turns it on). It starts near 70 against a mean squared
  error near 0.28, and after one pass over the training data the network still did no better than the mean vote
  fractions. The penalties on kernels, biases and batch-norm scales are kept.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "jax")   # as in train.py; the recorded run set torch

import keras
from keras.layers import Activation, BatchNormalization, Dense, Dropout, Reshape
from keras.models import Model
from keras.regularizers import l2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import densenet_utils  # noqa: E402  (the 2018 file, unchanged)
from densenet_utils import DenseNet  # noqa: E402


@keras.saving.register_keras_serializable(package="galaxy")
class AlwaysDropout(Dropout):
    """Dropout that stays on in prediction."""

    def __call__(self, inputs, training=None, **kwargs):
        return super().__call__(inputs, **kwargs)  # the flag is not passed on to later layers

    def call(self, inputs, training=None):
        return super().call(inputs, training=True)


densenet_utils.Dropout = AlwaysDropout  # the 2018 builder looks the name up in its own module

N_OUTPUTS = 30
INPUT_SHAPE = (75, 75, 3)


def classifier_module(incoming_layer, regulizer_parameter=1e-4, dropout_rate=0.25, n_outputs=N_OUTPUTS):
    """The single-output branch of the 2018 ``utils.classifier_module``."""
    x = BatchNormalization()(incoming_layer)
    x = Dense(2408,
              kernel_regularizer=l2(regulizer_parameter),
              activity_regularizer=l2(regulizer_parameter),
              bias_regularizer=l2(regulizer_parameter),
              kernel_initializer='he_normal',
              bias_initializer='ones')(x)
    x = Activation('relu', name='features')(x)
    x = AlwaysDropout(dropout_rate)(x, training=True)
    return Dense(n_outputs, activation='sigmoid', name='output-layer')(x)


def get_densenet(input_shape=INPUT_SHAPE, dropout_rate=0.25, regulizer_parameter=1e-5, activity_l2=False):
    keras.backend.clear_session()
    main_input, densenet_layers = DenseNet(input_shape=input_shape,
                                           depth=43,
                                           nb_dense_block=5,
                                           growth_rate=10,
                                           nb_filter=8,
                                           regulizer_parameter=regulizer_parameter,
                                           dropout_rate=dropout_rate)
    x = BatchNormalization()(densenet_layers)
    main_output = classifier_module(incoming_layer=x,
                                    dropout_rate=dropout_rate,
                                    regulizer_parameter=regulizer_parameter)
    main_output = Reshape((N_OUTPUTS,))(main_output)
    model = Model(inputs=main_input, outputs=main_output, name='DENSENET')
    if not activity_l2:
        for layer in model.layers:
            if getattr(layer, "activity_regularizer", None) is not None:
                layer.activity_regularizer = None
    return model
