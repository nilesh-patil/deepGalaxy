"""Image encoders without a language model: encoder, pooled vector, regression head.

Keras 3 on JAX with pretrained weights from KerasHub presets.

config.py    the config the search edits
model.py     builds and trains the model
run.py       runs one config with the clock and the scoring of cnn/harness.py
evaluate.py  scores a finished run on another split
"""
