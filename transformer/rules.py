"""What counts as a plain transformer in the formulation search, and the checks for it.

``cnn/harness.py --arm transformer`` calls ``check_source`` on the text of a candidate, ``before_import`` before it is
imported and ``check_model`` on the trained Keras model. A model that fails scores nothing. The short trial run already
includes this check.

Allowed is a linear token embedding (one strided convolution as patch projection counts), position information, the
usual blocks of attention, MLP, layer norm and residuals, and an output layer, as encoder, decoder or both. Not allowed
are other convolutions, pooling over image grids, attention made for images, and pretrained weights.
"""

from __future__ import annotations

import re

TAGS = ("FORMULATION_INPUT", "FORMULATION_OUTPUT", "OUTPUT_RULE", "TOKENS_PER_IMAGE", "SEQUENCE_LENGTH")
CATEGORIES = ("tokenisation", "target", "auxiliary objective", "architecture size", "recipe", "reference")
BARRED = [
    (r"keras\.applications|keras_hub|keras_cv|from_preset|load_weights|load_model|get_file|weights\s*=\s*[\"']|imagenet",
     "pretrained weights or a model zoo (the network is trained from random weights)"),
    (r"swin|maxvit|coatnet|convnext|efficientnet|resnet|densenet|mobilenet|patch_?merging|shifted[ _-]?window|window_?attention",
     "an architecture built for images or a hybrid front end (that belongs in the model ladder, not here)"),
    (r"(?<!Global)MaxPooling|(?<!Global)AveragePooling|GlobalMaxPooling[23]D|GlobalAveragePooling[23]D|DepthwiseConv|SeparableConv|"
     r"Conv[123]DTranspose|Conv3D|ops\.conv|ops\.nn\.conv|conv_transpose|depthwise_conv|separable_conv|max_pool|"
     r"average_pool|avg_pool|lax\.conv|conv_general|reduce_window",
     "convolution or pooling other than the single patch projection (one Conv1D/Conv2D layer with stride = kernel, or Dense)"),
]
# GlobalAveragePooling1D and GlobalMaxPooling1D stay allowed, as a read-out over the tokens
POOLING = re.compile(r"(Max|Average)Pooling[123]D|Global(Max|Average)Pooling[23]D")
ATTENTION = re.compile(r"attention", re.I)


def check_source(source: str, tags: dict) -> list[str]:
    """Reasons to refuse a candidate, on top of the common checks of the harness."""
    problems = []
    for pattern, what in BARRED:
        hit = re.search(pattern, source, flags=re.I)
        if hit:
            problems.append(f"uses {what} (found '{hit.group(0)}')")
    if tags.get("family") is not None and tags["family"] != "transformer":
        problems.append('FAMILY must be "transformer" in this search')
    if tags.get("pretrained") is not None and tags["pretrained"] != "none":
        problems.append('PRETRAINED must be "none" in this search')
    for tag in ("formulation_input", "formulation_output", "output_rule"):
        value = tags.get(tag)
        if value is not None and not (isinstance(value, str) and value.strip() and "\n" not in value and len(value) <= 400):
            problems.append(f"{tag.upper()} must be one line of text (at most 400 characters)")
    for tag in ("tokens_per_image", "sequence_length"):
        value = tags.get(tag)
        if value is not None and not (isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 200000):
            problems.append(f"{tag.upper()} must be a whole number of tokens")
    return problems


def before_import() -> None:
    """Make Keras's download helper raise, so that no weights are fetched."""
    import keras

    def refuse(*_args, **_kwargs):
        raise RuntimeError("downloads are barred in this search: the network is trained from random weights")

    keras.utils.get_file = refuse
    try:
        from keras.src.utils import file_utils

        file_utils.get_file = refuse
    except Exception:
        pass


def all_layers(model) -> list:
    try:
        return list(model._flatten_layers(include_self=False, recursive=True))
    except AttributeError:
        seen, stack, out = set(), list(getattr(model, "layers", [])), []
        while stack:
            layer = stack.pop()
            if id(layer) not in seen:
                seen.add(id(layer))
                out.append(layer)
                stack.extend(getattr(layer, "_layers", None) or [])
        return out


def check_model(model) -> dict:
    """Count the layer types of the trained model. Raises if it is not a plain transformer."""
    import keras

    if not isinstance(model, keras.Model):
        raise ValueError("not checked as a plain transformer: train() must return the trained network as a keras.Model "
                         'under "model" (every trained weight inside it)')
    layers = all_layers(model)
    types: dict[str, int] = {}
    custom, problems, convs, attention, lengths = set(), [], [], 0, set()
    for layer in layers:
        name = type(layer).__name__
        types[name] = types.get(name, 0) + 1
        if not type(layer).__module__.startswith("keras"):
            custom.add(name)
        if POOLING.fullmatch(name):
            problems.append(f"a pooling layer over a grid or along the sequence ({name})")
        if isinstance(layer, (keras.layers.Conv1D, keras.layers.Conv2D, keras.layers.Conv3D)) or name.startswith("Conv"):
            convs.append(layer)
        if isinstance(layer, (keras.layers.MultiHeadAttention, keras.layers.Attention, keras.layers.AdditiveAttention)) \
                or (name in custom and ATTENTION.search(name)):
            attention += 1
            try:
                lengths.add(int(layer.output.shape[1]))
            except Exception:
                pass
    if len(convs) > 1:
        problems.append(f"{len(convs)} convolution layers (one patch projection is the most)")
    for layer in convs[:1]:
        kernel, strides = tuple(getattr(layer, "kernel_size", ())), tuple(getattr(layer, "strides", ()))
        linear = getattr(layer, "activation", None) in (None, keras.activations.linear)
        if kernel != strides or getattr(layer, "padding", "valid") != "valid" or not linear \
                or set(getattr(layer, "dilation_rate", (1,))) != {1} or getattr(layer, "groups", 1) != 1:
            problems.append(f"a convolution that is not a pure patch projection (kernel {kernel}, strides {strides}, "
                            f"padding {getattr(layer, 'padding', None)}, linear {linear})")
    if not attention:
        problems.append("no attention layer (keras.layers.MultiHeadAttention, or an own layer class with 'Attention' in its name)")
    found = {"layer_types": dict(sorted(types.items())), "own_layer_classes": sorted(custom), "attention_layers": attention,
             "convolution_layers": len(convs), "attention_sequence_lengths": sorted(lengths),
             "params_checked": int(model.count_params())}
    if problems:
        raise ValueError("not a plain transformer: " + "; ".join(problems) + f". Layer types found: {found['layer_types']}")
    return dict(found, transformer_check="passed")
