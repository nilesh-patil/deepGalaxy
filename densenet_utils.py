import keras.backend as K
from keras.models import Model
from keras.regularizers import l1,l2
from keras.layers import BatchNormalization
from keras.layers import Conv2D, Dense, Activation
from keras.layers import Input, Concatenate, Lambda, Dropout
from keras.layers import AveragePooling2D, GlobalAveragePooling2D


def conv_factory(x,
                 concat_axis,
                 nb_filter,
                 dropout_rate=0.25,
                 weight_decay=1e-4):
    """
    Apply BatchNorm, Relu 3x3Conv2D, optional dropout

    :param x: Input keras network
    :param concat_axis: int -- index of contatenate axis
    :param nb_filter: int -- number of filters
    :param dropout_rate: int -- dropout rate
    :param weight_decay: int -- weight decay factor

    :returns: keras network with b_norm, relu and Conv2D added
    :rtype: keras network
    """

    x = BatchNormalization(axis=concat_axis,
                           gamma_regularizer=l2(weight_decay),
                           beta_regularizer=l2(weight_decay))(x)
    x = Conv2D(filters = nb_filter,
               kernel_size = (3, 3),
               padding="same",
               kernel_regularizer = l2(weight_decay),
               activity_regularizer = l2(weight_decay),
               bias_regularizer = l2(weight_decay),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Activation('relu')(x)

    if dropout_rate:
        x = Dropout(dropout_rate)(x,training=True)

    return x


def transition(x,
               concat_axis,
               nb_filter,
               dropout_rate=0.25,
               weight_decay=1e-4):
    """Apply BatchNorm, Relu 1x1Conv2D, optional dropout and Maxpooling2D

    :param x: keras model
    :param concat_axis: int -- index of contatenate axis
    :param nb_filter: int -- number of filters
    :param dropout_rate: int -- dropout rate
    :param weight_decay: int -- weight decay factor

    :returns: model
    :rtype: keras model, after applying batch_norm, relu-conv, dropout, maxpool

    """

    x = BatchNormalization(axis=concat_axis,
                           gamma_regularizer=l2(weight_decay),
                           beta_regularizer=l2(weight_decay))(x)
    x = Conv2D(filters = nb_filter,
               kernel_size = (1, 1),
               padding="same",
               kernel_regularizer = l2(weight_decay),
               activity_regularizer = l2(weight_decay),
               bias_regularizer = l2(weight_decay),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Activation('relu')(x)
    x = AveragePooling2D((2, 2), strides=(2, 2))(x)

    if dropout_rate:
        x = Dropout(dropout_rate)(x,training=True)


    return x


def denseblock(x, concat_axis, nb_layers, nb_filter, growth_rate,
               dropout_rate=None, weight_decay=1e-4):
    """Build a denseblock where the output of each
       conv_factory is fed to subsequent ones

    :param x: keras model
    :param concat_axis: int -- index of contatenate axis
    :param nb_layers: int -- the number of layers of conv_
                      factory to append to the model.
    :param nb_filter: int -- number of filters
    :param dropout_rate: int -- dropout rate
    :param weight_decay: int -- weight decay factor

    :returns: keras model with nb_layers of conv_factory appended
    :rtype: keras model

    """

    list_feat = [x]

    for i in range(nb_layers):
        x = conv_factory(x,
                         concat_axis,
                         growth_rate,
                         dropout_rate,
                         weight_decay)
        list_feat.append(x)
        x = Concatenate(axis=concat_axis)(list_feat)
        nb_filter += growth_rate

    return x, nb_filter


def denseblock_altern(x,
                      concat_axis,
                      nb_layers,
                      nb_filter,
                      growth_rate,
                      dropout_rate=None,
                      weight_decay=1e-4):
    """Build a denseblock where the output of each conv_factory
       is fed to subsequent ones. (Alternative of a above)

    :param x: keras model
    :param concat_axis: int -- index of contatenate axis
    :param nb_layers: int -- the number of layers of conv_
                      factory to append to the model.
    :param nb_filter: int -- number of filters
    :param dropout_rate: int -- dropout rate
    :param weight_decay: int -- weight decay factor

    :returns: keras model with nb_layers of conv_factory appended
    :rtype: keras model

    * The main difference between this implementation and the implementation
    above is that the one above
    """

    for i in range(nb_layers):
        merge_tensor = conv_factory(x,
                                    concat_axis,
                                    growth_rate,
                                    dropout_rate,
                                    weight_decay)
        x = Concatenate(axis=concat_axis)([merge_tensor, x])
        nb_filter += growth_rate

    return x, nb_filter


def DenseNet(depth,
             nb_dense_block,
             growth_rate,
             nb_filter,
             input_shape=(75,75,3),
             dropout_rate=0.25,
             regulizer_parameter=1e-4):
    
    """ Build the DenseNet model

    :param nb_classes: int -- number of classes
    :param input_shape: tuple -- (channels, rows, columns)
    :param depth: int -- how many layers
    :param nb_dense_block: int -- number of dense blocks to add to end
    :param growth_rate: int -- number of filters to add
    :param nb_filter: int -- number of filters
    :param dropout_rate: float -- dropout rate
    :param weight_decay: float -- weight decay

    :returns: keras model with nb_layers of conv_factory appended
    :rtype: keras model

    """

    concat_axis = -1

    main_input = Input(shape=input_shape, name='Main-Input')

    assert (depth - 4) % 3 == 0, "Depth must be 3 N + 4"

    # layers in each dense block
    nb_layers = int((depth - 4) / 3)

    # Initial convolution
    x = BatchNormalization()(main_input)
    x = Conv2D(filters = nb_filter,
               kernel_size = (6, 6),
               padding="same",
               name="initial_conv2D",
               kernel_regularizer = l2(regulizer_parameter),
               activity_regularizer = l2(regulizer_parameter),
               bias_regularizer = l2(regulizer_parameter),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Activation('relu')(x)

    # Add dense blocks
    for block_idx in range(nb_dense_block - 1):
        x, nb_filter = denseblock(x = x,
                                  concat_axis = concat_axis,
                                  nb_layers = nb_layers,
                                  nb_filter = nb_filter,
                                  growth_rate = growth_rate,
                                  dropout_rate=dropout_rate,
                                  weight_decay=regulizer_parameter)
        # add transition
        x = transition(x = x,
                       concat_axis = concat_axis,
                       nb_filter = nb_filter,
                       dropout_rate=dropout_rate,
                       weight_decay=regulizer_parameter)

    # The last denseblock does not have a transition
    x, nb_filter = denseblock(x = x,
                              concat_axis = concat_axis,
                              nb_layers = nb_layers,
                              nb_filter = nb_filter,
                              growth_rate = growth_rate,
                              dropout_rate = dropout_rate,
                              weight_decay = regulizer_parameter)
    x = AveragePooling2D((3, 3), name='avg_pool')(x)
    
    x = BatchNormalization()(x)
    x = Dense(1024,
              kernel_regularizer = l2(regulizer_parameter),
              activity_regularizer = l2(regulizer_parameter),
              bias_regularizer = l2(regulizer_parameter),
              kernel_initializer='he_normal',
              bias_initializer='ones'
             )(x)
    x = Activation('relu')(x)
    features = Dropout(dropout_rate)(x,training=True)

    return(main_input, features)
