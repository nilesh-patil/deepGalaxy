import keras.backend as K
from keras import layers
from keras.layers import Input
from keras.models import Model
from keras.regularizers import l1,l2
from keras.layers import Dense, Activation, Lambda, Conv2D, BatchNormalization, Dropout
from keras.layers import MaxPooling2D, GlobalMaxPooling2D, AveragePooling2D, GlobalAveragePooling2D

def identity_block(input_tensor, kernel_size, filters, stage, block,dropout_rate=0.25, weight_decay=1e-4):

    """
    The identity block is the block that has no conv layer at shortcut.

    # Arguments
        input_tensor: input tensor
        kernel_size: defualt 3, the kernel size of middle conv layer at main path
        filters: list of integers, the filterss of 3 conv layer at main path
        stage: integer, current stage label, used for generating layer names
        block: 'a','b'..., current block label, used for generating layer names
    # Returns
        Output tensor for the block.
    """

    filters1, filters2, filters3 = filters
    bn_axis = 3

    conv_name_base = 'res_' + str(stage) + block + '_branch'
    bn_name_base = 'bn_' + str(stage) + block + '_branch'

    x = BatchNormalization(axis=bn_axis, name=bn_name_base + '2a')(input_tensor)
    x = Conv2D(filters = filters1,
               kernel_size = (1, 1),
               name=conv_name_base + '2a',
               kernel_regularizer=l1(weight_decay))(x)
    x = Activation('relu')(x)
    #x = Lambda(lambda x : K.dropout(x, dropout_rate))(x)
    x = Dropout(dropout_rate)(x,training=True)


    x = BatchNormalization(axis=bn_axis, name=bn_name_base + '2b')(x)
    x = Conv2D(filters = filters2,
               kernel_size = kernel_size,
               padding='same',
               name=conv_name_base + '2b',
               kernel_regularizer=l1(weight_decay))(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)


    x = BatchNormalization(axis=bn_axis, name=bn_name_base + '2c')(x)
    x = Conv2D(filters = filters3,
               kernel_size = (1, 1),
               name=conv_name_base + '2c',
               kernel_regularizer=l1(weight_decay))(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)

    x = layers.add([x, input_tensor])

    return x

def conv_block(input_tensor, kernel_size, filters, stage, block, strides=(2, 2),dropout_rate=0.25, weight_decay=1e-4):

    """conv_block is the block that has a conv layer at shortcut

    # Arguments
        input_tensor: input tensor
        kernel_size: defualt 3, the kernel size of middle conv layer at main path
        filters: list of integers, the filterss of 3 conv layer at main path
        stage: integer, current stage label, used for generating layer names
        block: 'a','b'..., current block label, used for generating layer names
    # Returns
        Output tensor for the block.
    """

    filters1, filters2, filters3 = filters
    bn_axis = 3

    conv_name_base = 'res_' + str(stage) + block + '_branch'
    bn_name_base = 'bn_' + str(stage) + block + '_branch'


    x = BatchNormalization(axis=bn_axis, name=bn_name_base + '2a')(input_tensor)
    x = Conv2D(filters = filters1,
               kernel_size = (1, 1),
               strides=strides,
               name=conv_name_base + '2a',
               kernel_regularizer=l1(weight_decay))(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)


    x = BatchNormalization(axis=bn_axis, name=bn_name_base + '2b')(x)
    x = Conv2D(filters = filters2,
               kernel_size = kernel_size,
               padding='same',
               name=conv_name_base + '2b',
               kernel_regularizer=l1(weight_decay))(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)


    x = BatchNormalization(axis=bn_axis, name=bn_name_base + '2c')(x)
    x = Conv2D(filters = filters3,
               kernel_size = (1, 1),
               name=conv_name_base + '2c',
               kernel_regularizer=l1(weight_decay))(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)


    shortcut = BatchNormalization(axis=bn_axis, name=bn_name_base + '1')(input_tensor)
    shortcut = Conv2D(filters = filters3,
                      kernel_size = (1, 1),
                      strides=strides,
                      name=conv_name_base + '1')(shortcut)
    shortcut = Activation('relu')(shortcut)
    shortcut = Dropout(dropout_rate)(shortcut,training=True)

    x = layers.add([x, shortcut])

    return x


def ResNet(input_shape=(75,75,3),
           regulizer_parameter=1e-4,
           dropout_rate=0.25):
    
    """
    Instantiates the ResNet architecture.
    
    # Arguments
        input_shape: optional shape tuple, only to be specified
    # Raises
        invalid input shape.
    """

    # Determine proper input shape

    main_input = Input(shape=input_shape, name='Main-Input')
    bn_axis = 3

    x = Conv2D(16, (6, 6), strides=(2, 2), name='conv1')(main_input)
    x = BatchNormalization(axis=bn_axis, name='bn_conv1')(x)
    x = Activation('relu')(x)

    x = conv_block(x,     3, [16, 16, 32], stage=1, block='a', strides=(1, 1))
    x = identity_block(x, 3, [16, 16, 32], stage=1, block='b')
    x = identity_block(x, 3, [16, 16, 32], stage=1, block='c')


    x = conv_block(x,     3, [32, 32, 64], stage=2, block='a', strides=(1, 1))
    x = identity_block(x, 3, [32, 32, 64], stage=2, block='b')
    x = identity_block(x, 3, [32, 32, 64], stage=2, block='c')
    
    
    x = conv_block(x,     3, [64, 64, 128], stage=3, block='a')
    x = identity_block(x, 3, [64, 64, 128], stage=3, block='b')
    x = identity_block(x, 3, [64, 64, 128], stage=3, block='c')

    
    x = conv_block(x,     3, [128, 128, 256], stage=4, block='a')
    x = identity_block(x, 3, [128, 128, 256], stage=4, block='b')
    x = identity_block(x, 3, [128, 128, 256], stage=4, block='c')

    
    x = conv_block(x,     3, [256, 256, 512], stage=5, block='a')
    x = identity_block(x, 3, [256, 256, 512], stage=5, block='b')
    x = identity_block(x, 3, [256, 256, 512], stage=5, block='c')
    
    
    x = AveragePooling2D((3, 3), name='avg_pool')(x)
    
    
    x = BatchNormalization()(x)
    x = Dense(1024,
              kernel_regularizer = l1(regulizer_parameter),
              activity_regularizer = l1(regulizer_parameter),
              bias_regularizer = l1(regulizer_parameter),
              kernel_initializer='he_normal',
              bias_initializer='ones'
             )(x)
    x = Activation('relu')(x)
    features = Dropout(dropout_rate)(x,training=True)

    return(main_input, features)