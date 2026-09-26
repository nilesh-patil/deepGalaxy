import keras.backend as K
from keras.regularizers import l1
from keras.models import Model, load_model
from keras.optimizers import Adagrad, Adadelta, Adam
from keras.layers import Input, Dense, Conv2D, LocallyConnected2D, Lambda, MaxPool2D, Activation, BatchNormalization, Dropout

from .utils import classifier_module


def get_locallyConnected(input_shape=(75,75,3), dropout_rate=0.25, regulizer_parameter=1e-5 ,multiple_output=False ):
    
    K.clear_session()

    main_input = Input(shape=input_shape, name='Main-Input')

    x = BatchNormalization()(main_input)
    x = Conv2D(filters=8,
               kernel_size=(6,6),
               strides=(1,1),
               kernel_regularizer = l1(regulizer_parameter),
               activity_regularizer = l1(regulizer_parameter),
               bias_regularizer = l1(regulizer_parameter),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Dropout(dropout_rate)(x,training=True)

    x = BatchNormalization()(x)
    x = Conv2D(filters=16,
               kernel_size=(5,5),
               strides=(1,1),
               kernel_regularizer = l1(regulizer_parameter),
               activity_regularizer = l1(regulizer_parameter),
               bias_regularizer = l1(regulizer_parameter),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Conv2D(filters=16,
               kernel_size=(5,5),
               strides=(2,2),
               kernel_regularizer = l1(regulizer_parameter),
               activity_regularizer = l1(regulizer_parameter),
               bias_regularizer = l1(regulizer_parameter),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)


    x = BatchNormalization()(x)
    x = Conv2D(filters=32,
               kernel_size=(4,4),
               strides=(1,1),
               kernel_regularizer = l1(regulizer_parameter),
               activity_regularizer = l1(regulizer_parameter),
               bias_regularizer = l1(regulizer_parameter),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Conv2D(filters=32,
               kernel_size=(4,4),
               strides=(2,2),
               kernel_regularizer = l1(regulizer_parameter),
               activity_regularizer = l1(regulizer_parameter),
               bias_regularizer = l1(regulizer_parameter),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)


    x = BatchNormalization()(x)
    x = Conv2D(filters=64,
               kernel_size=(2,2),
               strides=(1,1),
               kernel_regularizer = l1(regulizer_parameter),
               activity_regularizer = l1(regulizer_parameter),
               bias_regularizer = l1(regulizer_parameter),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Conv2D(filters=64,
               kernel_size=(2,2),
               strides=(2,2),
               kernel_regularizer = l1(regulizer_parameter),
               activity_regularizer = l1(regulizer_parameter),
               bias_regularizer = l1(regulizer_parameter),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)


    x = BatchNormalization()(x)
    x = Conv2D(filters=128,
               kernel_size=(2,2),
               strides=(1,1),
               kernel_regularizer = l1(regulizer_parameter),
               activity_regularizer = l1(regulizer_parameter),
               bias_regularizer = l1(regulizer_parameter),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Conv2D(filters=128,
               kernel_size=(2,2),
               strides=(1,1),
               kernel_regularizer = l1(regulizer_parameter),
               activity_regularizer = l1(regulizer_parameter),
               bias_regularizer = l1(regulizer_parameter),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)


    x = BatchNormalization()(x)
    x = Conv2D(filters=256,
               kernel_size=(2,2),
               strides=(1,1),
               kernel_regularizer = l1(regulizer_parameter),
               activity_regularizer = l1(regulizer_parameter),
               bias_regularizer = l1(regulizer_parameter),
               kernel_initializer='he_normal',
               bias_initializer='ones'
              )(x)
    x = Conv2D(filters=256,
               kernel_size=(2,2),
               strides=(1,1),
               kernel_regularizer = l1(regulizer_parameter),
               activity_regularizer = l1(regulizer_parameter),
               bias_regularizer = l1(regulizer_parameter),
               kernel_initializer='he_normal',
               bias_initializer='ones',
               padding='same'
              )(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)


    x = BatchNormalization()(x)
    x = LocallyConnected2D(filters=512,
                           kernel_size=(2,2),
                           kernel_regularizer = l1(regulizer_parameter),
                           activity_regularizer = l1(regulizer_parameter),
                           bias_regularizer = l1(regulizer_parameter),
                           kernel_initializer='he_normal',
                           bias_initializer='ones'
                          )(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)


    x = BatchNormalization()(x)
    x = LocallyConnected2D(filters=512,
                           kernel_size=(2,2),
                           kernel_regularizer = l1(regulizer_parameter),
                           activity_regularizer = l1(regulizer_parameter),
                           bias_regularizer = l1(regulizer_parameter),
                           kernel_initializer='he_normal',
                           bias_initializer='ones'
                          )(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)

    x = BatchNormalization()(x)
    x = Dense(1024,
              kernel_regularizer = l1(regulizer_parameter),
              activity_regularizer = l1(regulizer_parameter),
              bias_regularizer = l1(regulizer_parameter),
              kernel_initializer='he_normal',
              bias_initializer='ones'
             )(x)
    x = Activation('relu')(x)
    x = Dropout(dropout_rate)(x,training=True)

    
    x = BatchNormalization()(x)
    main_output = classifier_module(incoming_layer=x,
                                    dropout_rate=dropout_rate,
                                    multiple_output=multiple_output)


    model = Model(inputs=main_input, outputs=main_output, name='LOCALLY-CONNECTED')
    
    return(model)