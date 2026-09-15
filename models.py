import keras.backend as K
from keras.regularizers import l1
from keras.models import Model, load_model
from keras.optimizers import Adagrad, Adadelta, Adam
from keras.layers import Input, Dense, Conv2D, LocallyConnected2D, Lambda, MaxPool2D, Activation, BatchNormalization, Dropout

class create_model(object):
    """
    Get model
    """

    def __init__(self, regulizer_parameter=5e-8,dropout_rate=0.25,rows=128,cols=128,channels=3):
        """
        name : convnet, locally-connected, densenet
        regulizer_parameter : float
        dropout_rate : float
        """
        self.img_rows = rows
        self.img_cols = cols
        self.img_channels = channels
        self.regulizer_parameter = regulizer_parameter
        self.dropout_rate = dropout_rate
        self.num_classes = 37

    def define_model(self, name,depth=None, dense_blocks=None, growth_rate=None, filters_start=None, weight_decay=None):
        """Defining model"""

        self.name = name

        if self.name=='convnet':
            main_input = Input(shape=(self.img_rows,self.img_cols,self.img_channels), name='Main-Input')

            x = BatchNormalization()(main_input)
            x = Conv2D(filters=16,
                       kernel_size=(6,6),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter)
                      )(x)
            x = Conv2D(filters=16,
                       kernel_size=(6,6),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter)
                      )(x)
            x = Conv2D(filters=16,
                       kernel_size=(6,6),
                       strides=(3,3),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter)
                      )(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x : K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Conv2D(filters=32,
                       kernel_size=(4,4),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter)
                      )(x)
            x = Conv2D(filters=32,
                       kernel_size=(4,4),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter)
                      )(x)
            x = Conv2D(filters=32,
                       kernel_size=(4,4),
                       strides=(2,2),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter)
                      )(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x : K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Conv2D(filters=64,
                       kernel_size=(2,2),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter)
                      )(x)
            x = Conv2D(filters=64,
                       kernel_size=(2,2),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter)
                      )(x)
            x = Conv2D(filters=64,
                       kernel_size=(4,4),
                       strides=(2,2),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter)
                      )(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x : K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Conv2D(filters=128,
                       kernel_size=(2,2),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter)
                      )(x)
            x = Conv2D(filters=128,
                       kernel_size=(2,2),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter)
                      )(x)
            x = Conv2D(filters=128,
                       kernel_size=(2,2),
                       strides=(2,2),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter)
                      )(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x : K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Dense(units=256,
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter),
                       kernel_initializer='random_uniform',
                       bias_initializer='zeros'
                     )(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x : K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Dense(units=512,
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter),
                       kernel_initializer='random_uniform',
                       bias_initializer='zeros'
                     )(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x : K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Dense(units=1024,
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter),
                       kernel_initializer='random_uniform',
                       bias_initializer='zeros'
                     )(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x : K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Dense(units = 2048,
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter),
                       kernel_initializer='random_uniform',
                       bias_initializer='zeros'
                     )(x)
            features = Lambda(lambda x : x*K.sigmoid(x), name = 'Features')(x)

            main_output = Dense(units=self.num_classes, activation='sigmoid', name='Main-output')(features)

            model = Model(inputs=[main_input], outputs=[main_output])

        if self.name=='locally-connected':

            main_input = Input(shape=(self.img_rows,self.img_cols,self.img_channels), name='Main-Input')

            x = BatchNormalization()(main_input)
            x = Conv2D(filters=16,
                       kernel_size=(6,6),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter))(x)
            x = Conv2D(filters=16,
                       kernel_size=(6,6),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter))(x)
            x = Conv2D(filters=16,
                       kernel_size=(6,6),
                       strides=(3,3),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter))(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x : K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Conv2D(filters=32,
                       kernel_size=(4,4),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter))(x)
            x = Conv2D(filters=32,
                       kernel_size=(4,4),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter))(x)
            x = Conv2D(filters=32,
                       kernel_size=(4,4),
                       strides=(2,2),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter))(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x : K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Conv2D(filters=64,
                       kernel_size=(2,2),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter))(x)
            x = Conv2D(filters=64,
                       kernel_size=(2,2),
                       strides=(1,1),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter))(x)
            x = Conv2D(filters=64,
                       kernel_size=(4,4),
                       strides=(2,2),
                       kernel_regularizer = l1(self.regulizer_parameter),
                       activity_regularizer = l1(self.regulizer_parameter),
                       bias_regularizer = l1(self.regulizer_parameter))(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x : K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = LocallyConnected2D(filters=128,
                                   kernel_size=(2,2),
                                   strides=(2,2),
                                   kernel_regularizer = l1(self.regulizer_parameter),
                                   activity_regularizer = l1(self.regulizer_parameter),
                                   bias_regularizer = l1(self.regulizer_parameter),
                                   kernel_initializer='random_uniform',
                                   bias_initializer='zeros'
                                  )(x)
            x = LocallyConnected2D(filters=128,
                                   kernel_size=(2,2),
                                   strides=(2,2),
                                   kernel_regularizer = l1(self.regulizer_parameter),
                                   activity_regularizer = l1(self.regulizer_parameter),
                                   bias_regularizer = l1(self.regulizer_parameter),
                                   kernel_initializer='random_uniform',
                                   bias_initializer='zeros'
                                  )(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x: K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Dense(units = 256,
                      kernel_regularizer = l1(self.regulizer_parameter),
                      activity_regularizer = l1(self.regulizer_parameter),
                      bias_regularizer = l1(self.regulizer_parameter),
                      kernel_initializer='random_uniform',
                      bias_initializer='zeros'
                     )(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x: K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Dense(units = 512,
                      kernel_regularizer = l1(self.regulizer_parameter),
                      activity_regularizer = l1(self.regulizer_parameter),
                      bias_regularizer = l1(self.regulizer_parameter),
                      kernel_initializer='random_uniform',
                      bias_initializer='zeros'
                     )(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x: K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Dense(units = 1024,
                      kernel_regularizer = l1(self.regulizer_parameter),
                      activity_regularizer = l1(self.regulizer_parameter),
                      bias_regularizer = l1(self.regulizer_parameter),
                      kernel_initializer='random_uniform',
                      bias_initializer='zeros'
                     )(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x: K.dropout(x,level=self.dropout_rate))(x)


            x = BatchNormalization()(x)
            x = Dense(units = 2048,
                      kernel_regularizer = l1(self.regulizer_parameter),
                      activity_regularizer = l1(self.regulizer_parameter),
                      bias_regularizer = l1(self.regulizer_parameter),
                      kernel_initializer='random_uniform',
                      bias_initializer='zeros'
                     )(x)
            x = Lambda(lambda x : x*K.sigmoid(x))(x)
            x = Lambda(lambda x: K.dropout(x,level=self.dropout_rate))(x)

            main_output = Dense(units=self.num_classes, activation='sigmoid', name='Main-output')(x)

            model = Model(inputs=[main_input], outputs=[main_output])

        if self.name=='densenet':

            from DenseNet import densenet

            if depth is None:
                self.depth = 100
            else:
                self.depth = depth
            if dense_blocks is None:
                self.nb_dense_block = 8
            else:
                self.nb_dense_block = dense_block
            if growth_rate is None:
                self.growth_rate = 12
            else:
                self.growth_rate = growth_rate
            if filters_start is None:
                self.nb_filter = 8
            else:
                self.nb_filter = filters_start
            if weight_decay is None:
                self.weight_decay = self.regulizer_parameter
            else:
                self.weight_decay = filters_start

            model = densenet.DenseNet(nb_classes = self.num_classes,
                                      img_dim = (self.img_rows,self.img_cols,self.img_channels),
                                      nb_dense_block = self.nb_dense_block,
                                      growth_rate = self.growth_rate,
                                      nb_filter = self.nb_filter,
                                      dropout_rate = self.dropout_rate,
                                      weight_decay = self.weight_decay)
        self.structure = model

    def load_weights(self,weight_path):

        self.structure.load_weights(weight_path)
