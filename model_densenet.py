import keras.backend as K
from keras.regularizers import l1
from keras.models import Model, load_model
from keras.optimizers import Adagrad, Adadelta, Adam
from keras.layers import Input, Dense, Conv2D, LocallyConnected2D, Lambda, MaxPool2D, Activation, BatchNormalization, Dropout

from .densenet_utils import DenseNet
from .utils import classifier_module


def get_densenet(input_shape=(75,75,3), dropout_rate=0.25, regulizer_parameter=1e-5, multiple_output=False):
    
    K.clear_session()

    main_input,densenet_layers = DenseNet(input_shape=input_shape,
                                          depth=43,
                                          nb_dense_block=5,
                                          growth_rate=10,
                                          nb_filter=8,
                                          regulizer_parameter=regulizer_parameter,
                                          dropout_rate=dropout_rate)
    
    
    x = BatchNormalization()(densenet_layers)
    main_output = classifier_module(incoming_layer=x,
                                    dropout_rate=dropout_rate,
                                    regulizer_parameter=regulizer_parameter,
                                    multiple_output=multiple_output)

    
    model = Model(inputs=main_input, outputs=main_output, name='DENSENET')
    
    return(model)