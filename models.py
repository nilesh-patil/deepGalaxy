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
        
        """
        Defining model
        """

        self.name = name

        if self.name=='convnet':

        if self.name=='locally-connected':
            
        if self.name=='resnet':

        if self.name=='densenet':

            
    def load_weights(self,weight_path):

        self.structure.load_weights(weight_path)
