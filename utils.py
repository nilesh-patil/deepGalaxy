import numpy as np
import keras.backend as K
from keras.layers.core import Lambda
from keras.regularizers import l2
from keras.layers import BatchNormalization, Conv2D, Activation, MaxPool2D

from .data import get_image

def rmse(y_true, y_pred):

    loss = K.sqrt(K.mean(K.square(y_pred - y_true), axis=-1))

    return(loss)


def mse_vector(y_true, y_pred):

    error = K.mean(K.square(y_true - y_pred), axis=0)

    return(error)


def rmse_vector(y_true, y_pred):

    loss = K.sqrt(K.mean(K.square(y_pred - y_true), axis=0))

    return(loss)

def rmse_relative(y_true, y_pred):

    loss = K.sqrt(K.mean(K.square(y_pred - y_true), axis=-1))
    rel_loss = loss*1.0/(y_true+1.0)
    
    return(rel_loss)

def bce_vector(y_true, y_pred):
    
    loss = K.mean(K.binary_crossentropy(y_true, y_pred), axis=0)
    
    return(loss)

def predict_batch(file_names, model,train_output):
    
    objids = []
    images = []
    actual = []
    
    for file_name in file_names:
        objid = np.int64(file_name.split('/')[-1].split('.')[0])
        img = get_image(file_name, input_size, spread)
        img_p = img*1.0/255

        actual += [train_output.loc[objid][3:]]
        objids += [objid]
        images += [img_p]

    actual = np.array(actual)           
    objids = np.array(objids)
    images = np.array(images)
    
    predicted = []
    for i in range(50):
        pred = model.predict(images,batch_size=25)
        predicted += [pred]

    predicted = np.array(predicted)
    predicted_mu = predicted.mean(axis=0)
    predicted_std = predicted.std(axis=0)
    
    output = {
              'objid' : objids,
              'actual' : actual,
              'predicted_mu' : predicted_mu,
              'predicted_std' : predicted_std
             }
    
    return(output)