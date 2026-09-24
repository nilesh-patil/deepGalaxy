import numpy as np
from os.path import getsize
from skimage.exposure import equalize_adapthist

import keras.backend as K
from keras.regularizers import l2
from keras.layers.core import Lambda
from keras.layers import BatchNormalization, Conv2D, Activation, MaxPool2D

from .data import get_image

def mse_vector(y_true, y_pred):

    error = K.mean(K.square(y_true - y_pred), axis=0)

    return(error)

def rmse(y_true, y_pred):

    loss = K.sqrt(K.mean(K.square(y_pred - y_true), axis=-1))

    return(loss)

def rmse_vector(y_true, y_pred):

    loss = K.sqrt(K.mean(K.square(y_pred - y_true), axis=0))

    return(loss)


def bce_vector(y_true, y_pred):
    
    loss = K.mean(K.binary_crossentropy(y_true, y_pred), axis=0)
    
    return(loss)

def multitask_loss(y_true, y_pred):
    
    # Avoid divide by 0
    y_pred = K.clip(y_pred, K.epsilon(), 1 - K.epsilon())
    
    # Multi-task loss
    loss = K.mean(K.sum(- y_true * K.log(y_pred) - (1 - y_true) * K.log(1 - y_pred), axis=1))
    
    return(loss)

def predict_batch(file_names, spread=125, input_size=(75,75), batch=25, model=None, equalize_hist=True,multi_output=False):
    
    objids = []
    images = []
    
    for file_name in file_names:
        objid = np.int64(file_name.split('/')[-1].split('.')[0])
        img = get_image(file_name, input_size, spread)
        
        if equalize_hist:
            img_p = equalize_adapthist(img)
        else:
            img_p = img*1.0/255
            
        objids += [objid]
        images += [img_p]

    objids = np.array(objids)
    images = np.array(images)
    
    predicted = []
    for i in range(50):
        pred = model.predict(images, batch_size=batch)
        
        if multi_output:
             pred = np.concatenate(pred,-1)
        predicted += [pred]
    
        
    predicted = np.array(predicted)
    predicted_mu = predicted.mean(axis=0)
    predicted_std = predicted.std(axis=0)
    
    output = {
              'objid' : objids,
              'predicted_mu' : predicted_mu,
              'predicted_std' : predicted_std
             }
    
    return(output)