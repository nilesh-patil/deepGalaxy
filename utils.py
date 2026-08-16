import numpy as np
import keras.backend as K
from data import get_image, rescale_image
from keras.layers.core import Lambda
from keras.regularizers import l2
from keras.layers import BatchNormalization, Conv2D, Activation, MaxPool2D


def rmse(y_true, y_pred):

    loss = K.sqrt(K.mean(K.square(y_pred - y_true), axis=-1))

    return(loss)


def mse_vector(y_true, y_pred):

    error = K.mean(K.square(y_true - y_pred), axis=0)

    return(error)


def rmse_vector(y_true, y_pred):

    loss = K.sqrt(K.mean(K.square(y_pred - y_true), axis=0))

    return(loss)


def msle_vector(y_true, y_pred):

    first_log = K.log(K.clip(y_pred, K.epsilon(), None) + 1.)
    second_log = K.log(K.clip(y_true, K.epsilon(), None) + 1.)
    error = K.mean(K.square(first_log - second_log), axis=0)

    return(error)


def bce_vector(y_true, y_pred):

    error = K.mean(K.binary_crossentropy(y_true, y_pred), axis=0)

    return(error)


def predict_batch(model, batch_id, batch_size, test_files, input_size):

    """

    Takes in batch id, batch size, test paths & input_size to give predictions for predictions on one batch out of the full test files list.

    Input :

    batch_id = integer, location in test files = ( batch_id * batch_size ) onwards
    n = integer, batch_size
    test_files = list paths to ALL test files, constant * batch_size

    Output :

    Tensor of size (n,model.output.shape[-1])

    """

    predict_x = []
    predict_ids = []

    for file_path in test_files[batch_id * batch_size:(batch_id + 1) * batch_size]:

        galaxy_id = file_path.split('/')[-1].split('.')[0]
        galaxy_img = get_image(file_path, input_size)
        galaxy_img = rescale_image(galaxy_img)
        predict_x += [galaxy_img]
        predict_ids += [galaxy_id]

    predict_x = np.array(predict_x)
    predict_y = model.predict(predict_x)

    if len(predict_y.shape) == 4:

        predict_y = predict_y.squeeze(axis=1).squeeze(axis=1)

    return(predict_ids, predict_y)


def Dropout_custom(x, dropout_rate=0.5):

    x = Lambda(lambda x: K.dropout(x, level=dropout_rate))(x)

    return(x)


def conv_block(x, n_filter, kernel_size=(2,2), pool_size=(2,2), dropout=0.5, n_conv=2, regulizer_parameter=1e-5):

    x = BatchNormalization()(x)

    for i in range(n_conv):
        x = Conv2D(filters= n_filter,
                   kernel_size = kernel_size,
                   padding = 'same',
                   kernel_regularizer = l2(regulizer_parameter),
                   activity_regularizer = l2(regulizer_parameter),
                   bias_regularizer = l2(regulizer_parameter)
                  )(x)
    x = Activation('relu')(x)
    x = MaxPool2D(pool_size = pool_size)(x)
    x = Lambda(lambda x: K.dropout(x,level=dropout))(x)

    return(x)
