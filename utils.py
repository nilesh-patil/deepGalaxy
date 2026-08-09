# uncompyle6 version 2.12.0
# Python bytecode 2.7 (62211)
# Decompiled from: Python 3.6.2 |Anaconda custom (64-bit)| (default, Sep 30 2017, 18:42:57) 
# [GCC 7.2.0]
# Embedded file name: deepGalaxy/utils.py
# Compiled at: 2017-10-03 22:49:34
import keras.backend as K
from data import get_image, rescale_image

def rmse(y_true, y_pred):
    return K.sqrt(K.mean(K.square(y_pred - y_true), axis=-1))


def predict_batch(model, batch_id, batch_size, test_files, input_size):
    """
    Takes in batch_id, size & test paths to give predictions for predictions on one batch out of the full test files list.
    
    batch_id = integer, location in test files = ( batch_id * batch_size ) onwards
    n = integer, batch_size
    test_files = list paths to ALL test files, constant * batch_size
    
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
    return (
     predict_ids, predict_y)


def precision(y_true, y_pred):
    """Precision metric.
    
    Only computes a batch-wise average of precision.
    Computes the precision, a metric for multi-label classification of
    how many selected items are relevant.
    
    """
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
    precision = true_positives / (predicted_positives + K.epsilon())
    return precision


def recall(y_true, y_pred):
    """Recall metric.
    
    Only computes a batch-wise average of recall.
    Computes the recall, a metric for multi-label classification of
    how many relevant items are selected.
    
    """
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    recall = true_positives / (possible_positives + K.epsilon())
    return recall


def fbeta_score(y_true, y_pred, beta=1):
    """Computes the F score.
    
    The F score is the weighted harmonic mean of precision and recall.
    Here it is only computed as a batch-wise average, not globally.
    This is useful for multi-label classification, where input samples can be
    classified as sets of labels. By only using accuracy (precision) a model
    would achieve a perfect score by simply assigning every class to every
    input. In order to avoid this, a metric should penalize incorrect class
    assignments as well (recall). The F-beta score (ranged from 0.0 to 1.0)
    computes this, as a weighted mean of the proportion of correct class
    assignments vs. the proportion of incorrect class assignments.
    
    With beta = 1, this is equivalent to a F-measure. With beta < 1, assigning
    correct classes becomes more important, and with beta > 1 the metric is
    instead weighted towards penalizing incorrect class assignments.
    
    """
    if beta < 0:
        raise ValueError('The lowest choosable beta is zero (only precision).')
    if K.sum(K.round(K.clip(y_true, 0, 1))) == 0:
        return 0
    p = precision(y_true, y_pred)
    r = recall(y_true, y_pred)
    bb = beta ** 2
    fbeta_score = (1 + bb) * (p * r) / (bb * p + r + K.epsilon())
    return fbeta_score


def fmeasure(y_true, y_pred):
    """Computes the f-measure
    
    f-measure  is the harmonic mean of precision and recall.
    Here it is only computed as a batch-wise average, not globally.
    
    """
    return fbeta_score(y_true, y_pred, beta=1)
# okay decompiling utils.pyc
