# uncompyle6 version 2.12.0
# Python bytecode 2.7 (62211)
# Decompiled from: Python 3.6.2 |Anaconda custom (64-bit)| (default, Sep 30 2017, 18:42:57)
# [GCC 7.2.0]
# Embedded file name: deepGalaxy/data.py
# Compiled at: 2017-10-01 00:52:42
import cv2
import numpy as np
from gc import collect
import keras.backend as K
from keras.preprocessing.image import random_rotation, flip_axis

def get_image(image_path=None, image_size=(64, 64), spread=125, crop=True):
    """

    Get image as a numpy array of shape ( rows x columns x channels )

    Input : List of iamge paths
    Output : Numpy array


    """
    img = cv2.imread(image_path)
    if crop:
        center = 220
        lower = center - spread
        higher = center + spread
        img = img[lower:higher, lower:higher, :]
    img = cv2.resize(src=img, dsize=image_size, interpolation=cv2.INTER_NEAREST)
    return img


def get_labels(image_path, image_output):
    """

    Get labels as a numpy array of shape ( observations x classes )

    Input : File name of image
    Output : Numpy array of shape = len(num_classes)

    """
    image_id = image_path.split('/')[-1].split('.')[0]
    image_number = np.int64(image_id)
    image_labels = image_output.loc[image_number].values
    return image_labels


def rescale_image(img):
    img = img * 1.0
    img[(:, :, 0)] -= 15.284255
    img[(:, :, 1)] -= 23.914169
    img[(:, :, 2)] -= 29.20753
    img[(:, :, 0)] *= 1.0 / 19.124012
    img[(:, :, 1)] *= 1.0 / 30.325302
    img[(:, :, 2)] *= 1.0 / 35.594052
    return img


def custom_processing(img_path, img_size, image_output, rotation_range=45, spread=125, flip=True, crop=True, rotate=True):
    """

    Define a custom function to read & preprocess an image.

    img_path = path of image
    img_size = expected output size

    """
    img_x = get_image(image_path=img_path, image_size=img_size, spread=spread, crop=crop)
    img_y = get_labels(img_path, image_output)
    axis = np.random.choice([1, 2])
    if flip:
        img_x = flip_axis(img_x, axis)
    if rotate:
        img_x = random_rotation(x=img_x, rg=rotation_range, channel_axis=2)
    img_x = rescale_image(img_x)
    return ( img_x, img_y )
