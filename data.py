import cv2
import numpy as np
from gc import collect
import keras.backend as K
from keras.preprocessing.image import random_rotation, flip_axis, random_shift

def get_image(image_path=None, image_size=(128, 128), spread=125, crop=True):

    """

    Get image as a numpy array of shape ( rows x columns x channels )

    Input : List of iamge paths
    Output : Numpy array

    """

    img = cv2.imread(image_path)

    if crop:
        center = img.shape[0]//2
        lower = center - spread
        higher = center + spread
        img = img[lower:higher, lower:higher, :]

    img = cv2.resize(src=img, dsize=image_size, interpolation=cv2.INTER_NEAREST)

    return(img)


def get_labels(image_path, image_output):

    """

    Get labels as a numpy array of shape ( observations x classes )

    Input : File name of image
    Output : Numpy array of shape = len(num_classes)

    """

    image_id = image_path.split('/')[-1].split('.')[0]
    image_number = np.int64(image_id)
    image_labels = image_output.loc[image_number].values

    return(image_labels)


def get_labelsDistinct(image_path, image_output, col_all):

    """

    Get labels as a numpy array of shape ( observations x classes )

    Input : File name of image
    Output : Numpy array of shape = len(num_classes)

    """

    image_id = image_path.split('/')[-1].split('.')[0]
    image_number = np.int64(image_id)
    image_labels = [image_output.loc[image_number,columns].values for columns in col_all]

    return(image_labels)


def rescale_image(img,range=True):

    if range:
        img_out = img * 1.0/255

    else:
        img[:, :, 0] -= 15.284255
        img[:, :, 1] -= 23.914169
        img[:, :, 2] -= 29.20753

        img[:, :, 0] *= 1.0 / 19.124012
        img[:, :, 1] *= 1.0 / 30.325302
        img[:, :, 2] *= 1.0 / 35.594052

    return(img_out)

def get_redshift(file_name, data_all):

    object_id = file_name.split('/')[-1].split('.')[0]
    redshift = data_all.loc[data_all.dr7objid==np.int64(object_id),'redshift'].values[0]

    return(redshift)

def invscale_image(img):

    img = img * 1.0

    img[:, :, 0] *= 19.124012
    img[:, :, 1] *= 30.325302
    img[:, :, 2] *= 35.594052

    img[:, :, 0] += 15.284255
    img[:, :, 1] += 23.914169
    img[:, :, 2] += 29.20753

    return(img)

def custom_processing(img_path, img_size, image_output,
                      rotation_range=45, spread=125, flip=True,
                      crop=True, rotate=True, col_all=None):

    """

    Define a custom function to read & preprocess an image.

    img_path = path of image
    img_size = expected output size

    """

    img_x = get_image(image_path=img_path, image_size=img_size, spread=spread, crop=crop)

    if col_all is None:
        img_y = get_labels(img_path, image_output)
    else:
        img_y = get_labelsDistinct(img_path, image_output, col_all)

    axis = np.random.choice([1, 2])

    img_x = rescale_image(img_x)

    if flip:
        img_x = flip_axis(img_x, axis)

    if rotate:
        img_x = random_rotation(x=img_x, rg=rotation_range, channel_axis=2)

    img_x = random_shift(x = img_x, wrg=0.1, hrg=0.1,
                         channel_axis=2, row_axis=0, col_axis=1,
                         fill_mode='nearest')

    output = img_x,img_y

    return(output)
