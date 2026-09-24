import numpy as np
from gc import collect
import keras.backend as K
from keras.preprocessing.image import random_shift

from skimage.io import imread
from skimage.transform import resize, rotate
from skimage.exposure import equalize_adapthist

def get_image(image_path=None, image_size=(128, 128), spread=125, crop=True):

    """

    Get image as a numpy array of shape ( rows x columns x channels )

    Input : List of iamge paths
    Output : Numpy array

    """

    img = imread(image_path)

    if crop:
        center = img.shape[0]//2
        lower = center - spread
        higher = center + spread
        img = img[lower:higher, lower:higher, :]

    img = resize(img, image_size)
    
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

def split_output(batch_y,column_structure):
    
    begin = 0
    batch_output = []

    for i in range(1,12):
        if i<10:
            question = 't0'+str(i)
        else:
            question = 't'+str(i)

        answers = column_structure[question]
        output_len = len(answers)
        end = begin+output_len

        batch_output += [batch_y[...,begin:end]]
        begin += output_len

    return(batch_output)

def custom_processing(img_path, img_size, image_output,
                      rotation_range=45, spread=125,
                      flip=True, shift=False,
                      crop=True, rotation=True,
                      equalize_hist=False):

    """

    Define a custom function to read & preprocess an image.

    img_path = path of image
    img_size = expected output size

    """
    
    img_x = get_image(image_path  = img_path, 
                      image_size  = img_size, 
                      spread      = spread, 
                      crop=crop)
    img_y = get_labels(image_path   = img_path, 
                       image_output = image_output)

    if equalize_hist:
        img_x = equalize_adapthist(img_x)
    else:
        img_x = img_x*1.0/255

    if flip:
        state = np.random.randint(0,4)
        if state==1:
            img_x = np.fliplr(img_x)
        elif state==2:
            img_x = np.flipud(img_x)
        elif state==3:
            img_x = np.fliplr(img_x)
            img_x = np.flipud(img_x)

    if rotation:
        rot_angle = np.random.randint(0, rotation_range)
        img_x = rotate(img_x, rot_angle, mode='reflect')

    if shift:
        img_x = random_shift(x = img_x, wrg=0.1, hrg=0.1,
                             channel_axis=2, row_axis=0,
                             col_axis=1, fill_mode='nearest')

    output = img_x,img_y

    return(output)
