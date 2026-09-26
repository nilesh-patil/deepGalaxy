import numpy as np
import cv2
from .data import custom_processing

def image_generator(input_paths, 
                    full_output, 
                    batch_size=25,
                    img_channels=3, 
                    rotation_range=45,
                    input_size=(32, 32), 
                    spread=125, 
                    crop=True, flip=True, 
                    shift=False, rotation=True,
                    multi_output=False,
                    column_structure = [3, 2, 2, 2, 4, 2, 3, 7, 3, 3, 6],
                    equalize_hist=True):

    img_rows, img_cols = input_size

    while True:

        batch_files = np.random.choice(input_paths, batch_size, replace=True)
        batch_images = []
        batch_labels = []

        for current_file in batch_files:

            current_image, current_labels = custom_processing(img_path=current_file,
                                                              img_size=input_size,
                                                              image_output=full_output,
                                                              rotation_range=rotation_range,
                                                              spread=spread,
                                                              flip=flip,
                                                              crop=crop,
                                                              shift = shift,
                                                              equalize_hist=equalize_hist,
                                                              rotation=rotation)
            batch_images.append(current_image)
            batch_labels.append(current_labels)

        batch_images = np.array(batch_images)
        batch_labels = np.array(batch_labels)
        

        batch_labels = np.expand_dims(np.expand_dims(batch_labels, 1), 1)

        batch_x, batch_y = batch_images, batch_labels
        
        if multi_output:
            batch_output = []
            
            for question in range(1, 12):

                begin = np.int64(sum(column_structure[:question-1]))
                end = np.int64(sum(column_structure[:question]))
                
                batch_output += [batch_y[...,begin:end]]
                                 
            batch_y = batch_output
        
        yield (batch_x, batch_y)