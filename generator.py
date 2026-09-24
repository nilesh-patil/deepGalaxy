import numpy as np
import cv2
from .data import custom_processing, split_output

def image_generator(input_paths, full_output, batch_size=25, output_dims=2,
                    img_channels=3, rotation_range=45,
                    input_size=(32, 32), spread=125, 
                    crop=True, flip=True, 
                    shift=False, rotation=True,
                    multi_output=False, column_structure=None,
                    equalize_hist=False):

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
        

        if output_dims == 4:
            batch_labels = np.expand_dims(np.expand_dims(batch_labels, 1), 1)

        batch_x, batch_y = batch_images, batch_labels
        
        if multi_output:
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
                                 
            batch_y = batch_output
                            
        yield (batch_x, batch_y)
