import numpy as np
import cv2
from .data import custom_processing

def image_generator(input_paths, full_output, batch_size=25, output_dims=2,
                    img_channels=3, rotation_range=45,rescale=True,
                    input_size=(32, 32), spread=125,
                    crop=True, flip=True, rotate=True, col_all=None):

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
                                                              rescale=rescale,
                                                              rotate=rotate, 
                                                              col_all=col_all)
            batch_images.append(current_image)
            batch_labels.append(current_labels)

        batch_images = np.array(batch_images)
        
        if col_all is None:
            
            batch_labels = np.array(batch_labels)
            
            if output_dims == 4:
                
                batch_labels = np.expand_dims(np.expand_dims(batch_labels, 1), 1)
        else:
            batch_labels = [ 
                             np.expand_dims(np.expand_dims(np.array(np.array(batch_labels)[:,i].tolist()),1),1)
                             for i in range(len(col_all))
                           ]

        batch_x, batch_y = batch_images, batch_labels

        yield (batch_x, batch_y)

        
def image_generator_resolution(input_paths, full_output, 
                               batch_size=25, output_dims=2,
                               img_channels=3, rotation_range=45,
                               input_size=(32, 32), 
                               output_size=(200,200),
                               spread=125,
                               crop=True, flip=True, rotate=True, 
                               col_all=None):

    img_rows, img_cols = input_size

    while True:

        batch_files = np.random.choice(input_paths, batch_size, replace=False)
        batch_images = []
        batch_labels = []

        for current_file in batch_files:
            
            current_labels, current_labels = custom_processing(img_path=current_file,
                                                              img_size=output_size,
                                                              image_output=full_output,
                                                              rotation_range=rotation_range,
                                                              spread=spread,
                                                              flip=flip,
                                                              crop=crop,
                                                              rotate=rotate, 
                                                              col_all=col_all)
            
            current_image =  cv2.resize(src=current_image, dsize=input_size, interpolation=cv2.INTER_NEAREST)
            
            batch_images.append(current_image)
            batch_labels.append(current_labels)

        batch_images = np.array(batch_images)
        batch_labels = np.array(batch_labels)


        batch_x, batch_y = batch_images, batch_labels

        yield (batch_x, batch_y)
