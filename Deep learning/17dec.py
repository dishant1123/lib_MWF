"""
Input → Conv2D → Pooling → Flatten → Dense → Output 
input  shape  : 32 32 3   ----> height  weight RGB  

cov2d ----->32 (3,3) relu   ---->32filter filter size 3,3
To identify image patterns such as:
- Edges
- Corners
- Shapes
- Textures

what is  batch normalization   ?? 
what sparse_categorical_crossentropy ??
output  layer  -----> softmax 

"""
 
"""
step :1 load the data set  : though the tensor flow  ---->cifar10.load_data()
step :2 normalize the data : 
step :3 display sample image  ----->class_name , for loop  
step :4 buid cnn using Sequential 
step :5 print  summary ,compile ,fit ,evaluate  
step :6 graph for training and validation  accuracy  
step :7 predict
step :8 display the prediction  probabilities 

"""
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input, 
    Conv2D, 
    MaxPooling2D,
    Flatten, 
    Dense, 
    Dropout, 
    BatchNormalization
) 
"""
model = sequential()
model.add(Conv2D(32, (3,3), activation='relu', input_shape=(32,32,3)))
batch_normalization()
model.add(MaxPooling2D((2,2)))
model.add(Conv2D(64, (3,3), activation='relu'))
batch_normalization()
model.add(MaxPooling2D((2,2)))

model.add(Flatten())
model.add(Dense(64, activation='relu'))
model.add(Dropout(0.5))
model.add(Dense(10, activation='softmax'))


model.summary () 

model.compile(optimizer='adam', 
            loss='sparse_categorical_crossentropy', 
            metrics=['accuracy'])

model.fit(X_train, 
        y_train, 
        epochs=100,
        validation_data=0.2)

model.evaluate(X_test, y_test)

model.predict(X_test)
"""

