"""
step 1  same as CNN_cifar data set  
step 2  resize the image  VGG16 requires 224 × 224 images instead of 32 × 32.
step 3  Create training, validation and testing datasets
step 4  Apply preprocessing and batching
step 5  VGG 16 model 
step 6  Freeze VGG16 layers 
step 7  Build model using Sequential 
step 8  summary complie fit  
step 9  Fine-Tuning VGG16 after that  again  complie model 


60000  -----> 50000  ------> 45  train  5  validation  5  test
              10000 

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
    BatchNormalization,
    GlobalAveragePooling2D,
)
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input


(X_train,y_train),(X_test,y_test) = tf.keras.datasets.cifar10.load_data()

print(X_train.shape,X_test.shape)
print(y_train.shape,y_test.shape) 

class_names = ['airplane',
               'automobile','bird','cat','deer','dog','frog','horse','ship','truck']

# step  :2 prepare images for VGG16 
def preprocess_image(image,label): 
  image =tf.cast(image, tf.float32) 
  image=tf.image.resize(image,(224,224)) 
  image = preprocess_input(image)
  return image,label 

#  step 3  Create training, validation and testing datasets 

train_ds = tf.data.Dataset.from_tensor_slices((X_train[:45000],y_train[:45000]))
val_ds = tf.data.Dataset.from_tensor_slices((X_train[45000:],y_train[45000:]))
test_ds = tf.data.Dataset.from_tensor_slices((X_test,y_test))

# step 4  Apply preprocessing and batching : 

train_ds = train_ds.map(preprocess_image).batch(32).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.map(preprocess_image).batch(32).prefetch(tf.data.AUTOTUNE)
test_ds = test_ds.map(preprocess_image).batch(32).prefetch(tf.data.AUTOTUNE) 

# step 5  VGG 16 model  

base_model = VGG16(weights="imagenet", 
                   include_top=False, 
                   input_shape=(224, 224, 3)) 

#freeze VGG16  layer  : 
base_model.trainable =False

# step :6 build model using  Seq : 

model = Sequential([
    Input(shape=(224,224,3)),
    base_model,
    GlobalAveragePooling2D(),
    Dense(128,activation="relu"),
    Dropout(0.5),
    Dense(10,activation="softmax")
])

# step :7 
model.summary() 

# step :8 complie  : 
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
from re import VERBOSE
# train model fit : 

history = model.fit(train_ds,
                    validation_data=val_ds,
                    epochs=5,
                    verbose=1)

# fine tuning vgg16 : 

base_model.trainable =True  
for i in base_model.layers[ : -4] :    #  last  exclude  
    i.trainable =False 

# model complie : 
model.complie(
    optimizer=tf.keras.optimizers.Adam(learning_rate = 0.0001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
) 

# history : 
hostory_fine = model.fit(train_ds,
                        validation_data=val_ds,
                        epochs=3,
                        verbose=1)
# evaluation  : 
loss ,accuracy = model.evaluate(test_ds,verbose =0)
print(f"loss : {loss} , accuracy : {accuracy}")  

# graph  : acc vs  validation   2. loss graph   

# predict  new image  : 
