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

(X_train,y_train),(X_test,y_test) = tf.keras.datasets.cifar10.load_data()

print(X_train.shape,X_test.shape)
print(y_train.shape,y_test.shape)

# normalize  the data : 
X_train = X_train/255.0
X_test = X_test/255.0

# display sample image
class_names = ['airplane',
               'automobile','bird','cat','deer','dog','frog','horse','ship','truck']

for i in range(5):
    plt.subplot(2,5,i+1)
    plt.grid(False)
    plt.imshow(X_train[i],
               cmap=plt.cm.binary)
    plt.xlabel(class_names[y_train[i][0]])

#build  CNN : 

model = Sequential([
    Input(shape=(32,32,3)), 
    Conv2D(32,(3,3),padding='same',activation='relu'),
    BatchNormalization() ,
    MaxPooling2D((2,2)),
    
    Conv2D(64,(3,3),padding='same',activation='relu'),
    BatchNormalization(),
    MaxPooling2D((2,2)),
        
    Flatten(),
    Dense(128,activation='relu'),
    Dropout(0.5),
    Dense(10,activation='softmax')
])

model.summary()

# model cimplie : 
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# model fit :
history = model.fit(X_train,
                    y_train,
                    epochs=10,
                    validation_data=0.2
)

# evaluate model : 
loss ,accuracy = model.evaluate(X_test,
                                y_test,
                                verbose=0)

# validation accuracy  and train  acc graph  : 
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('epoch')
plt.legend(['train','val'],loc='upper left')
plt.show()

# loss graph : 
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch') 

# new image predict : 
prediction = model.predict(X_test[0 :1])
predicted_class = np.argmax(prediction) 
actual_class = y_test[0][0]
print("predicted class",class_names[predicted_class])
print("actual class",class_names[actual_class])
plt.imshow(X_test[0])
plt.axis('off')
plt.show()

# dispaly  prediction  probabilties : 
for i  in range(10) : 
    print(class_names[i],":",round(prediction[0][i] * 100,2),"%")

