
# hyperparameter turning  and  model  improvement :
# using  load_breast_cancer() : from  sklearn 

"""
1.load the dataset 
2.feature selection   
3.split the data  
4.scale  
5.create  the basic  model  
6.compile  , fit , evaluate 
7.compare the  different configuration  
    a. check the  different  batch size  
    b. epoch 
    c. optimizer : sgd ,rmsprop,adam 
    d. LR 
    e. weight_intialization  : he_normal,glorot_uniform 
        kernel_intializer 
8.automated hyperparameter tuning : using  function  
9.create turner  : using kt.randomsearch() 
10.fit the  turner : turner.search() 
11. print  the best_model  : turner.get_best_model() ,turner.get_best_hyperparameters()
12.evaluate 
13.plot 

"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import tensorflow as tf
import keras_tuner as kt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam, SGD, RMSprop
 
# load  the  dataset : 
data = load_breast_cancer()  #  -----> target :  maligint  ----> 0 ,1 

# feature selection  : 

X = data.data
y = data.target

# split the data :
X_train, X_test, y_train, y_test = train_test_split(X,
                                                    y,
                                                    test_size=0.2, 
                                                    random_state=42,
                                                    stratify=y)

# scale the data : 
scale = StandardScaler()
X_train = scale.fit_transform(X_train)
X_test = scale.transform(X_test)

#build the model  : 
model = Sequential()
model.add(Dense(32, 
                activation='relu',
                # kernel_initializer='he_normal',
                input_shape=(30,)))
model.add(Dense(16, activation='relu'))
model.add(Dense(1, activation='sigmoid'))

# compile the model :
model.compile(optimizer='adam',  # sgd , rmsprop 
              loss='binary_crossentropy',  # categorical_crossentropy
              metrics=['accuracy'])

# fit the model :
history = model.fit(X_train,
                    y_train,
                    validation_split=0.3,
                    epochs=50,
                    batch_size=32,
                    verbose=1)

# loss , accuracy  :
loss, accuracy = model.evaluate(X_test, 
                                y_test, 
                                verbose=0)
print("Test loss:", loss)
print("Test accuracy:", accuracy) 

# hyperparameter tuning  :

"""configurations =[
    (32,1),
    (64,2),
    (128,3)
]
result =[]
for i,j in configurations:
    model = Sequential()
    
    model.add(Dense(i,    #  32
                    activation='relu', 
                    input_shape=(30,)))    
    
    for k in range(j-1):   # 
        model.add(Dense(i//2,  # 32      //2 =16 
                        activation='relu'))
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(optimizer='adam',  # sgd , rmsprop
                #   leraning_rate=0.001,  # 0.01 ,0.1
                  loss='binary_crossentropy',  # categorical_crossentropy
                    metrics=['accuracy'])
    model.fit(X_train,
              y_train,
              validation_split=0.3,
              epochs=50,
              batch_size=32,
              verbose=1)

    loss, accuracy = model.evaluate(X_test, 
                                    y_test, 
                                    verbose=0)
    print("Test loss:", loss)
    print("Test accuracy:", accuracy)
    
    result.append((i,
                   j,
                   loss,
                   accuracy))
print(result)
"""
#epoch : 
# epoch = [50,100,150]

#optimizer :
# optimizer = ['adam','sgd','rmsprop'] 

# learning rate :
# learning_rate = [0.001,0.01,0.1]

# weight initialization :
# weight_initialization = ['he_normal','glorot_uniform']


# function :
def choice(hp):
    nerons = hp.Choice('neurons', [32, 64, 128])

    model = Sequential()
    model.add(Dense(nerons, 
                    activation='relu',
                    kernel_initializer=['he_normal', 'glorot_uniform'],
                    input_shape=(30,)))    
    model.add(Dense(hp.choice('hidden_layers', [16, 32, 64]), 
                    activation='relu'))
    
    learning_rate = hp.Choice('learning_rate', [0.001, 0.01, 0.1])
    model.add(Dense(1, activation='sigmoid'))
    
    model.compile(optimizer=Adam(learning_rate=learning_rate),
                  loss='binary_crossentropy',
                  metrics=['accuracy']) 
    return model 

# function call :
model_tuner = kt.RandomSearch(
    choice,
    objective='val_accuracy',
    max_trials=5,
    executions_per_trial=3,
    directory='my_dir',
    project_name='breast_cancer_tuning')

# fit the tuner :
model_tuner.search(X_train, 
                   y_train, 
                   epochs=50, 
                   validation_split=0.3)
# best model :
best_model = model_tuner.get_best_models(num_models=1)[0]
print(best_model.summary())

# best hyperparameters :
best_hyperparameters = model_tuner.get_best_hyperparameters(num_trials=1)[0]
print("best hyperparameters : ",best_hyperparameters.values)

# loss , accuracy  :
loss, accuracy = best_model.evaluate(X_test, 
                                      y_test, 
                                      verbose=0)

# graph  : accu vs val_accu 
