#cnn :
# STEP 2: LOAD IMAGE DATASET : USING TF.KERAS.UTILS.IMAGE_DATASET_FROM_DIRECTORY() ----> PATH ,IMAGE SIZE , COLOR MODE , BATCH SIZE , SHUFFLE  -----> print  the class_names
# STEP 3: CONVERT DATASET INTO NUMPY ARRAYS ----> using for  image  and  label 
# STEP 4: DISPLAY SAMPLE IMAGES 
# STEP 5: SELECT ONE IMAGE
# STEP 6: CREATE FILTERS / KERNELS
# STEP 7: CREATE CONVOLUTION FUNCTION :using this   : from scipy.signal import convolve2d
# STEP 8: VISUALIZE FEATURE MAPS
# STEP 9: APPLY RELU ACTIVATION
# STEP 10: APPLY STRIDE
# STEP 11: APPLY PADDING
# STEP 12: MANUAL CONVOLUTION EXAMPLE

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import convolve2d

#read data :
path = "session19_image_dataset" 

# step2: load image dataset : 

dataset =tf.keras.utils.image_dataset_from_directory(path,
                                                     image_size=(64,64), 
                                                     batch_size=100, 
                                                     shuffle=False, 
                                                     color_mode="grayscale")

#step 3 : dataset  convert numpy  :
images =[] 
labels =[]  

for  x,y  in dataset :
    images.append(x.numpy()) 
    labels.append(y.numpy())

images = np.concatenate(images)
labels = np.concatenate(labels)
print("total images : ",len(images))
print("image shape :",images.shape)  # image shape : (100, 64, 64, 1) -----> 100 image , 64*64 pixel , 1 channel
print("total shape : ",labels.shape)

# step :4  display sample images : 

"""
plt.figure(figsize=(12,5))
for i in range(10):
    plt.subplot(2,5,i+1)
    plt.imshow(images[i].squeeze(),cmap="gray")  #  remove dimensions (axes) of size 1 from an array,----> [[[1,2,3,4,5]]] -----> [1,2,3,4,5]
    plt.title("digit" + str(labels[i]))
    plt.axis("off")
plt.tight_layout()
plt.show()
"""
# step : 5 select one  image 
index =0
image =images[index].squeeze() 

"""
print("image shape : ",image.shape) # image shape : (64, 64)
print("actual digit :",labels[index])

plt.figure(figsize=(5,5))
plt.imshow(image,cmap="gray")

plt.title("original image")
plt.axis("off")
plt.show() 
"""
# step :6 create filter / kernel 
vertical_filter = np.array([
    [1,0,-1],
    [1,0,-1],
    [1,0,-1]
])

horizontal_filter = np.array([
    [1,1,1],
    [0,0,0],
    [-1,-1,-1]
])

blur_filter = np.array([
    [1,1,1],
    [1,1,1],
    [1,1,1]
])/9 

# create convolution function  : 

vertical_output = convolve2d(image,
                             vertical_filter,
                             mode="valid")
horizontal_output = convolve2d(image,
                               horizontal_filter,
                               mode="valid")
blur_output = convolve2d(image,
                         blur_filter,
                         mode="valid")

print("veritcal  image  output   shape : ",vertical_output.shape)
print("horizontal  image  output   shape  : ",horizontal_output.shape)
print("blur  image  output   shape  : ",blur_output.shape)

# step : 7 graph for feature map  

plt.figure(figsize=(10,10))
plt.subplot(2,2,1)
plt.imshow(image,cmap="gray")
plt.title("original  image")
plt.axis("off")

plt.subplot(2,2,2)
plt.imshow(vertical_output,cmap="gray")
plt.title("vertical feature map")
plt.axis("off")

plt.subplot(2,2,3)
plt.imshow(horizontal_output,cmap="gray")
plt.title("horizontal feature map")
plt.axis("off")

plt.subplot(2,2,4)
plt.imshow(blur_output,cmap="gray")
plt.title("blur feature map")
plt.axis("off")
plt.tight_layout()
plt.show()

# apply relu  : max(0,z)

vertical_relu =np.maximum(0,vertical_output)
horizontal_relu = np.maximum(0,horizontal_output)
blur_relu = np.maximum(0,blur_output)

plt.figure(figsize=(10,10))

plt.subplot(2,2,1)
plt.imshow(image,cmap="gray")
plt.title("original  image")
plt.axis("off")

plt.subplot(2,2,2)
plt.imshow(vertical_relu,cmap="gray")
plt.title("vertical relu feature map")
plt.axis("off")

plt.subplot(2,2,3)
plt.imshow(horizontal_relu,cmap="gray")
plt.title("horizontal relu feature map")
plt.axis("off")

plt.subplot(2,2,4)
plt.imshow(blur_relu,cmap="gray")
plt.title("blur relu feature map")
plt.axis("off")
plt.tight_layout()
plt.show() 

# apply stride :

def convolution_stride(image,kernel,stride=1):
    output = convolve2d(
        image, 
        kernel,
        mode ='valid'
    )
    
    output = output[::stride,::stride] 
    return output

stride_1 = convolution_stride(image,
                              vertical_filter,
                              stride=1)
stride_2 = convolution_stride(image,
                              vertical_filter,
                              stride=2)

stride_3 = convolution_stride(image,
                              vertical_filter,
                              stride=3)

# plt.figure(figsize=(10,10))

# plt.subplot(2,2,1)
# plt.imshow(image,cmap="gray")
# plt.title("original  image")
# plt.axis("off")

# plt.subplot(2,2,2)
# plt.imshow(stride_1,cmap="gray")
# plt.title("stride 1") 

# apply padding  : 

valid_output = convolve2d(
    image,
    vertical_filter,
    mode='valid'
)

def convoultion_padding(image,
                        kernel):
    
    kh,kw = kernel.shape 
    
    pad_h =kh//2 
    pad_w = kw//2
    
    padded_image = np.pad(image,
                          ((pad_h,pad_h),(pad_w,pad_w)),
                          mode='constant',
                          constant_values=0)

    output =convolve2d(
        padded_image,
        kernel,
        mode='valid'
    )
    return padded_image
    
same_output = convoultion_padding(image,
                                vertical_filter)

print("original image shape : ",image.shape)
print("valid output shape : ",valid_output.shape)
print("same output shape : ",same_output.shape) 

# graph : 

# manual convolution :  
"""
apply on picture  : 
"""

# Input Matrix
input_matrix = np.array([
    [1, 2, 3, 4],
    [5, 6, 7, 8],
    [9, 10, 11, 12],
    [13, 14, 15, 16]
])
# Kernel / Filter
kernel = np.array([
    [1, 0],
    [0, -1]
])

print("Input Matrix:")
print(input_matrix)

print("\nKernel:")
print(kernel)

# Manual convolution using sliding window

def manual_convolution(input_matrix, kernel, stride=1):

    input_h, input_w = input_matrix.shape

    kernel_h, kernel_w = kernel.shape

    output_h = (input_h - kernel_h) // stride + 1

    output_w = (input_w - kernel_w) // stride + 1

    output = np.zeros((output_h, output_w))

    for i in range(0, output_h):

        for j in range(0, output_w):

            start_i = i * stride
            start_j = j * stride

            region = input_matrix[
                start_i:start_i+kernel_h,
                start_j:start_j+kernel_w
            ]

            output[i, j] = np.sum(region * kernel)

    return output


manual_output = manual_convolution(
    input_matrix,
    kernel,
    stride=1
)

print("\nManual Convolution Output:")
print(manual_output)

# Compare with SciPy

scipy_output = convolve2d(
    input_matrix,
    kernel,
    mode="valid"
)

print("\nSciPy Convolution Output:")
print(scipy_output)

# STEP 13: VISUALIZE MANUAL CONVOLUTION

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(input_matrix, cmap="gray")
plt.title("Input Matrix")
plt.colorbar()

plt.subplot(1, 3, 2)
plt.imshow(kernel, cmap="gray")
plt.title("Kernel")
plt.colorbar()

plt.subplot(1, 3, 3)
plt.imshow(manual_output, cmap="gray")
plt.title("Convolution Output")
plt.colorbar()

plt.tight_layout()
plt.show()

print("\nCNN SESSION 19 COMPLETED!")


"""
model =squential() 
        input  
        conv2d  -----> filter ,kernal_shape ,stride ,padding ,activation    

"""
