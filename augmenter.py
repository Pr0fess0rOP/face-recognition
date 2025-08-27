import imgaug.augmenters as iaa
import cv2
import os
import glob
import face_recognition

images = []
images_path = glob.glob('Data\\known\\*.jpeg')

for img_path in images_path:
    img = cv2.imread(img_path)
    images.append(img)

augmentation = iaa.Sequential([
    iaa.Rotate((-30,30)),
    iaa.Fliplr(0.5),
    iaa.Flipud(0.5),
    iaa.Affine(translate_percent={"x": (-0.2,-0.2), "y": (-0.2,-0.2)},
               rotate=(-30,30),
               scale=(0.5, 1.5)
               ),
    iaa.Multiply((0.8, 1.2)),
    iaa.LinearContrast((0.6, 1.4)),
    iaa.Sometimes(0.5, 
                  iaa.GaussianBlur((0.0, 3.0))
                  )
    
])

train_path = 'Data/known' #training images path
augment_path = 'Data/augmented' #augmented images path
name_list = [] #collection of names
myList = os.listdir(train_path) #list full name of all image file

# test_path = 'Data\unknown' #test images path-
live_path = 'Data/live' #live images path

# make array of training images and corresponding person name
for person in myList:
    name_list.append(os.path.splitext(person)[0])

augmentation_counter = 0
for i in range(10):
    augmented_images = augmentation(images = images)
    counter = 0
    for img in augmented_images:
        cv2.imwrite(os.path.join(augment_path, f'{name_list[counter]}'+ '_' + f'{augmentation_counter}.jpeg'), img)
        counter += 1
    augmentation_counter += 1 