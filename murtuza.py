import cv2
import numpy as np
import os
import face_recognition
from datetime import datetime
import timeit

train_path = 'Data/known' #training images path
train_images = [] #collection of train images
name_list = [] #collection of names
myList = os.listdir(train_path) #list full name of all image file

# test_path = 'Data\unknown' #test images path-
live_path = 'Data/live' #live images path

# make array of training images and corresponding person name
for person in myList:
    train_img = cv2.imread(f'{train_path}/{person}')
    train_images.append(train_img)
    name_list.append(os.path.splitext(person)[0])

# timer code segment
def start_timer():
    start_time = datetime.now()
    t1 = start_time
    # t1 = datetime.strptime(start_time, "%H:%M:%S")
    return t1
def end_timer():
    end_time = datetime.now()
    t2 = end_time
    # t2 = datetime.strptime(end_time, "%H:%M:%S")
    return t2
def time_taken(t1, t2):
    delta = t2 - t1
    return delta.total_seconds()

# extract features of face from training images
def findEncodings(images):
    encodeList = []
    for image in images:
        image = cv2.cvtColor(image,cv2.COLOR_BGR2RGB) # convert to RGB
        encodings = face_recognition.face_encodings(image)[0] # get features
        encodeList.append(encodings)
    return encodeList #final list with features of all faces

# training the model or extracting features to form the train data
t1 = start_timer()
train_encodings = findEncodings(train_images) # Training feature list
print('Training Complete')
t2 = end_timer()
elapsed_time = time_taken(t1, t2)
print("Time taken for training: ", elapsed_time)

# mark time with face recognition
def markAttendance(name):
    
    with open('attendance.csv', 'r+') as f:#csv file storing person and time it was detected
        myDataList = f.readlines()
        # print(myDataList)
        nameList = []
        for line in myDataList:
            entry = line.split(',')
            nameList.append(entry[0])
        if name not in nameList:
            now = datetime.now()
            dateString = now.strftime('%H:%M:%S')
            f.writelines(f'\n{name},{dateString}')
            
# murtuza Code
cap = cv2.VideoCapture(0)
 
while True:
    success, img = cap.read()
    imgS = cv2.resize(img, (0,0), None, 0.25, 0.25)
    imgS = cv2.cvtColor(imgS, cv2.COLOR_BGR2RGB)
    test_faces_in_frame = face_recognition.face_locations(imgS)
    test_encodings_in_frame = face_recognition.face_encodings(imgS, test_faces_in_frame) 

    for encodeFace, faceLoc in zip(test_encodings_in_frame, test_faces_in_frame):
        matches = face_recognition.compare_faces(train_encodings, encodeFace)
        faceDistace = face_recognition.face_distance(train_encodings, encodeFace)
        # print(faceDistace)
        matchIndex = np.argmin(faceDistace)

        if matches[matchIndex]:
            name = name_list[matchIndex].upper()
            print(name)
            y1,x2,y2,x1 = faceLoc
            y1,x2,y2,x1 = y1*4,x2*4,y2*4,x1*4
            cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.rectangle(img, (x1,y2-35), (x2,y2), (0,255,0), cv2.FILLED)
            cv2.putText(img, name,(x1+6, y2-6), cv2.FONT_HERSHEY_COMPLEX, 1, (255,255,255), 2)
            markAttendance(name)

    cv2.imshow('Webcam', img)
    cv2.waitKey(1)
