import cv2
import pandas as pd
from datetime import datetime

recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read('trainer/trainer.yml')

faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

names = ['None','Lakshman']

cam = cv2.VideoCapture(0)

attendance = []

while True:

    ret, img = cam.read()

    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)

    faces = faceCascade.detectMultiScale(gray,1.2,5)

    for(x,y,w,h) in faces:

        cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)

        id, confidence = recognizer.predict(gray[y:y+h,x:x+w])

        if confidence < 70:

            name = names[id]

            time = datetime.now().strftime('%H:%M:%S')

            attendance.append([name,time])

            cv2.putText(img,name,(x+5,y-5),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)

    cv2.imshow('Attendance System',img)

    if cv2.waitKey(1) == 27:
        break

cam.release()
cv2.destroyAllWindows()

df = pd.DataFrame(attendance, columns=['Name','Time'])

df.to_csv("attendance/attendance.csv",index=False)

print("Attendance Saved")