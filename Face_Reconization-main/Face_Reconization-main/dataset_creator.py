import cv2

cam = cv2.VideoCapture(0)

detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

face_id = input("Enter ID: ")
name = input("Enter Name: ")

count = 0

while True:

    ret, img = cam.read()

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    faces = detector.detectMultiScale(gray, 1.3, 5)

    for (x,y,w,h) in faces:

        cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)

        count += 1

        cv2.imwrite(f"dataset/User.{face_id}.{count}.jpg", gray[y:y+h,x:x+w])

        cv2.imshow("Face Capture", img)

    if cv2.waitKey(100) & 0xff == 17:
        break
    elif count >= 20:
        break

print("Images Captured")

cam.release()
cv2.destroyAllWindows()