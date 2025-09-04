#!/usr/bin/python3

import cv2
from picamera2 import Picamera2

# Load Haar cascade classifiers for face and eyes
face_detector = cv2.CascadeClassifier("/home/raspberrypi/haar_cascade_files/haarcascade_frontalface_alt.xml")
leye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_lefteye_2splits.xml')
reye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_righteye_2splits.xml')

cv2.startWindowThread()

picam2 = Picamera2()
picam2.configure(picam2.create_preview_configuration(main={"format": 'XRGB8888', "size": (100, 100)}))
picam2.start()

while True:
    im = picam2.capture_array()

    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 0), 2)
        roi_gray = gray[y:y + h, x:x + w]
        roi_color = im[y:y + h, x:x + w]

        # Detect left eye
        left_eye = leye_cascade.detectMultiScale(roi_gray)
        for (ex, ey, ew, eh) in left_eye:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)

        # Detect right eye
        right_eye = reye_cascade.detectMultiScale(roi_gray)
        for (ex, ey, ew, eh) in right_eye:
            cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)

    cv2.imshow("Camera", im)
    cv2.waitKey(1)
