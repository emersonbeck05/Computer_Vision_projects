import os
import sys
import cv2

## This function only uses openCV to pull video from the webcam and displays it in a window
    # no tracking and no mediapipe involved 
def pull_from_webcam():
    cam = 0
    if len(sys.argv) > 1:
        cam = int(sys.argv[1])

    #create a video stream and create window to display it
    stream = cv2.VideoCapture(cam)
    windowName = "Webcam"
    cv2.namedWindow(windowName, cv2.WINDOW_NORMAL)
    #user has to press ESC to stop the video stream
    while cv2.waitKey(1) != 27:
        # read a frame from the video stream and display it
        has_Frame, frame = stream.read()
        # if an error occurs while reading the frame, print an error message and stop the video stream
        if not has_Frame:
            print("Unable to capture video")
            break
        # display the frame in the window
        cv2.imshow(windowName, frame)
    stream.release()
    cv2.destroyAllWindows()