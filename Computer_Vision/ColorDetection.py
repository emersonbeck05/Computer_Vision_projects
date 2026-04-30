import sys
import cv2

# create the GOTURN tracker, checking for compatibility with different OpenCV versions
# makes sure that the code doesnt crash if a different version of
#GOTURN tracker is being used
def create_goturn_tracker():
    if hasattr(cv2, "legacy") and hasattr(cv2.legacy, "TrackerGOTURN_create"):
        return cv2.legacy.TrackerGOTURN_create()
    return cv2.TrackerGOTURN_create()

# draw a rectangle around the detected object and label it with the color name
def draw_detection_rectangle(frame, bbox, label=None, color=(255, 0, 0)):
    # unpack the bounding box coordinates and draw a rectangle on the frame
    x, y, width, height = [int(value) for value in bbox]
    #p1 is the top left corner
    p1 = (x, y)
    #p2 is the bottom right corner
    p2 = (x + width, y + height)
    #create the rectangle
    cv2.rectangle(frame, p1, p2, color, 2)
    # if a label is provided, put the label text above the rectangle
    if label:
        cv2.putText(
            frame,
            label,
            (x, max(25, y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
            cv2.LINE_AA,
        )

# find the bounding box with the largest area of a color 
# turns frame from BGR to HSV
#creates a mask for each color and finds contours in the mask
def find_color_bbox(frame, min_area=500):
    #change the color space from BGR to hue saturation value (HSV) for better color detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # set color ranges fro red blue and green in HSV color space, with lower and upper bounds for each color
    color_ranges = [
        ("red", [(0, 120, 70), (170, 120, 70)], [(10, 255, 255), (180, 255, 255)]),
        ("green", [(36, 25, 25)], [(70, 255, 255)]),
        ("blue", [(94, 80, 2)], [(126, 255, 255)]),
    ]
    
    
    best_match = None
    best_area = 0

    # loop through each color and its corresponding lower and upper bounds to create a mask for that color,
    #  find contours in the mask, and check if any contour has an area larger than the minimum area 
    # and the best area found so far. If a better match is found, update the best match and best area variables.
    for color_name, lowers, uppers in color_ranges:
        mask = None
        #
        for lower, upper in zip(lowers, uppers):
            color_mask = cv2.inRange(hsv, lower, upper)
            mask = color_mask if mask is None else cv2.bitwise_or(mask, color_mask)

        contours_result = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours_result[0] if len(contours_result) == 2 else contours_result[1]

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area or area <= best_area:
                continue
            x, y, width, height = cv2.boundingRect(contour)
            best_match = (color_name, (x, y, width, height))
            best_area = area

    return best_match

def color_detection():
    cam = 0
    if len(sys.argv) > 1:
        cam = int(sys.argv[1])

    #create a video stream and create window to display it
    stream = cv2.VideoCapture(cam)
    if not stream.isOpened():
        print("Unable to open video source")
        return

    windowName = "Webcam"
    cv2.namedWindow(windowName, cv2.WINDOW_NORMAL)

    tracker = None
    tracked_color = None
    tracker_bbox = None

    #user has to press ESC to stop the video stream
    while cv2.waitKey(1) != 27:
        # read a frame from the video stream and display it
        has_frame, frame = stream.read()
        # if an error occurs while reading the frame, print an error message and stop the video stream
        if not has_frame:
            print("Unable to capture video")
            break

        if tracker is None:
            detection = find_color_bbox(frame)
            if detection is not None:
                tracked_color, tracker_bbox = detection
                try:
                    tracker = create_goturn_tracker()
                    tracker.init(frame, tracker_bbox)
                except cv2.error as error:
                    print(f"Unable to initialize GOTURN tracker: {error}")
                    tracker = None
                    tracked_color = None
                    tracker_bbox = None
        else:
            ok, tracker_bbox = tracker.update(frame)
            if not ok:
                tracker = None
                tracked_color = None
                tracker_bbox = None
                cv2.putText(
                    frame,
                    "Tracker lost, searching...",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

        if tracker is not None and tracker_bbox is not None:
            draw_detection_rectangle(frame, tracker_bbox, f"{tracked_color} object", (255, 0, 0))

        cv2.putText(
            frame,
            "Press ESC to exit",
            (20, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow(windowName, frame)
    stream.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    color_detection()
