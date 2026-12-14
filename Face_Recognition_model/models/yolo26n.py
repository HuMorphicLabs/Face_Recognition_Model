import cv2
from ultralytics import YOLO

# Load YOLO26
model = YOLO("yolo26n.pt")

# Open camera
cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()

    if not success:
        print("Could not access the camera.")
        break

    # Run YOLO on the current camera frame
    results = model(frame)

    # Draw boxes and labels
    annotated_frame = results[0].plot()

    # Show result
    cv2.imshow("XerXes AI - Real Time Vision", annotated_frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()