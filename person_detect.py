import cv2
from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open laptop camera
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to access camera")
        break

    # Detect objects in the frame
    results = model(frame)

    # Process detections
    for result in results:
        for box in result.boxes:

            # YOLO class ID
            class_id = int(box.cls[0])

            # COCO class 0 = person
            if class_id == 0:

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Draw green box around person
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Person",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

    # Display result
    cv2.imshow("Kitchen Detect - Person Detection", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()