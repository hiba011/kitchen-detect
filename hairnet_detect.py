import cv2
from ultralytics import YOLO

# Person detection model
person_model = YOLO("yolov8n.pt")

# Trained hairnet model
hairnet_model = YOLO("best.pt")

# Open camera
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        print("Failed to access camera")
        break

    # Detect persons
    person_results = person_model(frame)

    for result in person_results:

        for box in result.boxes:

            # Check if detected object is a person
            class_id = int(box.cls[0])

            if class_id != 0:
                continue

            # Person coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Person height
            person_height = y2 - y1

            # Take upper 30% as head region
            head_y2 = y1 + int(person_height * 0.30)

            # Make sure coordinates stay inside frame
            head_y2 = min(head_y2, frame.shape[0])

            # Crop head
            head = frame[y1:head_y2, x1:x2]

            # Don't process empty crops
            if head.size == 0:
                continue

            # Detect hairnet ONLY inside head region
            hairnet_results = hairnet_model(head)

            hairnet_detected = False

            for hairnet_result in hairnet_results:

                for hairnet_box in hairnet_result.boxes:

                    confidence = float(hairnet_box.conf[0])

                    # Confidence threshold
                    if confidence < 0.50:
                        continue

                    class_id = int(hairnet_box.cls[0])
                    class_name = hairnet_model.names[class_id].lower()

                    if "hairnet" in class_name:
                        hairnet_detected = True

            # Green = hairnet
            # Red = no hairnet
            if hairnet_detected:
                color = (0, 255, 0)
                label = "Hairnet"
            else:
                color = (0, 0, 255)
                label = "No Hairnet"

            # Draw boundary ONLY around the head
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, head_y2),
                color,
                2
            )

            # Label
            cv2.putText(
                frame,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2
            )

    # Display camera
    cv2.imshow("Kitchen Detect - Hairnet", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()