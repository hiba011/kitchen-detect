import cv2
from ultralytics import YOLO


person_model = YOLO("yolov8n.pt")          # detects people (COCO class 0)
hairnet_model = YOLO("hairnet_best.pt")    # your trained hairnet model
beard_model = YOLO("beard_best.pt")        # trained on beard presence dataset

CONF_THRESH = 0.5

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to access camera")
        break

    
    # Detect people

    person_results = person_model(
        frame,
        classes=[0],
        conf=CONF_THRESH,
        verbose=False
    )

    for result in person_results:

        for box in result.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            person_height = y2 - y1

           
            # REGION 1: HEAD -> HAIRNET CHECK
          
            head_y1 = y1
            head_y2 = min(
                y1 + int(person_height * 0.30),
                frame.shape[0]
            )

            head_crop = frame[head_y1:head_y2, x1:x2]

            hairnet_detected = False

            if head_crop.size != 0:

                hairnet_results = hairnet_model(
                    head_crop,
                    conf=CONF_THRESH,
                    verbose=False
                )

                for r in hairnet_results:

                    for b in r.boxes:

                        cls_name = hairnet_model.names[
                            int(b.cls[0])
                        ].lower()

                        if "hair_net" in cls_name:
                            hairnet_detected = True

            # Hairnet status
            if hairnet_detected:
                head_color = (0, 255, 0)
                head_label = "Hairnet OK"
            else:
                head_color = (0, 0, 255)
                head_label = "No Hairnet"

            # Draw head box
            cv2.rectangle(
                frame,
                (x1, head_y1),
                (x2, head_y2),
                head_color,
                2
            )

            cv2.putText(
                frame,
                head_label,
                (x1, max(head_y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                head_color,
                2
            )

            
            # REGION 2: FACE / CHIN -> BEARD CHECK
            

            face_y1 = head_y2

            face_y2 = min(
                y1 + int(person_height * 0.45),
                frame.shape[0]
            )

            face_crop = frame[face_y1:face_y2, x1:x2]

            beard_detected = False

            if face_crop.size != 0:

                beard_results = beard_model(
                    face_crop,
                    conf=CONF_THRESH,
                    verbose=False
                )

                for r in beard_results:

                    for b in r.boxes:

                        cls_name = beard_model.names[
                            int(b.cls[0])
                        ].lower()

                        if "beard" in cls_name:
                            beard_detected = True

            # ---------------------------------
            # BEARD VIOLATION
            # ---------------------------------

            # If beard is detected:
            # Treat it as an uncovered beard for now.
            #
            # No beard:
            # Do not draw anything.

            if beard_detected:

                face_color = (0, 0, 255)
                face_label = "VIOLATION: Beard Not Covered"

                cv2.rectangle(
                    frame,
                    (x1, face_y1),
                    (x2, face_y2),
                    face_color,
                    2
                )

                cv2.putText(
                    frame,
                    face_label,
                    (x1, min(face_y2 + 20, frame.shape[0] - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    face_color,
                    2
                )

    # ---------------------------------
    # Display
    # ---------------------------------
    cv2.imshow(
        "Kitchen Hygiene Detection",
        frame
    )

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# ---------------------------------
# Cleanup
# ---------------------------------
cap.release()
cv2.destroyAllWindows()