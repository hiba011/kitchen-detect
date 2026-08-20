import cv2
from ultralytics import YOLO


# ---------------------------------
# MODELS
# ---------------------------------

person_model = YOLO("yolov8n.pt")
hairnet_model = YOLO("hairnet_best.pt")
beard_model = YOLO("beard_best.pt")

PERSON_CONF_THRESH = 0.5
HAIRNET_CONF_THRESH = 0.5
BEARD_CONF_THRESH = 0.20  # Lower for testing beard detection


# ---------------------------------
# LOAD TEST IMAGE
# ---------------------------------

frame = cv2.imread("test1.jpeg")

if frame is None:
    print("ERROR: Could not load test4.jpeg")
    exit()


# ---------------------------------
# DETECT PEOPLE
# ---------------------------------

person_results = person_model(
    frame,
    classes=[0],  # COCO class 0 = person
    conf=PERSON_CONF_THRESH,
    verbose=False
)


for result in person_results:

    for box in result.boxes:

        # Person bounding box
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        person_height = y2 - y1


        # ---------------------------------
        # REGION 1: HEAD -> HAIRNET CHECK
        # ---------------------------------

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
                conf=HAIRNET_CONF_THRESH,
                verbose=False
            )

            for r in hairnet_results:

                for b in r.boxes:

                    cls_name = hairnet_model.names[
                        int(b.cls[0])
                    ].lower()

                    if "hair_net" in cls_name:
                        hairnet_detected = True


        # ---------------------------------
        # HAIRNET STATUS
        # ---------------------------------

        if hairnet_detected:
            head_color = (0, 255, 0)
            head_label = "Hairnet OK"
        else:
            head_color = (0, 0, 255)
            head_label = "No Hairnet"

        # Draw head region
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


        # ---------------------------------
        # REGION 2: FACE / CHIN -> BEARD CHECK
        # ---------------------------------

        # Larger, overlapping face/chin area.
        # This is more reliable than only checking 30%-45%.
        face_y1 = y1 + int(person_height * 0.12)

        face_y2 = min(
            y1 + int(person_height * 0.55),
            frame.shape[0]
        )

        face_crop = frame[face_y1:face_y2, x1:x2]

        beard_detected = False

        if face_crop.size != 0:

            beard_results = beard_model(
                face_crop,
                conf=BEARD_CONF_THRESH,
                verbose=False
            )

            for r in beard_results:

                for b in r.boxes:

                    cls_name = beard_model.names[
                        int(b.cls[0])
                    ].lower()

                    confidence = float(b.conf[0])

                    # Debug: see exactly what the beard model detects
                    print(
                        f"Beard model found: {cls_name} "
                        f"(confidence: {confidence:.2f})"
                    )

                    if "beard" in cls_name:

                        beard_detected = True

                        # Beard coordinates inside face_crop
                        bx1, by1, bx2, by2 = map(
                            int,
                            b.xyxy[0]
                        )

                        # Convert crop coordinates to original image coordinates
                        beard_x1 = x1 + bx1
                        beard_y1 = face_y1 + by1
                        beard_x2 = x1 + bx2
                        beard_y2 = face_y1 + by2

                        # Draw red box around actual detected beard
                        cv2.rectangle(
                            frame,
                            (beard_x1, beard_y1),
                            (beard_x2, beard_y2),
                            (0, 0, 255),
                            2
                        )

                        cv2.putText(
                            frame,
                            "VIOLATION: Beard Not Covered",
                            (beard_x1, max(beard_y1 - 10, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 0, 255),
                            2
                        )


# ---------------------------------
# DISPLAY RESULT
# ---------------------------------

cv2.imshow(
    "Kitchen Hygiene - Frame Test",
    frame
)

print("Testing complete. Press any key on the image window to close.")

cv2.waitKey(0)
cv2.destroyAllWindows() 