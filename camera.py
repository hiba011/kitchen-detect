#importing computer vision library
import cv2
#storing the open camera into a variable called camera
camera = cv2.VideoCapture(0)
while True:
    ret, frame = camera.read()
    if not ret:
        print("Failed to access camera")
        break
    cv2.imshow("Kitchen Detect Camera", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
camera.release()
cv2.destroyAllWindows()