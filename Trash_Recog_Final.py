#Modules
import time, cv2, serial 
from ultralytics import YOLO

#Base Config
CONFIDENCE_THRESHOLD = 0.4        # Minimum confidence (40%) to trigger Arduino
RECYCLING_OBJECT = ["Broken glass", "Can", "Other plastic", "Paper", "Plastic bag - wrapper", "Plastic container", "Pop tab"]
TRASH_OBJECT = ["Aluminium foil", "Bottle cap", "Bottle", "Carton", "Cigarette", "Cup", "Lid", "Other litter", "Straw", "Styrofoam piece", "Unlabeled litter"]
# ---------------------

arduino = serial.Serial(port="COM5", baudrate=9600, timeout=0.1)
time.sleep(2)

model = YOLO(r"runs\detect\train-3\weights\best.pt")
cap = cv2.VideoCapture(1, cv2.CAP_DSHOW) #capture from webcam

print("Running! 'q' to quit.")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Failed to grab frame.")
        break

    results = model(frame, verbose=False)
    recycling_detected = False
    trash_detected = False

    for box in results[0].boxes:
        class_id = int(box.cls)
        label = model.names[class_id]
        confidence = float(box.conf)

        if label in RECYCLING_OBJECT and confidence >= CONFIDENCE_THRESHOLD:
            recycling_detected = True
            break
        elif label in TRASH_OBJECT:
            trash_detected = True
            break

    if recycling_detected:
        arduino.write(b"R")
        print(f"[SERIAL] Sent 'R' ({RECYCLING_OBJECT} detected)")
    elif trash_detected:
        arduino.write(b"G")
        print(f"[SERIAL] Sent 'G' ({TRASH_OBJECT} detected)")

    annotated_frame = results[0].plot()

    status_text = f"ARDUINO: {'RECYCLING (R)' if recycling_detected else 'TRASH (G)' if trash_detected else 'CLEAR (G)'} | Target: {RECYCLING_OBJECT}/{TRASH_OBJECT}"
    banner_color = (0, 255, 0) if recycling_detected else (0, 0, 255) if trash_detected else (255, 255, 255)
    cv2.putText(annotated_frame, status_text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, banner_color, 2)

    cv2.imshow("BIN CAMERA", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break