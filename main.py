import cv2
import time
import HandTrackingModule as htm  # import file của thành viên 1

# -----------------------------
# CẤU HÌNH CAMERA
# -----------------------------
wCam, hCam = 1280, 720
cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

# -----------------------------
# KHỞI TẠO HAND DETECTOR
# -----------------------------
detector = htm.HandDetector(maxHands=2, detectionCon=0.7, trackCon=0.5)

# -----------------------------
# BIẾN FPS
# -----------------------------
pTime = 0
cTime = 0

# -----------------------------
# VÒNG LẶP CHÍNH
# -----------------------------
while True:
    success, img = cap.read()
    if not success:
        break

    # Phát hiện bàn tay
    img = detector.findHands(img, draw=True)

    # Lấy vị trí các landmark
    lmList, handLabel = detector.findPosition(img, draw=False)

    # -----------------------------
    # ĐẾM NGÓN TAY
    # -----------------------------
    totalFingers = 0

    if lmList:
        fingers = []

        # Ngón cái: dựa theo trục x (mirrored webcam nên xử lý cho 2 bên)
        if handLabel == "Right":  # Tay phải
            if lmList[4][1] < lmList[3][1]:
                fingers.append(1)
            else:
                fingers.append(0)
        else:  # Tay trái
            if lmList[4][1] > lmList[3][1]:
                fingers.append(1)
            else:
                fingers.append(0)

        # Các ngón còn lại: dựa theo trục y
        tipIds = detector.tipIds

        for i in range(1, 5):
            if lmList[tipIds[i]][2] < lmList[tipIds[i] - 2][2]:
                fingers.append(1)
            else:
                fingers.append(0)

        totalFingers = sum(fingers)

    # -----------------------------
    # GIAO DIỆN HIỂN THỊ
    # -----------------------------
    cv2.rectangle(img, (0, 0), (250, 150), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, "Fingers", (10, 45), cv2.FONT_HERSHEY_SIMPLEX,
                1.2, (255, 255, 255), 2)
    cv2.putText(img, str(totalFingers), (60, 120), cv2.FONT_HERSHEY_SIMPLEX,
                3, (0, 255, 0), 4)

    # -----------------------------
    # TÍNH FPS
    # -----------------------------
    cTime = time.time()
    fps = 1 / (cTime - pTime) if pTime != 0 else 0
    pTime = cTime

    cv2.putText(img, f"FPS: {int(fps)}", (1000, 70), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0, 255, 255), 2)

    # -----------------------------
    # HIỂN THỊ MÀN HÌNH
    # -----------------------------
    cv2.imshow("Hand Tracking - Finger Counting", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
