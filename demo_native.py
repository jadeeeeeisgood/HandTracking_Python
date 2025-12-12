import cv2
import time
import HandTrackingModule as htm

# -----------------------------
# CẤU HÌNH CAMERA
# -----------------------------
wCam, hCam = 1280, 720
cap = cv2.VideoCapture(0)
cap.set(3, wCam)
cap.set(4, hCam)

# Khởi tạo detector (Hỗ trợ 2 tay)
detector = htm.HandDetector(detectionCon=0.75, maxHands=2)

tipIds = [4, 8, 12, 16, 20]
pTime = 0

print("Đang chạy chế độ Native (OpenCV)... Nhấn 'Esc' để thoát.")

while True:
    success, img = cap.read()
    if not success:
        break
    
    # 1. Lật ảnh (Mirror)
    img = cv2.flip(img, 1)

    # 2. Tìm bàn tay
    img = detector.findHands(img)

    totalFingers = 0

    # 3. Xử lý logic đếm ngón tay
    if detector.results.multi_hand_landmarks:
        number_of_hands = len(detector.results.multi_hand_landmarks)
        for i in range(number_of_hands):
            lmList, handLabel = detector.findPosition(img, handNo=i, draw=False)
            
            if len(lmList) != 0:
                fingers = []

                # Logic Ngón Cái
                if handLabel == "Right":
                    if lmList[tipIds[0]][1] < lmList[tipIds[0] - 1][1]:
                        fingers.append(1)
                    else:
                        fingers.append(0)
                else:
                    if lmList[tipIds[0]][1] > lmList[tipIds[0] - 1][1]:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                # 4 ngón còn lại
                for id in range(1, 5):
                    if lmList[tipIds[id]][2] < lmList[tipIds[id] - 2][2]:
                        fingers.append(1)
                    else:
                        fingers.append(0)
                
                totalFingers += fingers.count(1)

    # 4. Hiển thị kết quả
    cv2.rectangle(img, (20, 225), (170, 425), (0, 255, 0), cv2.FILLED)
    cv2.putText(img, str(totalFingers), (45, 375), cv2.FONT_HERSHEY_PLAIN,
                10, (255, 0, 0), 25)

    # 5. Tính và hiện FPS
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
    pTime = cTime
    cv2.putText(img, f'FPS: {int(fps)}', (wCam - 250, 70), cv2.FONT_HERSHEY_PLAIN,
                3, (255, 0, 0), 3)

    # 6. Hiển thị cửa sổ
    cv2.imshow("Native Demo - Finger Counter", img)

    # Nhấn Esc để thoát
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()