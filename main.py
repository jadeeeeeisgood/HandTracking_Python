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
    
    # 1. Lật ảnh (Quan trọng để tay trái/phải không bị ngược hướng logic)
    img = cv2.flip(img, 1) 

    # 2. Phát hiện bàn tay
    img = detector.findHands(img, draw=True)

    totalFingers = 0 # Biến tổng ngón tay của CẢ 2 TAY

    # Kiểm tra xem có tay nào được phát hiện không
    if detector.results.multi_hand_landmarks:
        # Lặp qua tất cả các tay được phát hiện (ví dụ: 0, 1)
        number_of_hands = len(detector.results.multi_hand_landmarks)
        
        for i in range(number_of_hands):
            # Lấy thông tin của tay thứ i (handNo=i)
            lmList, handLabel = detector.findPosition(img, handNo=i, draw=False)
            
            if lmList:
                fingers = []

                # --- LOGIC NGÓN CÁI ---
                # Lưu ý: Do đã flip ảnh, logic Left/Right của MediaPipe có thể ngược với mắt nhìn.
                # Logic này giả định: 
                # "Right" (tay phải của bạn trên màn hình) -> Ngón cái bên trái bàn tay -> Mở khi x_tip < x_mcp
                # "Left" (tay trái của bạn trên màn hình) -> Ngón cái bên phải bàn tay -> Mở khi x_tip > x_mcp
                
                # Bạn cần test thực tế, nếu ngược thì đổi dấu < thành >
                if handLabel == "Right": 
                    if lmList[4][1] < lmList[3][1]: # So sánh trục X
                        fingers.append(1)
                    else:
                        fingers.append(0)
                else: 
                    if lmList[4][1] > lmList[3][1]: # So sánh trục X
                        fingers.append(1)
                    else:
                        fingers.append(0)

                # --- 4 NGÓN CÒN LẠI ---
                tipIds = detector.tipIds
                for id in range(1, 5):
                    # So sánh trục Y: Đầu ngón (tip) cao hơn khớp (pip) -> Giá trị Y nhỏ hơn
                    if lmList[tipIds[id]][2] < lmList[tipIds[id] - 2][2]:
                        fingers.append(1)
                    else:
                        fingers.append(0)

                # Cộng số ngón của tay hiện tại vào tổng số
                totalFingers += sum(fingers)

    # -----------------------------
    # GIAO DIỆN HIỂN THỊ
    # -----------------------------
    cv2.rectangle(img, (0, 0), (250, 150), (0, 0, 0), cv2.FILLED)
    cv2.putText(img, "Tong so ngon:", (10, 45), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (255, 255, 255), 2)
    # Hiển thị tổng số ngón của cả 2 tay
    cv2.putText(img, str(totalFingers), (60, 120), cv2.FONT_HERSHEY_SIMPLEX,
                3, (0, 255, 0), 4)

    # -----------------------------
    # TÍNH FPS
    # -----------------------------
    cTime = time.time()
    fps = 1 / (cTime - pTime) if (cTime - pTime) > 0 else 0
    pTime = cTime

    cv2.putText(img, f"FPS: {int(fps)}", (wCam - 200, 70), cv2.FONT_HERSHEY_SIMPLEX,
                1.0, (0, 255, 255), 2)

    cv2.imshow("Hand Tracking - Finger Counting", img)

    # Thoát bằng phím 'q' hoặc 'Esc' (27)
    key = cv2.waitKey(1)
    if key == ord('q') or key == 27:
        break

cap.release()
cv2.destroyAllWindows()
