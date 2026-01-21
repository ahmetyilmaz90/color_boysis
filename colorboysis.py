import cv2
import numpy as np

# Trackbar fonksiyonu (boş bırakılabilir)
def nothing(x):
    pass

# Kamera yakalamayı başlat
cap = cv2.VideoCapture(0)

# Ayar çubukları için pencere oluştur
cv2.namedWindow("Renk Ayarlari")
cv2.createTrackbar("Lower Hue", "Renk Ayarlari", 35, 179, nothing)
cv2.createTrackbar("Upper Hue", "Renk Ayarlari", 85, 179, nothing)
cv2.createTrackbar("Lower Saturation", "Renk Ayarlari", 80, 255, nothing)
cv2.createTrackbar("Upper Saturation", "Renk Ayarlari", 255, 255, nothing)
cv2.createTrackbar("Lower Value", "Renk Ayarlari", 60, 255, nothing)
cv2.createTrackbar("Upper Value", "Renk Ayarlari", 255, 255, nothing)

# Minimum alan boyutu için trackbar
cv2.createTrackbar("Min Alan", "Renk Ayarlari", 300, 5000, nothing)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Yatay aynala (flip)
    frame = cv2.flip(frame, 1)

    # HSV uzayına dönüştür
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Trackbar'lardan güncel HSV değerlerini al
    lh = cv2.getTrackbarPos("Lower Hue", "Renk Ayarlari")
    uh = cv2.getTrackbarPos("Upper Hue", "Renk Ayarlari")
    ls = cv2.getTrackbarPos("Lower Saturation", "Renk Ayarlari")
    us = cv2.getTrackbarPos("Upper Saturation", "Renk Ayarlari")
    lv = cv2.getTrackbarPos("Lower Value", "Renk Ayarlari")
    uv = cv2.getTrackbarPos("Upper Value", "Renk Ayarlari")
    min_area = cv2.getTrackbarPos("Min Alan", "Renk Ayarlari")

    lower_bound = np.array([lh, ls, lv])
    upper_bound = np.array([uh, us, uv])

    # Renk maskesi oluştur
    mask = cv2.inRange(hsv, lower_bound, upper_bound)

    # Gürültü temizliği (Morfolojik işlemler)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel) # Nesne içindeki boşlukları doldurmak için

    # Konturları bul
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > min_area:  # Minimum alan boyutunu trackbar'dan al
            (x, y), radius = cv2.minEnclosingCircle(cnt)
            center = (int(x), int(y))
            radius = int(radius)

            # Nesneye daire çiz ve etiketle
            cv2.circle(frame, center, radius, (0, 255, 0), 2)
            cv2.putText(frame, f"Nesne: ({center[0]}, {center[1]}) Alan: {int(area)}",
                        (center[0] - radius, center[1] - radius - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Görüntüleri göster
    cv2.imshow("Maske", mask)
    cv2.imshow("Kamera (Aynali) - Nesne Algilama", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Kaynakları serbest bırak ve pencereleri kapat
cap.release()
cv2.destroyAllWindows()