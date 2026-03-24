# Задание 
# Вариант 1 
# Добавим видео вместо телевизора/экрана, наложим слайд презентации
import cv2
import numpy as np
import sys

# Сортировка углов прямоугольника
def order_points(points):
    """Упорядочивает четыре точки в строго определенном порядке"""
    
    rect = np.zeros((4,2), dtype="float32")

    s = points.sum(axis=1)
    rect[0] = points[np.argmin(s)]
    rect[2] = points[np.argmax(s)]

    diff = np.diff(points, axis=1)
    rect[1] = points[np.argmin(diff)]
    rect[3] = points[np.argmax(diff)]

    return rect

# Автоматический поиск экрана
def detect_tv_screen(image):
    """Обнаруживает экран телевизора/монитора на изображении"""

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    screen = None
    max_area = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)

        if area < 5000:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) == 4 and area > max_area:
            screen = approx
            max_area = area

    if screen is None:
        return None

    points = screen.reshape(4,2).astype(np.float32)

    return order_points(points)

# Наложение изображения
def warp_image(base, overlay, dst_points):
    """Выполняет перспективное преобразование накладываемого изображения
    и вставляет его в базовое изображение в указанной области"""
    h, w = overlay.shape[:2]

    src_points = np.array([
        [0,0],
        [w,0],
        [w,h],
        [0,h]
    ], dtype=np.float32)

    H, _ = cv2.findHomography(src_points, dst_points)

    warped = cv2.warpPerspective(overlay, H, (base.shape[1], base.shape[0]))

    mask = np.zeros(base.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(mask, dst_points.astype(int), 255)
    mask = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    result = np.where(mask == 255, warped, base)

    return result

# Режим фото -> фото
def photo_mode():
    """Находим экран на фото и вставляет в него изображение слайда"""

    photo_path = input("Введите путь к фото c экраном: ")
    slide_path = input("Введите путь к изображению слайда: ")

    photo = cv2.imread(photo_path)
    slide = cv2.imread(slide_path)

    # проверяем, успешно ли загрузились оба изображения
    if photo is None or slide is None:
        print("Ошибка загрузки файлов")
        return

    points = detect_tv_screen(photo)

    if points is None:
        print("Экран не найден")
        return
    
    # накладываем изображение слайда на область экрана с учетом перспективы
    result = warp_image(photo, slide, points)
    cv2.imshow("Result", result)
    cv2.imwrite("result_photo.jpg", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    print("Сохранено как result_photo.jpg")

# Режим видео -> видео
def video_mode():
    """В каждом кадре видеоролика находим экран и вставляет изображение слайда"""

    video_path = input("Введите путь к видео телевизора: ")
    slide_path = input("Введите путь к изображению слайда: ")

    cap = cv2.VideoCapture(video_path)
    slide = cv2.imread(slide_path)

    if slide is None:
        print("Ошибка загрузки слайда")
        return

    # получаем параметры исходного видео
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter("result_video.mp4", cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

    last_points = None

    # основной цикл обработки кадров
    while True:
        ret, frame = cap.read()
        
        if not ret:
            break

        points = detect_tv_screen(frame)

        if points is None: # если экран не найден, используем координаты из предыдущего кадра
            points = last_points
        else:
            last_points = points # если экран найден, сохраняем координаты для следующих кадров

        if points is not None:
            frame = warp_image(frame, slide, points)

        cv2.imshow("Result", frame)

        writer.write(frame)

        key = cv2.waitKey(25) & 0xFF

        if key == 27 or key == ord('q'):
            break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    print("Видео сохранено как result_video.mp4")

# Главное меню
def main():

    print("===== Замена экрана =====")
    print("1 - Фото → Фото")
    print("2 - Видео → Видео")

    mode = input("Выберите режим: ")

    if mode == "1":
        photo_mode()
    elif mode == "2":
        video_mode()
    else:
        print("Неверный режим")
        sys.exit()

if __name__ == "__main__":
    main()
