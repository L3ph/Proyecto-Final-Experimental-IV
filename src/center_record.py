import cv2

# Ruta del video
video_path = r"C:\Users\aleph\Documents\UdeA\QUINTO SEMESTRE\Experimental IV\Proyecto final\Videos de muestra 10 s desde 30-80\f_30Hz.mp4"

# Abrir video
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error al abrir el video.")
    exit()

# Leer primer frame
ret, frame = cap.read()
cap.release()

if not ret:
    print("No se pudo leer el primer frame.")
    exit()

# Variable para almacenar la posición
click_position = None

def mouse_callback(event, x, y, flags, param):
    global click_position

    if event == cv2.EVENT_LBUTTONDOWN:
        click_position = (x, y)

        print(f"Posición seleccionada: x = {x}, y = {y}")

        # Dibujar marcador visual
        frame_copy = frame.copy()
        cv2.circle(frame_copy, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Seleccionar punto", frame_copy)

# Crear ventana
cv2.namedWindow("Seleccionar punto")
cv2.setMouseCallback("Seleccionar punto", mouse_callback)

print("Haz clic sobre la imagen.")
print("Presiona ENTER o ESC para cerrar.")

while True:
    cv2.imshow("Seleccionar punto", frame)

    key = cv2.waitKey(1)

    if key == 13 or key == 27:  # Enter o Esc
        break

cv2.destroyAllWindows()

if click_position is not None:
    print("\nCoordenadas finales:")
    print(click_position)
else:
    print("\nNo se seleccionó ningún punto.")