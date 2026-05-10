import cv2
import os

# Cargar el clasificador Haar
face_cascade = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
)

# Iniciar la cámara
cap = cv2.VideoCapture(0)

# Crear carpeta dataset si no existe
if not os.path.exists("dataset"):
    os.makedirs("dataset")

user_id = input("Ingrese su ID numérico: ")
counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: No se pudo leer el frame.")
        break

    frame = cv2.flip(frame, 1)  # Espejo horizontal
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rostros = face_cascade.detectMultiScale(gris, 1.3, 5)

    for (x, y, w, h) in rostros:
        counter += 1
        cv2.imwrite(f"dataset/User.{user_id}.{counter}.jpg", gris[y:y+h, x:x+w])
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

    cv2.imshow('Captura de Rostros', frame)

    # Salir con la tecla 'q' o si ya se capturaron 50 imágenes
    if cv2.waitKey(1) & 0xFF == ord('q') or counter >= 50:
        break

cap.release()
cv2.destroyAllWindows()
print(f"Captura finalizada. Se guardaron {counter} imágenes en la carpeta 'dataset'.")