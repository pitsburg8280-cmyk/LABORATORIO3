import cv2
import os

# Cargar el modelo entrenado
reconocedor = cv2.face.LBPHFaceRecognizer_create()
reconocedor.read('trainer.yml')

# Cargar el clasificador Haar
detector = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
)

# Iniciar la cámara
cap = cv2.VideoCapture(0)
font = cv2.FONT_HERSHEY_SIMPLEX

print("Iniciando reconocimiento facial... Presiona 'q' para salir.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: No se pudo leer el frame.")
        break

    frame = cv2.flip(frame, 1)
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    rostros = detector.detectMultiScale(gris, 1.3, 5)

    for (x, y, w, h) in rostros:
        id_predicho, conf = reconocedor.predict(gris[y:y+h, x:x+w])

        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

        if conf < 70:
            texto = f"Usuario {id_predicho} ({round(conf,2)})"
        else:
            texto = "Desconocido"

        cv2.putText(frame, texto, (x, y-10), font, 0.8, (255, 255, 255), 2)

    cv2.imshow('Reconocimiento Facial', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Programa terminado, cámara liberada.")