import cv2
import sqlite3
import os
from datetime import datetime

class VisionEngine:
    def __init__(self):
        # 1. Inicializar cámara
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Error: No se pudo abrir la cámara.")
            exit()
        self.salir = False

        # 2. Cargar clasificador Haar desde la ruta oficial de OpenCV
        ruta_cascada = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        self.cascada = cv2.CascadeClassifier(ruta_cascada)

        # 3. Conectar a la base de datos
        self.conn = sqlite3.connect('registro_rostros.db')
        self.cursor = self.conn.cursor()
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS registros (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fecha TEXT,
                evento TEXT
            )
        ''')
        self.conn.commit()

    def click_event(self, event, x, y, flags, param):
        # Si se hace clic dentro del rectángulo rojo "Salir"
        if event == cv2.EVENT_LBUTTONDOWN:
            if 10 <= x <= 110 and 10 <= y <= 50:  # coordenadas del botón
                print("Botón 'Salir' activado con clic.")
                self.salir = True

    def registrar_evento(self, evento):
        fecha_actual = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.cursor.execute("INSERT INTO registros (fecha, evento) VALUES (?, ?)", (fecha_actual, evento))
        self.conn.commit()
        print(f"Evento registrado: {fecha_actual} - {evento}")

    def iniciar_transmision(self):
        print("Iniciando visión artificial (presionar 'q' o clic en botón 'Salir')")

        # Asociar callback de mouse a la ventana principal
        cv2.namedWindow('Vision-guard: original (RGB)')
        cv2.setMouseCallback('Vision-guard: original (RGB)', self.click_event)

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Error: No se pudo leer el frame.")
                break

            frame_espejo = cv2.flip(frame, 1)
            gris = cv2.cvtColor(frame_espejo, cv2.COLOR_BGR2GRAY)
            desenfocado = cv2.GaussianBlur(gris, (7, 7), 0)

            # Detección de rostros
            rostros = self.cascada.detectMultiScale(desenfocado, scaleFactor=1.3, minNeighbors=5)
            for (x, y, w, h) in rostros:
                cv2.rectangle(frame_espejo, (x, y), (x + w, y + h), (0, 255, 0), 2)
                self.registrar_evento("Rostro detectado")

            # Dibujar botón de salida
            cv2.rectangle(frame_espejo, (10, 10), (110, 50), (0, 0, 255), -1)
            cv2.putText(frame_espejo, "Salir", (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            cv2.imshow('Vision-guard: original (RGB)', frame_espejo)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or self.salir:
                break

        self.liberar_recursos()

    def liberar_recursos(self):
        self.cap.release()
        self.conn.close()
        cv2.destroyAllWindows()
        print("Recursos liberados, programa terminado.")


if __name__ == "__main__":
    motor = VisionEngine()
    motor.iniciar_transmision()