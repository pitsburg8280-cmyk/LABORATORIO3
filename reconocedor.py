import cv2
import os
import sqlite3
import time
from datetime import datetime

class SmartGate:
    def __init__(self):
        # Inicializar cámara y fuente de texto
        self.cap = cv2.VideoCapture(0)
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        # Clasificador Haar
        self.face_cascade = cv2.CascadeClassifier(
            os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        )

        # Reconocedor LBPH
        self.reconocedor = cv2.face.LBPHFaceRecognizer_create()
        self.reconocedor.read('trainer.yml')

        # Base de datos SQLite
        self.conn = sqlite3.connect('smart_gate.db')
        self.cursor = self.conn.cursor()
        self.cursor.execute('''
            CREATE TABLE IF NOT EXISTS accesos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                fecha TEXT,
                nombre TEXT,
                estado TEXT
            )
        ''')
        self.conn.commit()

        # Diccionario de usuarios (IDs → nombres)
        self.usuarios = {1: "Usuario1", 2: "Prueba"}

        # Control de cooldown
        self.ultimo_registro = 0
        self.cooldown_time = 10  # segundos

    def registrar_acceso(self, nombre, estado):
        fecha_actual = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.cursor.execute(
            "INSERT INTO accesos (fecha, nombre, estado) VALUES (?, ?, ?)",
            (fecha_actual, nombre, estado)
        )
        self.conn.commit()
        print(f"Acceso registrado: {fecha_actual} - {nombre} - {estado}")

    def iniciar(self):
        print("Iniciando SmartGate... Presiona 'q' para salir.")
        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Error: No se pudo leer el frame.")
                break

            frame = cv2.flip(frame, 1)
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            rostros = self.face_cascade.detectMultiScale(gris, 1.3, 5)

            for (x, y, w, h) in rostros:
                id_predicho, conf = self.reconocedor.predict(gris[y:y+h, x:x+w])
                nombre_usuario = self.usuarios.get(id_predicho, "Desconocido")

                if conf < 70:
                    estado = "Permitido"
                    color = (0, 255, 0)
                else:
                    estado = "Intruso"
                    nombre_usuario = "Desconocido"
                    color = (0, 0, 255)

                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{nombre_usuario} ({round(conf,2)})",
                            (x, y-10), self.font, 0.8, color, 2)

                # Registrar acceso con cooldown
                if time.time() - self.ultimo_registro > self.cooldown_time:
                    self.registrar_acceso(nombre_usuario, estado)
                    self.ultimo_registro = time.time()

            cv2.imshow('Smart Gate - Control de Acceso', frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # 🔴 Liberar recursos al salir
        self.cap.release()
        cv2.destroyAllWindows()
        self.conn.close()
        print("Programa terminado, cámara liberada.")

if __name__ == "__main__":
    gate = SmartGate()
    gate.iniciar()