import cv2
import numpy as np
import os

# Ruta del dataset
dataset_path = 'dataset'

# Crear el reconocedor LBPH (Local Binary Patterns Histograms)
reconocedor = cv2.face.LBPHFaceRecognizer_create()

# Cargar el clasificador Haar
detector = cv2.CascadeClassifier(
    os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
)

def get_images_and_labels(path):
    image_paths = [os.path.join(path, f) for f in os.listdir(path)]
    rostros = []
    ids = []

    for image_path in image_paths:
        # Leer la imagen en escala de grises
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue

        # Extraer el ID del nombre del archivo (User.ID.Numero.jpg)
        id = int(os.path.split(image_path)[-1].split(".")[1])

        # Detectar rostros en la imagen
        faces = detector.detectMultiScale(img)
        for (x, y, w, h) in faces:
            rostros.append(img[y:y+h, x:x+w])
            ids.append(id)

    return rostros, ids

print("Entrenando el modelo...")

faces, ids = get_images_and_labels(dataset_path)
reconocedor.train(faces, np.array(ids))

# Guardar el modelo entrenado
reconocedor.write('trainer.yml')

print(f"Entrenamiento completado. Se entrenaron {len(np.unique(ids))} usuarios.")