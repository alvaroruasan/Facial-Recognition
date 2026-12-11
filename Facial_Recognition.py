import face_recognition
import cv2
import numpy as np
import csv
from pathlib import Path
from datetime import datetime

# Directorios del proyecto
BASE_DIR = Path(__file__).resolve().parent
IMAGES_DIR = BASE_DIR / "images"

# Nombres de las personas e imágenes correspondientes
known_face_names = [
    "Persona 1",
    "Persona 2",
    "Persona 3",
    "Persona 4"
]

image_files = [
    "persona1.png",
    "persona2.png",
    "persona3.png",
    "persona4.png"
]

# Cargamos las imágenes y obtenemos sus codificaciones faciales
known_face_encodings = []

for image_file, name in zip(image_files, known_face_names):

    image_path = IMAGES_DIR / image_file

    imagen = face_recognition.load_image_file(str(image_path))
    codificaciones = face_recognition.face_encodings(imagen)

    if not codificaciones:
        raise ValueError(f"No se ha detectado ningún rostro en {image_file}")

    known_face_encodings.append(codificaciones[0])

    print(f"Rostro cargado correctamente: {name}")

# Inicializamos la webcam
video_capture = cv2.VideoCapture(0)

if not video_capture.isOpened():
    raise RuntimeError("No se ha podido acceder a la webcam.")

# Variables para el reconocimiento
ubicacion_cara = []
face_encodings = []
nombre_caras = []

estudiantes = known_face_names.copy()

# Creamos el archivo CSV del día
ahora = datetime.now()
fecha = ahora.strftime("%Y-%m-%d")

archivo_csv = BASE_DIR / f"{fecha}.csv"

# Abrimos el CSV en modo añadir para conservar registros anteriores
with open(archivo_csv, "a", newline="", encoding="utf-8") as archivo:

    escribir = csv.writer(archivo)

    while True:

        ret, frame = video_capture.read()

        if not ret:
            break

        # Reducimos el tamaño del frame para mejorar el rendimiento
        frame_reducido = cv2.resize(
            frame, (0, 0), fx=0.25, fy=0.25
        )

        rgb_frame_reducido = cv2.cvtColor(
            frame_reducido, cv2.COLOR_BGR2RGB
        )

        # Detectamos los rostros
        ubicacion_cara = face_recognition.face_locations(
            rgb_frame_reducido
        )

        face_encodings = face_recognition.face_encodings(
            rgb_frame_reducido, ubicacion_cara
        )

        nombre_caras = []

        for face_encoding in face_encodings:

            coincidencias = face_recognition.compare_faces(
                known_face_encodings, face_encoding
            )

            nombre = "Desconocido"

            face_distances = face_recognition.face_distance(
                known_face_encodings, face_encoding
            )

            mejor_coincidencia_index = np.argmin(face_distances)

            if coincidencias[mejor_coincidencia_index]:
                nombre = known_face_names[mejor_coincidencia_index]

            nombre_caras.append(nombre)

            # Registramos únicamente la primera detección de cada persona
            if nombre in estudiantes:

                estudiantes.remove(nombre)

                ahora = datetime.now()
                tiempo_string = ahora.strftime("%H:%M:%S")

                escribir.writerow([nombre, tiempo_string])
                archivo.flush()

                print(f"{nombre} detectado a las {tiempo_string}")

        # Mostramos la imagen de la webcam
        cv2.imshow("Facial Recognition System", frame)

        # Pulsar Q para salir
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

# Liberamos los recursos
video_capture.release()
cv2.destroyAllWindows()

print("Programa finalizado.")
