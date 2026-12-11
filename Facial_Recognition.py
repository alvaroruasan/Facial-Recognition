import face_recognition
import cv2
import numpy as np
import csv
import os
from datetime import datetime

video_capture = cv2.VideoCapture(0)

# Cargamos las imágenes de los rostros conocidos y sus codificaciones

bale_imagen = face_recognition.load_image_file("bale.jpeg")
bale_face_encoding = face_recognition.face_encodings(bale_imagen)[0]

cr7_imagen = face_recognition.load_image_file("cr7.jpeg")
cr7_face_encoding = face_recognition.face_encodings(cr7_imagen)[0]

messi_imagen = face_recognition.load_image_file("messi.jpeg")
messi_face_encoding = face_recognition.face_encodings(messi_imagen)[0]

nyom_imagen = face_recognition.load_image_file("nyom.jpeg")
nyom_face_encoding = face_recognition.face_encodings(nyom_imagen)[0]

known_face_encodings = [
    bale_face_encoding,
    cr7_face_encoding,
    messi_face_encoding,
    nyom_face_encoding
]

known_face_names = [
    "Christian Bale",
    "Cristiano Ronaldo",
    "Lionel Messi",
    "Nyom"
]

# Inicializamos variables locales para la webcam local
ubicacion_cara = []
face_encodings = []
nombre_caras = []
salida = True

estudiantes = known_face_names.copy()

ahora = datetime.now()
fecha = ahora.strftime("%Y-%m-%d")

# Vamos a crear un archivo CSV para almacenar los nombres de los estudiantes y la hora de entrada
archivo = open(fecha + ".csv", "w+", newline="")
escribir = csv.writer(archivo)

while True:
    ret, frame = video_capture.read()
    
    if not ret:
        break

    frame_reducido = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_frame_reducido = cv2.cvtColor(frame_reducido, cv2.COLOR_BGR2RGB)    
    if salida:
        ubicacion_cara = face_recognition.face_locations(rgb_frame_reducido)
        face_encodings = face_recognition.face_encodings(rgb_frame_reducido, ubicacion_cara)
        nombre_caras = []
        for face_encoding in face_encodings:
            coincidencias = face_recognition.compare_faces(known_face_encodings, face_encoding)
            nombre = "Desconocido"
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            mejor_coincidencia_index = np.argmin(face_distances)
            if coincidencias[mejor_coincidencia_index]:
                nombre = known_face_names[mejor_coincidencia_index]
            nombre_caras.append(nombre)
            if nombre in known_face_names:
                if nombre in estudiantes:
                    estudiantes.remove(nombre)
                    ahora = datetime.now()
                    tiempo_string = ahora.strftime("%H:%M:%S")
                    escribir.writerow([nombre, tiempo_string])
    cv2.imshow("Video", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()
archivo.close()
