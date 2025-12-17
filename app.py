from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Cargar modelo entrenado
modelo = pickle.load(open("modelo_covid.pkl", "rb"))

@app.route("/", methods=["GET", "POST"])
def index():
    resultado = None
    clase = None
    riesgo = None
    color = None
    probabilidad = None
    recomendacion = None
    sintoma_clave = None

    if request.method == "POST":
        # Entradas del formulario
        tos = int(request.form["tos"])
        fiebre = int(request.form["fiebre"])
        dolor_garganta = int(request.form["dolor_garganta"])
        dificultad_respirar = int(request.form["dificultad_respirar"])
        dolor_cabeza = int(request.form["dolor_cabeza"])
        genero = int(request.form["genero"])
        mayor_60 = int(request.form["mayor_60"])

        datos = np.array([[tos, fiebre, dolor_garganta,
                            dificultad_respirar, dolor_cabeza,
                            genero, mayor_60]])

        # Predicción
        prediccion = modelo.predict(datos)[0]
        proba = modelo.predict_proba(datos)[0][1] * 100
        probabilidad = round(proba, 2)

        # Resultado base
        if prediccion == 1:
            resultado = "POSITIVO"
            clase = "positivo"
        else:
            resultado = "NEGATIVO"
            clase = "negativo"

        #  Semáforo de salud
        if proba < 30:
            riesgo = "Bajo"
            color = "verde"
            recomendacion = "Se recomienda reposo y observación."
        elif proba < 70:
            riesgo = "Moderado"
            color = "amarillo"
            recomendacion = "Se recomienda realizar una prueba PCR."
        else:
            riesgo = "Alto"
            color = "rojo"
            recomendacion = "Se recomienda acudir a un centro de salud."

        #  síntoma más influyente
        coeficientes = modelo.coef_[0]
        nombres = [
            "Tos",
            "Fiebre",
            "Dolor de garganta",
            "Dificultad para respirar",
            "Dolor de cabeza",
            "Género",
            "Mayor de 60 años"
        ]

        indice = np.argmax(np.abs(coeficientes))
        sintoma_clave = nombres[indice]

    return render_template(
        "index.html",
        resultado=resultado,
        clase=clase,
        riesgo=riesgo,
        color=color,
        probabilidad=probabilidad,
        recomendacion=recomendacion,
        sintoma_clave=sintoma_clave
    )

if __name__ == "__main__":
    app.run(debug=True)
