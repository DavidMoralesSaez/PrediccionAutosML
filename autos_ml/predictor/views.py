from django.shortcuts import render
import pandas as pd
import joblib
from functools import lru_cache
from pathlib import Path


MODELO_PATH = Path(__file__).resolve().parent / "modelo_autos.pkl"
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "used_cars_clean.csv"


@lru_cache(maxsize=1)
def cargar_artefacto_modelo():
    return joblib.load(MODELO_PATH)


def preparar_modelo_auto(modelo_auto, modelos_frecuentes):
    modelo_auto = modelo_auto.strip().title()
    if modelo_auto in modelos_frecuentes:
        return modelo_auto
    return "Otro"


@lru_cache(maxsize=1)
def cargar_marcas():
    df = pd.read_csv(DATA_PATH, usecols=["marca"])
    return sorted(df["marca"].dropna().unique())


@lru_cache(maxsize=1)
def cargar_modelos_por_marca():
    df = pd.read_csv(DATA_PATH, usecols=["marca", "modelo"]).dropna()
    modelos_por_marca = {}
    for marca, modelos in df.groupby("marca")["modelo"]:
        modelos_por_marca[marca] = sorted(modelos.dropna().unique())
    return modelos_por_marca


@lru_cache(maxsize=1)
def cargar_modelos_por_anio_marca():
    df = pd.read_csv(DATA_PATH, usecols=["anio", "marca", "modelo"]).dropna()
    modelos_por_anio_marca = {}
    for (anio, marca), modelos in df.groupby(["anio", "marca"])["modelo"]:
        modelos_por_anio_marca.setdefault(str(int(anio)), {})[marca] = sorted(modelos.dropna().unique())
    return modelos_por_anio_marca


@lru_cache(maxsize=1)
def cargar_combustibles_por_modelo():
    df = pd.read_csv(DATA_PATH, usecols=["marca", "modelo", "combustible"]).dropna()
    combustibles_por_modelo = {}
    for (marca, modelo), combustibles in df.groupby(["marca", "modelo"])["combustible"]:
        combustibles_por_modelo.setdefault(marca, {})[modelo] = sorted(combustibles.dropna().unique())
    return combustibles_por_modelo


def inicio(request):

    precio = None
    marca_seleccionada = None
    modelo_seleccionado = None
    combustible_seleccionado = None

    if request.method == 'POST':

        anio = int(request.POST['anio'])
        kilometraje = float(request.POST['kilometraje'])
        cilindrada_l = float(request.POST['cilindrada'])

        marca = request.POST['marca']
        marca_seleccionada = marca
        modelo_auto = request.POST['modelo']
        modelo_seleccionado = modelo_auto

        combustible = request.POST['combustible']
        combustibles_disponibles = cargar_combustibles_por_modelo().get(marca, {}).get(modelo_auto, [])
        if combustibles_disponibles and combustible not in combustibles_disponibles:
            combustible = combustibles_disponibles[0]
        combustible_seleccionado = combustible

        transmision = request.POST['transmision']

        tuvo_accidente = int(request.POST['accidente'])

        artefacto = cargar_artefacto_modelo()
        if isinstance(artefacto, dict):
            modelo = artefacto["pipeline"]
            modelos_frecuentes = set(artefacto.get("modelos_frecuentes", []))
            modelo_auto = preparar_modelo_auto(modelo_auto, modelos_frecuentes)
        else:
            modelo = artefacto

        datos = {
            "anio": [anio],
            "kilometraje": [kilometraje],
            "cilindrada_l": [cilindrada_l],
            "marca": [marca],
            "modelo": [modelo_auto],
            "combustible": [combustible],
            "transmision": [transmision],
            "tuvo_accidente": [tuvo_accidente],
        }

        df = pd.DataFrame(datos)
        precio_predicho = modelo.predict(df)[0]
        precio = f"{precio_predicho:,.0f} USD"

    return render(
        request,
        'inicio.html',
        {
            'precio': precio,
            'marcas': cargar_marcas(),
            'modelos_por_marca': cargar_modelos_por_marca(),
            'modelos_por_anio_marca': cargar_modelos_por_anio_marca(),
            'combustibles_por_modelo': cargar_combustibles_por_modelo(),
            'marca_seleccionada': marca_seleccionada,
            'modelo_seleccionado': modelo_seleccionado,
            'combustible_seleccionado': combustible_seleccionado,
        }
    )
