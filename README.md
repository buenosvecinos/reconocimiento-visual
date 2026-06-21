# Buenos Vecinos · Reconocimiento visual de reportes

Modelo open-source que mira la **foto de un reporte urbano** y devuelve a qué
**categorías** corresponde (recolección de residuos, retiro de muebles, bache,
contenedor roto, etc.), con una **probabilidad por categoría**.

Corre **100% local y gratis**: sin API paga y sin mandar nada a internet. El
modelo es un clasificador liviano entrenado sobre embeddings **CLIP + DINOv2**
(open-source, se descargan solos la primera vez).

> Es **multi-etiqueta**: una misma foto puede tener varias categorías a la vez
> (p. ej. basura *y* un mueble tirado), cada una con su propia probabilidad.

## Instalación

Necesitás Python 3.9+.

```bash
git clone https://github.com/buenosvecinos/reconocimiento-visual.git
cd reconocimiento-visual
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Correr el servidor

```bash
python serve.py
# -> http://127.0.0.1:8077
```

La **primera vez** descarga los modelos CLIP y DINOv2 (~1 GB, una sola vez) y
tarda unos segundos en levantar. Abrí `http://127.0.0.1:8077` en el navegador
para una página de prueba (arrastrás una foto y ves la predicción + la API).

## Pedir una predicción

`POST /classify` — `multipart/form-data`, campo **`file`** con la imagen.

```bash
curl -s -F "file=@foto.jpg" http://127.0.0.1:8077/classify
```

### Respuesta (JSON)

```json
{
  "mode": "trained",
  "multilabel": true,
  "type": "recoleccion",
  "label": "Recolección de residuos",
  "confidence": 0.93,
  "threshold": 0.5,
  "predicted": [
    { "key": "recoleccion", "label": "Recolección de residuos", "score": 0.93 }
  ],
  "probabilities": [
    { "key": "recoleccion", "label": "Recolección de residuos", "score": 0.93 },
    { "key": "retiro_objetos", "label": "Retiro de objetos en desuso", "score": 0.18 }
  ]
}
```

- **`predicted`** = categorías por encima del umbral (la decisión multi-etiqueta).
- **`probabilities`** = la probabilidad de **todas** las categorías (0–1), ordenadas.
- **`type` / `confidence`** = la categoría más probable (compatibilidad simple).

El umbral se puede ajustar con `PREDICT_THRESHOLD` (default `0.5`).

## Ejemplos en otros lenguajes

**PHP**
```php
$ch = curl_init("http://127.0.0.1:8077/classify");
curl_setopt($ch, CURLOPT_RETURNTRANSFER, true);
curl_setopt($ch, CURLOPT_POST, true);
curl_setopt($ch, CURLOPT_POSTFIELDS, ["file" => new CURLFile("foto.jpg")]);
$data = json_decode(curl_exec($ch), true);
echo $data["type"], " ", $data["confidence"];
```

**JavaScript**
```js
const fd = new FormData();
fd.append("file", fileInput.files[0]);
const res = await fetch("http://127.0.0.1:8077/classify", { method: "POST", body: fd });
const data = await res.json();
```

**Python** — ver [`ejemplo.py`](ejemplo.py):
```bash
python ejemplo.py foto.jpg
```

## Endpoints

| Método | Ruta | Qué hace |
|---|---|---|
| `POST` | `/classify` | Clasifica una imagen (campo `file`). |
| `GET` | `/health` | Estado + modo + lista de categorías. |
| `GET` | `/` | Página de prueba (subir foto + ver API). |

## Configuración (variables de entorno)

| Variable | Default | Para qué |
|---|---|---|
| `CLASSIFIER_HOST` | `127.0.0.1` | Poné `0.0.0.0` para exponerlo en la red. |
| `CLASSIFIER_PORT` | `8077` | Puerto. |
| `PREDICT_THRESHOLD` | `0.5` | Umbral para `predicted`. |

## Categorías

Las categorías y sus etiquetas están en [`categories.json`](categories.json).
Son los tipos de reporte de [BA Colaborativa](https://bacolaborativa.buenosaires.gob.ar).

## Cómo funciona

`foto → CLIP (512) + DINOv2 (768) → clasificador (regresión logística
one-vs-rest) → probabilidad por categoría`. CLIP y DINOv2 son extractores de
características congelados (no se reentrenan); el clasificador (`model.joblib`) es
la parte entrenada con datos de la ciudad.

## Licencia

[MIT](LICENSE). Hecho por **Buenos Vecinos**. CLIP (`clip-ViT-B-32`) y DINOv2
(`facebook/dinov2-base`) son Apache-2.0.
