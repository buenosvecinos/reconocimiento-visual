#!/usr/bin/env python3
"""Ejemplo mínimo: mandar una foto al modelo y ver la respuesta.
Uso:  python ejemplo.py foto.jpg  [http://127.0.0.1:8077]
"""
import sys
import requests

foto = sys.argv[1] if len(sys.argv) > 1 else "foto.jpg"
base = sys.argv[2] if len(sys.argv) > 2 else "http://127.0.0.1:8077"

with open(foto, "rb") as f:
    r = requests.post(f"{base}/classify", files={"file": f})
r.raise_for_status()
data = r.json()

print(f"Predicción: {data['label']}  ({data['confidence']*100:.0f}%)\n")
print("Categorías por encima del umbral:")
for p in data["predicted"]:
    print(f"  - {p['label']}  {p['score']*100:.0f}%")
print("\nTop probabilidades:")
for p in data["probabilities"][:5]:
    print(f"  {p['score']*100:5.1f}%  {p['label']}")
