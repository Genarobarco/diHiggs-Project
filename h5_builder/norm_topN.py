#!/usr/bin/env python3
"""
norm_topN.py

Recalcula el norm_dict usando solo los N tracks de mayor PT de cada evento
(los primeros, porque el splitter ya los dejó ordenados). Las demás tablas
(Electron, Muon, delphes_jets) se normalizan igual que en el splitter.

Uso (desde la carpeta donde está h5_spliter.py):
    python norm_topN.py /mnt/R5/gbarco/<CARPETA_DEL_SPLITTER> 10
Escribe <CARPETA>/norm_dict_top10.yaml
"""

import sys
from pathlib import Path

import h5py
import yaml

from h5_spliter import LABEL_OUT, TRACKS, make_norm_dict   # misma función que usa el splitter

carpeta = Path(sys.argv[1])
n = int(sys.argv[2])

with h5py.File(carpeta / "pp_output_train.h5", "r") as f:
    tables = {
        name: (f[name][:, :n] if name == TRACKS else f[name][:])   # tracks: solo los N primeros
        for name in f.keys() if name != LABEL_OUT                  # 'jets' es el label, no se normaliza
    }

salida = carpeta / f"norm_dict_top{n}.yaml"
with open(salida, "w") as f:
    yaml.safe_dump(make_norm_dict(tables), f, sort_keys=False)

print(f"Escrito {salida}")
for var, v in make_norm_dict({TRACKS: tables[TRACKS]})[TRACKS].items():
    print(f"  {var:<8} mean = {v['mean']:10.4f}   std = {v['std']:10.4f}")
