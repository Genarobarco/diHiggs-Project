#!/usr/bin/env python3
"""Apila varios h5 del dumper en uno solo, para correr `salt test` una sola vez.

Uso:
    python merge_h5.py salida.h5 entrada1.h5 entrada2.h5 ...
    python merge_h5.py salida.h5 "/mnt/R5/.../pp_output_test_signal_*.h5"

Concatena todos los datasets de primer nivel a lo largo del eje 0 (los eventos),
verificando que el dtype y la forma por evento coincidan entre archivos.
Copia los atributos del primer archivo.
"""

import argparse
import glob
import sys

import h5py
import numpy as np


def expandir(patrones):
    """Expande los patrones a una lista concreta y ordenada de archivos."""
    archivos = []
    for p in patrones:
        hits = sorted(glob.glob(p))
        if not hits:
            sys.exit(f"Ningun archivo matchea: {p}")
        archivos += hits
    return archivos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("salida")
    ap.add_argument("entradas", nargs="+")
    ap.add_argument("--chunk", type=int, default=100_000,
                    help="eventos por bloque de escritura (default 100000)")
    args = ap.parse_args()

    archivos = expandir(args.entradas)
    print(f"{len(archivos)} archivos a apilar:")

    # --- estructura de referencia, del primer archivo ---
    with h5py.File(archivos[0], "r") as h0:
        claves = list(h0.keys())
        ref = {k: (h0[k].dtype, h0[k].shape[1:]) for k in claves}
        attrs_file = dict(h0.attrs)
        attrs_ds = {k: dict(h0[k].attrs) for k in claves}
    print(f"  datasets: {claves}")

    # --- chequeo previo: todos tienen que tener la misma estructura y el mismo
    #     numero de eventos entre datasets dentro de un archivo ---
    n_por_archivo = []
    for a in archivos:
        with h5py.File(a, "r") as h:
            faltan = set(claves) - set(h.keys())
            if faltan:
                sys.exit(f"{a}: le faltan datasets {sorted(faltan)}")

            n_ev = None
            for k in claves:
                dt, resto = ref[k]
                if h[k].dtype != dt:
                    sys.exit(f"{a}/{k}: dtype {h[k].dtype} != {dt} del primer archivo")
                if h[k].shape[1:] != resto:
                    sys.exit(f"{a}/{k}: forma por evento {h[k].shape[1:]} != {resto} del primer archivo")
                if n_ev is None:
                    n_ev = h[k].shape[0]
                elif h[k].shape[0] != n_ev:
                    sys.exit(f"{a}: '{k}' tiene {h[k].shape[0]} eventos pero otro dataset tiene {n_ev}")
            n_por_archivo.append(n_ev)
            print(f"  {a}: {n_ev:,} eventos")

    total = sum(n_por_archivo)
    print(f"total: {total:,} eventos")

    # --- escritura ---
    with h5py.File(args.salida, "w") as out:
        for k in claves:
            dt, resto = ref[k]
            d = out.create_dataset(k, shape=(0, *resto), maxshape=(None, *resto),
                                   dtype=dt, chunks=True, compression="gzip")
            for nombre, valor in attrs_ds[k].items():
                d.attrs[nombre] = valor
        for nombre, valor in attrs_file.items():
            out.attrs[nombre] = valor

        escritos = 0
        for a, n_ev in zip(archivos, n_por_archivo):
            with h5py.File(a, "r") as h:
                for i0 in range(0, n_ev, args.chunk):
                    i1 = min(i0 + args.chunk, n_ev)
                    for k in claves:
                        d = out[k]
                        d.resize(escritos + (i1 - i0), axis=0)
                        d[escritos:escritos + (i1 - i0)] = h[k][i0:i1]
                    escritos += i1 - i0
            print(f"  apilado {a}  ->  {escritos:,}/{total:,}")

    # --- verificacion ---
    with h5py.File(args.salida, "r") as out:
        for k in claves:
            assert out[k].shape[0] == total, f"{k}: quedaron {out[k].shape[0]} de {total}"
        print(f"\nOK: {args.salida}")
        for k in claves:
            print(f"  {k} {out[k].shape} {out[k].dtype.names}")


if __name__ == "__main__":
    main()
