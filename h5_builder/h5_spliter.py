#!/usr/bin/env python3
"""
make_salt_h5.py  (versión unificada: varias rutas de señal + varios fondos)

Toma los .h5 de señal y de fondo generados por h5_dumper.py (cada uno con los
datasets de Tracks y de Jets) y arma:

  pp_output_train.h5            -> tracks + label          (sin Jets)
  pp_output_val.h5              -> tracks + label          (sin Jets)
  pp_output_test_signal.h5      -> tracks + label + Jets + process
  pp_output_test_background.h5  -> tracks + label + Jets + process
  norm_dict.yaml, class_dict.yaml  (calculados solo con train)
  pp_output_rest_signal.h5      -> eventos de señal que NO se usaron (mismo formato que test)
  pp_output_rest_bkgN.h5        -> eventos del fondo N que NO se usaron (uno por fondo)
  split_summary.yaml            -> eventos por proceso, fracciones y eventos
                                   de cada proceso en train / val / test / resto

Uso:
  python make_salt_h5.py \
      --signal 'sig_carpetaA/*.h5' 'sig_carpetaB/*.h5' \
      --background 'ttH/*.h5' \
      --background 'ttZ/*.h5' \
      --background 'ttW_v1/*.h5' 'ttW_v2/*.h5' \
      --n-signal 500000 --n-background 280000 30000 190000 \
      --outdir salida/

  --signal       : una o más rutas/patrones. TODAS se juntan como una única señal.
  --background   : se repite una vez por proceso de fondo. Cada aparición es un
                   proceso distinto y puede llevar una o más rutas/patrones
                   (todas las rutas de una misma aparición son el mismo proceso).
  --n-signal     : cuántos eventos de señal usar (-1 = todos).
  --n-background : cuántos eventos usar de cada fondo, en el mismo orden que los
                   --background (-1 = todos los de ese fondo).

  Una ruta puede ser un patrón entre comillas ('carpeta/*.h5'), un archivo o una
  carpeta (en ese caso se toman todos los .h5 de la carpeta).

Cuántos eventos se usan de cada proceso (se elige UNO de estos modos):
  - manual (--n-signal y --n-background): las cantidades que se pasan.
  - balance (por defecto): n_keep = eventos del fondo más chico; se toman n_keep
    de cada fondo y (cantidad de fondos) x n_keep de señal. Si la señal no
    alcanza, se baja n_keep.
  - --no-balance: todos los eventos de cada proceso.

Cada proceso se separa POR SEPARADO en train / val / test con las fracciones
pedidas, así cada archivo mantiene la proporción entre procesos. Los eventos no
usados de cada proceso van a su archivo 'rest'. En test y rest se agrega el
dataset 'process' (0 = señal, 1, 2, 3... = cada fondo, en el orden de los --background).
"""

import argparse
import glob
from pathlib import Path

import h5py
import numpy as np
import yaml

# ---------------------------------------------------------------------------
# NOMBRES DE LOS DATASETS
# ---------------------------------------------------------------------------
TRACKS_IN = "tracks"        # nombre del dataset de tracks en la salida de h5_dumper
JETS_IN = "Jets"            # nombre del dataset de Jets de Delphes en la salida de h5_dumper

TRACKS_OUT = "tracks"       # así lo lee Salt (input_map: tracks: tracks)
LABEL_OUT = "jets"          # así lo lee Salt (global_object: jets, labels: jets: flavour_label)
JETS_OUT = "delphes_jets"   # los Jets de Delphes se guardan con otro nombre para no
                            # chocar con el dataset 'jets' que usa Salt para el label

SIGNAL_LABEL = 0            # índice 0 de class_names -> señal
BACKGROUND_LABEL = 1        # índice 1 de class_names -> fondo


# ---------------------------------------------------------------------------
# PASO 0: convertir una lista de rutas/patrones en una lista de archivos
# ---------------------------------------------------------------------------
def find_files(patterns):
    files = []
    for pattern in patterns:
        path = Path(pattern).expanduser()
        if path.is_dir():                         # carpeta -> todos sus .h5
            matches = glob.glob(str(path / "*.h5"))
        else:                                     # patrón o archivo
            matches = glob.glob(str(path))
        if not matches:
            raise FileNotFoundError(f"Ningún archivo coincide con {pattern}")
        files.extend(sorted(matches))

    # sacar repetidos (por si dos patrones agarran el mismo archivo), manteniendo el orden
    unique = []
    seen = set()
    for name in files:
        real = str(Path(name).resolve())
        if real not in seen:
            seen.add(real)
            unique.append(name)
    return unique


# ---------------------------------------------------------------------------
# PASO 1: leer todos los archivos de un proceso y juntarlos en un solo array
# ---------------------------------------------------------------------------
def read_process(patterns):
    files = find_files(patterns)

    tracks_list = []
    jets_list = []
    for name in files:
        with h5py.File(name, "r") as f:
            tracks_list.append(f[TRACKS_IN][:])
            jets_list.append(f[JETS_IN][:])
        print(f"  leído {name}: {len(tracks_list[-1]):,} eventos")

    # todos los archivos tienen que tener la misma estructura para poder juntarlos
    for name, t, j in zip(files, tracks_list, jets_list):
        if t.dtype != tracks_list[0].dtype or t.shape[1:] != tracks_list[0].shape[1:]:
            raise ValueError(f"{name}: los tracks no tienen la misma estructura que {files[0]}")
        if j.dtype != jets_list[0].dtype or j.shape[1:] != jets_list[0].shape[1:]:
            raise ValueError(f"{name}: los Jets no tienen la misma estructura que {files[0]}")

    tracks = np.concatenate(tracks_list)
    jets = np.concatenate(jets_list)
    return tracks, jets


# ---------------------------------------------------------------------------
# PASO 2: decidir cuántos eventos usar de cada proceso
#   n_avail = [señal, fondo1, fondo2, ...] eventos disponibles
#   devuelve n_use (misma forma) y el nombre del modo
# ---------------------------------------------------------------------------
def choose_counts(n_avail, args):
    n_proc = len(n_avail) - 1                     # cantidad de fondos

    # modo manual: cantidades pasadas por el usuario
    if args.n_signal is not None:
        wanted = [args.n_signal] + list(args.n_background)
        names = ["señal"] + [f"fondo {k}" for k in range(1, n_proc + 1)]
        n_use = []
        for name, w, a in zip(names, wanted, n_avail):
            if w == -1:
                w = a
            if w <= 0 or w > a:
                raise ValueError(f"{name}: se pidieron {w:,} eventos pero hay {a:,} disponibles")
            n_use.append(w)
        return n_use, "manual"

    # sin balance: todo
    if args.no_balance:
        return list(n_avail), "sin_balance"

    # balance: n_keep de cada fondo y n_proc x n_keep de señal
    n_sig = n_avail[0]
    n_keep = min(n_avail[1:])
    if n_proc * n_keep > n_sig:                   # no alcanza la señal
        n_keep = n_sig // n_proc
        print(f"  AVISO: hay {n_sig:,} eventos de señal, no alcanzan para {n_proc} x {min(n_avail[1:]):,}.")
        print(f"         Se baja a {n_keep:,} eventos por proceso de fondo.")
    if n_keep == 0:
        raise ValueError("Balanceando quedan 0 eventos por proceso; revisá las entradas o usá --no-balance")
    return [n_proc * n_keep] + [n_keep] * n_proc, "balance"


# ---------------------------------------------------------------------------
# PASO 3: elegir al azar los eventos a usar de UN proceso y separarlos en
#         train / val / test; los que sobran van a 'rest'
#   (los índices de test y rest se ordenan para seguir el orden del dumper)
# ---------------------------------------------------------------------------
def pick_events(n_avail, n_use, frac_train, frac_val, rng):
    shuffled = rng.permutation(n_avail)          # índices 0..N-1 en orden aleatorio
    chosen = shuffled[:n_use]
    n_train = int(frac_train * n_use)
    n_val = int(frac_val * n_use)
    return {
        "train": chosen[:n_train],
        "val": chosen[n_train:n_train + n_val],
        "test": np.sort(chosen[n_train + n_val:]),
        "rest": np.sort(shuffled[n_use:]),
    }


# ---------------------------------------------------------------------------
# PASO 4: preparar los tracks para Salt
#   - agregar el campo 'valid' (True = track real, False = relleno)
#   - reemplazar los NaN del relleno por 0
#   - ordenar los tracks de cada evento por PT, de mayor a menor
# ---------------------------------------------------------------------------
def prepare_tracks(tracks):
    # 4a. nuevo array con los mismos campos + 'valid'
    new_dtype = tracks.dtype.descr + [("valid", "?")]
    out = np.zeros(tracks.shape, dtype=new_dtype)
    for field in tracks.dtype.names:
        out[field] = tracks[field]

    # 4b. el dumper rellena con NaN los lugares sin track
    out["valid"] = np.isfinite(tracks["PT"])

    # 4c. NaN -> 0 en todas las variables
    for field in tracks.dtype.names:
        column = out[field]
        column[~np.isfinite(column)] = 0

    # 4d. ordenar por PT descendente (el relleno queda al final)
    pt_for_sorting = np.where(out["valid"], out["PT"], -np.inf)
    order = np.argsort(-pt_for_sorting, axis=1)
    out = np.take_along_axis(out, order, axis=1)
    return out


# ---------------------------------------------------------------------------
# PASO 5: crear el label de cada evento (un número por evento)
# ---------------------------------------------------------------------------
def make_labels(n_events, label_value):
    labels = np.zeros(n_events, dtype=[("flavour_label", "i4")])
    labels["flavour_label"] = label_value
    return labels


# ---------------------------------------------------------------------------
# PASO 6: juntar una parte (train, val, test o rest) de varios procesos
# ---------------------------------------------------------------------------
def gather(procs, split):
    parts = {"tracks": [], "labels": [], "jets": [], "process": []}
    for p in procs:
        idx = p["idx"][split]
        parts["tracks"].append(p["tracks"][idx])
        parts["labels"].append(p["labels"][idx])
        parts["jets"].append(p["jets"][idx])
        parts["process"].append(p["process"][idx])
    return {k: np.concatenate(v) for k, v in parts.items()}


def shuffle(data, rng):
    order = rng.permutation(len(data["labels"]))  # MISMO orden para todos los arrays
    return {k: v[order] for k, v in data.items()}


# ---------------------------------------------------------------------------
# PASO 7: escribir un archivo .h5
# ---------------------------------------------------------------------------
def write_h5(path, datasets):
    with h5py.File(path, "w") as f:
        for name, array in datasets.items():
            f.create_dataset(name, data=array, compression="lzf")
    print(f"  escrito {path}: " + ", ".join(f"{k} {v.shape}" for k, v in datasets.items()))


def write_eval_h5(path, data):
    """Formato de test/rest: label + tracks + Jets de Delphes + proceso."""
    write_h5(path, {LABEL_OUT: data["labels"], TRACKS_OUT: data["tracks"],
                    JETS_OUT: data["jets"], "process": data["process"]})


# ---------------------------------------------------------------------------
# PASO 8: norm_dict (media y desvío de cada variable, solo tracks válidos de train)
# ---------------------------------------------------------------------------
def make_norm_dict(tracks_train):
    valid = tracks_train["valid"]
    norm = {}
    for field in tracks_train.dtype.names:
        if field == "valid":
            continue
        values = tracks_train[field][valid].astype(np.float64)
        std = float(values.std())
        if std == 0:
            std = 1.0  # Salt no acepta std = 0
        norm[field] = {"mean": float(values.mean()), "std": std}
    return {TRACKS_OUT: norm}


# ---------------------------------------------------------------------------
# PASO 9: class_dict (pesos de clase, solo con train)
# ---------------------------------------------------------------------------
def make_class_dict(labels_train):
    n_sig = int(np.sum(labels_train["flavour_label"] == SIGNAL_LABEL))
    n_bkg = int(np.sum(labels_train["flavour_label"] == BACKGROUND_LABEL))
    n_tot = n_sig + n_bkg
    weights = [n_tot / (2 * n_sig), n_tot / (2 * n_bkg)]  # orden: [señal, fondo]
    return {LABEL_OUT: {"flavour_label": weights}}


# ---------------------------------------------------------------------------
# PASO 10: resumen de la separación (split_summary.yaml en la carpeta de salida)
# ---------------------------------------------------------------------------
def write_summary(path, args, modo, procs):
    summary = {
        "seed": args.seed,
        "modo": modo,
        "fracciones": {
            "train": args.frac_train,
            "val": args.frac_val,
            "test": round(1 - args.frac_train - args.frac_val, 10),
        },
        "procesos": {},
        "totales": {},
    }

    for p in procs:
        entry = {
            "rutas": list(p["rutas"]),
            "eventos_leidos": int(len(p["tracks"])),
            "eventos_usados": int(sum(len(p["idx"][s]) for s in ("train", "val", "test"))),
        }
        for split in ("train", "val", "test", "rest"):
            entry[split] = int(len(p["idx"][split]))
        entry["archivo_rest"] = p["rest_file"] if len(p["idx"]["rest"]) else None
        summary["procesos"][f"{p['numero']}_{p['nombre']}"] = entry

    for split in ("train", "val", "test", "rest"):
        n_s = int(len(procs[0]["idx"][split]))
        n_b = int(sum(len(p["idx"][split]) for p in procs[1:]))
        summary["totales"][split] = {"senal": n_s, "fondo": n_b, "total": n_s + n_b}

    with open(path, "w") as f:
        yaml.safe_dump(summary, f, sort_keys=False, allow_unicode=True)
    print(f"  escrito {path}")


# ---------------------------------------------------------------------------
# PROGRAMA PRINCIPAL
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--signal", required=True, nargs="+",
        help="una o más rutas/patrones de señal (se juntan todas como una sola señal)",
    )
    parser.add_argument(
        "--background", required=True, nargs="+", action="append",
        help="repetir una vez por proceso de fondo; cada uno con una o más rutas/patrones",
    )
    parser.add_argument(
        "--n-signal", type=int, default=None,
        help="eventos de señal a usar (-1 = todos). Va junto con --n-background",
    )
    parser.add_argument(
        "--n-background", type=int, nargs="+", default=None,
        help="eventos a usar de cada fondo, en el orden de los --background (-1 = todos)",
    )
    parser.add_argument(
        "--no-balance", action="store_true",
        help="no balancear: usa todos los eventos de señal y de cada fondo",
    )
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--frac-train", type=float, default=0.8)
    parser.add_argument("--frac-val", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # chequeos de los argumentos (antes de leer nada)
    if args.frac_train + args.frac_val >= 1:
        parser.error("--frac-train + --frac-val tiene que ser menor que 1 (el resto es test)")
    if (args.n_signal is None) != (args.n_background is None):
        parser.error("--n-signal y --n-background van juntos")
    if args.n_background is not None and len(args.n_background) != len(args.background):
        parser.error(f"--n-background tiene {len(args.n_background)} valores pero hay "
                     f"{len(args.background)} --background")
    if args.n_signal is not None and args.no_balance:
        print("AVISO: con --n-signal/--n-background se ignora --no-balance")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # PASO 1: leer señal (proceso 0) y cada fondo (procesos 1, 2, ...)
    procs = []
    print(f"Leyendo señal: {' '.join(args.signal)}")
    tracks, jets = read_process(args.signal)
    procs.append({"numero": 0, "nombre": "senal", "rutas": args.signal, "label": SIGNAL_LABEL,
                  "tracks": tracks, "jets": jets, "rest_file": "pp_output_rest_signal.h5"})
    for number, patterns in enumerate(args.background, start=1):
        print(f"Leyendo fondo {number}: {' '.join(patterns)}")
        tracks, jets = read_process(patterns)
        procs.append({"numero": number, "nombre": "fondo", "rutas": patterns, "label": BACKGROUND_LABEL,
                      "tracks": tracks, "jets": jets, "rest_file": f"pp_output_rest_bkg{number}.h5"})

    # todos los procesos tienen que tener los mismos campos de tracks
    ref = procs[0]["tracks"]
    for p in procs[1:]:
        if p["tracks"].dtype != ref.dtype or p["tracks"].shape[1:] != ref.shape[1:]:
            raise ValueError(f"Los tracks del fondo {p['numero']} no tienen la misma estructura que la señal")

    # PASO 2: cuántos eventos usar de cada proceso
    n_avail = [len(p["tracks"]) for p in procs]
    n_use, modo = choose_counts(n_avail, args)
    print(f"\nModo: {modo}")
    for p, a, u in zip(procs, n_avail, n_use):
        print(f"  proceso {p['numero']} ({p['nombre']}): {u:,} de {a:,} eventos")

    # PASOS 3, 4 y 5: separar, preparar tracks y crear labels de cada proceso
    for p, u in zip(procs, n_use):
        n = len(p["tracks"])
        p["idx"] = pick_events(n, u, args.frac_train, args.frac_val, rng)
        p["tracks"] = prepare_tracks(p["tracks"])
        p["labels"] = make_labels(n, p["label"])
        p["process"] = np.full(n, p["numero"], dtype="i4")

    # PASO 6: juntar procesos (train y val mezclados; test y rest en orden)
    train = shuffle(gather(procs, "train"), rng)
    val = shuffle(gather(procs, "val"), rng)
    test_sig = gather(procs[:1], "test")
    test_bkg = gather(procs[1:], "test")

    # PASO 7: escribir
    print("\nEscribiendo archivos...")
    write_h5(outdir / "pp_output_train.h5", {LABEL_OUT: train["labels"], TRACKS_OUT: train["tracks"]})
    write_h5(outdir / "pp_output_val.h5", {LABEL_OUT: val["labels"], TRACKS_OUT: val["tracks"]})
    write_eval_h5(outdir / "pp_output_test_signal.h5", test_sig)
    write_eval_h5(outdir / "pp_output_test_background.h5", test_bkg)
    for p in procs:                               # un archivo 'rest' por proceso (si sobran eventos)
        if len(p["idx"]["rest"]) > 0:
            write_eval_h5(outdir / p["rest_file"], gather([p], "rest"))

    # PASOS 8 y 9
    with open(outdir / "norm_dict.yaml", "w") as f:
        yaml.safe_dump(make_norm_dict(train["tracks"]), f, sort_keys=False)
    with open(outdir / "class_dict.yaml", "w") as f:
        yaml.safe_dump(make_class_dict(train["labels"]), f)

    # PASO 10
    write_summary(outdir / "split_summary.yaml", args, modo, procs)

    # Resumen en pantalla
    print(f"\n{'proceso':<12} {'train':>10} {'val':>10} {'test':>10} {'rest':>10}")
    for p in procs:
        name = f"{p['numero']} {p['nombre']}"
        n = [len(p["idx"][s]) for s in ("train", "val", "test", "rest")]
        print(f"{name:<12} {n[0]:>10,} {n[1]:>10,} {n[2]:>10,} {n[3]:>10,}")


if __name__ == "__main__":
    main()
