#!/usr/bin/env python3
"""
h5_spliter.py  (varias rutas de señal + varios fondos, con TODAS las tablas del dumper)

Toma los .h5 de señal y de fondo generados por h5_dumper.py y arma los archivos
para Salt. Se guardan TODAS las tablas que haya en los .h5 de entrada (tracks,
leptones, Jets de Delphes, ...), en todos los archivos de salida:

  pp_output_train.h5            -> label + todas las tablas
  pp_output_val.h5              -> label + todas las tablas
  pp_output_test_signal.h5      -> label + todas las tablas + process
  pp_output_test_background.h5  -> label + todas las tablas + process
  pp_output_rest_signal.h5      -> eventos de señal que NO se usaron (formato de test)
  pp_output_rest_bkgN.h5        -> eventos del fondo N que NO se usaron (uno por fondo)
  norm_dict.yaml                -> media y desvío de cada variable de cada tabla (solo train)
  class_dict.yaml               -> pesos de clase (solo train)
  split_summary.yaml            -> eventos por proceso en train / val / test / rest

Nombres de las tablas en la salida:
  - se mantiene el nombre que les dio el dumper (p.ej. 'tracks', 'electrons', 'muons')
  - excepción: 'Jets' se guarda como 'delphes_jets', para no chocar con el dataset
    'jets' que usa Salt para el label (ver RENAME abajo)

Cada tabla vectorial (n_eventos, n_lugares) se prepara igual que los tracks:
  - se agrega el campo 'valid' (True = objeto real, False = relleno)
  - los NaN del relleno pasan a 0
  - los objetos de cada evento se ordenan por PT, de mayor a menor
Así cualquier tabla se puede usar como input de Salt agregándola en el .yaml
(input_map, variables y num_inputs). Las que no se pongan ahí, Salt las ignora.

Uso:
  python h5_spliter.py \
      --signal 'sig_carpetaA/*.h5' 'sig_carpetaB/*.h5' \
      --background 'ttH/*.h5' \
      --background 'ttZ/*.h5' \
      --background 'ttW_v1/*.h5' 'ttW_v2/*.h5' \
      --n-signal 500000 --n-background 280000 30000 190000 \
      --outdir salida/

  --signal       : una o más rutas/patrones. TODAS se juntan como una única señal.
  --background   : se repite una vez por proceso de fondo. Cada aparición es un
                   proceso distinto y puede llevar una o más rutas/patrones.
  --n-signal     : cuántos eventos de señal usar (-1 = todos).
  --n-background : cuántos eventos usar de cada fondo, en el orden de los --background
                   (-1 = todos los de ese fondo).

Cuántos eventos se usan de cada proceso (se elige UNO de estos modos):
  - manual (--n-signal y --n-background): las cantidades que se pasan.
  - balance (por defecto): n_keep = eventos del fondo más chico; se toman n_keep
    de cada fondo y (cantidad de fondos) x n_keep de señal.
  - --no-balance: todos los eventos de cada proceso.

Cada proceso se separa POR SEPARADO en train / val / test, así cada archivo mantiene
la proporción entre procesos. En test y rest se agrega 'process'
(0 = señal, 1, 2, 3... = cada fondo, en el orden de los --background).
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
TRACKS = "tracks"           # tabla obligatoria (es el input principal de Salt)
LABEL_OUT = "jets"          # así lo lee Salt (global_object: jets, labels: jets: flavour_label)
RENAME = {"Jets": "delphes_jets"}   # tablas que cambian de nombre en la salida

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
# PASO 1a: preparar UNA tabla
#   - tabla vectorial (n_eventos, n_lugares): agrega 'valid', NaN -> 0 y ordena por PT
#   - tabla global (n_eventos,): solo NaN -> 0
# ---------------------------------------------------------------------------
def prepare_table(table):
    names = table.dtype.names

    # tabla global: una fila por evento
    if table.ndim == 1:
        out = table.copy()
        for field in names:
            column = out[field]
            if np.issubdtype(column.dtype, np.floating):
                column[~np.isfinite(column)] = 0
        return out

    # 1a-1. nuevo array con los mismos campos + 'valid' (si no lo tiene ya)
    if "valid" in names:
        out = table.copy()
    else:
        out = np.zeros(table.shape, dtype=table.dtype.descr + [("valid", "?")])
        for field in names:
            out[field] = table[field]

        # 1a-2. el dumper rellena con NaN los lugares vacíos: un objeto es real si su
        #       PT es finito (si la tabla no tiene PT, se usa el primer campo float)
        ref = "PT" if "PT" in names else next(
            (n for n in names if np.issubdtype(table.dtype[n], np.floating)), None)
        if ref is None:
            raise ValueError(f"La tabla con campos {names} no tiene ningún campo float para definir 'valid'")
        out["valid"] = np.isfinite(table[ref])

    # 1a-3. NaN -> 0 en todas las variables float
    for field in out.dtype.names:
        column = out[field]
        if np.issubdtype(column.dtype, np.floating):
            column[~np.isfinite(column)] = 0

    # 1a-4. ordenar por PT descendente (el relleno queda al final)
    if "PT" in out.dtype.names:
        pt_for_sorting = np.where(out["valid"], out["PT"], -np.inf)
        order = np.argsort(-pt_for_sorting, axis=1, kind="stable")
        out = np.take_along_axis(out, order, axis=1)
    return out


# ---------------------------------------------------------------------------
# PASO 1b: llevar varias versiones de una misma tabla a un dtype común
#   Si un campo es int en un archivo y float en otro (p.ej. BTag, según si el
#   primer evento tenía jets), se usa el tipo que contiene a ambos.
#   Si cambian los NOMBRES de los campos o la cantidad de lugares, es un error.
# ---------------------------------------------------------------------------
def harmonize(arrays, table_name, sources):
    ref = arrays[0]
    for arr, src in zip(arrays, sources):
        if arr.dtype.names != ref.dtype.names:
            raise ValueError(f"Tabla '{table_name}': {src} tiene los campos {arr.dtype.names}, "
                             f"pero {sources[0]} tiene {ref.dtype.names}. Usá el mismo config del dumper.")
        if arr.shape[1:] != ref.shape[1:]:
            raise ValueError(f"Tabla '{table_name}': {src} tiene forma {arr.shape[1:]} por evento, "
                             f"pero {sources[0]} tiene {ref.shape[1:]} (n_rows distinto en el config del dumper).")

    common = np.dtype([
        (name, np.result_type(*[arr.dtype[name] for arr in arrays]))
        for name in ref.dtype.names
    ])
    out = []
    for arr, src in zip(arrays, sources):
        if arr.dtype != common:
            print(f"  AVISO: tabla '{table_name}' de {src}: se convierte {arr.dtype} -> {common}")
            arr = arr.astype(common)
        out.append(arr)
    return out


# ---------------------------------------------------------------------------
# PASO 1c: leer todos los archivos de un proceso
#   Devuelve un dict {nombre_de_tabla_en_la_salida: array} con todas las tablas,
#   ya preparadas y concatenadas.
# ---------------------------------------------------------------------------
def read_process(patterns):
    files = find_files(patterns)

    per_file = []                                 # una entrada por archivo: {tabla: array}
    for name in files:
        with h5py.File(name, "r") as f:
            tables = {RENAME.get(k, k): prepare_table(f[k][:]) for k in f.keys()}
        if TRACKS not in tables:
            raise KeyError(f"{name} no tiene la tabla '{TRACKS}'")
        per_file.append(tables)
        print(f"  leído {name}: {len(tables[TRACKS]):,} eventos  | tablas: {', '.join(tables)}")

    # todos los archivos tienen que tener las mismas tablas
    ref_names = set(per_file[0])
    for name, tables in zip(files, per_file):
        if set(tables) != ref_names:
            raise ValueError(f"{name} tiene las tablas {sorted(tables)}, pero {files[0]} tiene "
                             f"{sorted(ref_names)}. Usá el mismo config del dumper.")

    out = {}
    for table_name in per_file[0]:
        arrays = harmonize([t[table_name] for t in per_file], table_name, files)
        out[table_name] = np.concatenate(arrays)
    return out


# ---------------------------------------------------------------------------
# PASO 2: decidir cuántos eventos usar de cada proceso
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
# PASO 4: crear el label de cada evento (un número por evento)
# ---------------------------------------------------------------------------
def make_labels(n_events, label_value):
    labels = np.zeros(n_events, dtype=[("flavour_label", "i4")])
    labels["flavour_label"] = label_value
    return labels


# ---------------------------------------------------------------------------
# PASO 5: juntar una parte (train, val, test o rest) de varios procesos
#   devuelve {"labels": ..., "process": ..., "tables": {nombre: array}}
# ---------------------------------------------------------------------------
def gather(procs, split):
    labels, process = [], []
    tables = {name: [] for name in procs[0]["tables"]}
    for p in procs:
        idx = p["idx"][split]
        labels.append(p["labels"][idx])
        process.append(p["process"][idx])
        for name in tables:
            tables[name].append(p["tables"][name][idx])
    return {
        "labels": np.concatenate(labels),
        "process": np.concatenate(process),
        "tables": {name: np.concatenate(arrs) for name, arrs in tables.items()},
    }


def shuffle(data, rng):
    order = rng.permutation(len(data["labels"]))  # MISMO orden para todos los arrays
    return {
        "labels": data["labels"][order],
        "process": data["process"][order],
        "tables": {name: arr[order] for name, arr in data["tables"].items()},
    }


# ---------------------------------------------------------------------------
# PASO 6: escribir un archivo .h5
# ---------------------------------------------------------------------------
def write_h5(path, data, with_process):
    datasets = {LABEL_OUT: data["labels"], **data["tables"]}
    if with_process:
        datasets["process"] = data["process"]
    with h5py.File(path, "w") as f:
        for name, array in datasets.items():
            f.create_dataset(name, data=array, compression="lzf")
    print(f"  escrito {path}: " + ", ".join(f"{k} {v.shape}" for k, v in datasets.items()))


# ---------------------------------------------------------------------------
# PASO 7: norm_dict (media y desvío de cada variable de cada tabla vectorial,
#         solo con los objetos válidos de train)
# ---------------------------------------------------------------------------
def make_norm_dict(tables_train):
    norm_all = {}
    for table_name, table in tables_train.items():
        if table.ndim != 2:                       # tablas globales: no son inputs de Salt aquí
            continue
        valid = table["valid"]
        norm = {}
        for field in table.dtype.names:
            if field == "valid":
                continue
            values = table[field][valid].astype(np.float64)
            if values.size == 0:                  # ningún objeto real en train
                mean, std = 0.0, 1.0
            else:
                mean, std = float(values.mean()), float(values.std())
            if std == 0:
                std = 1.0                         # Salt no acepta std = 0
            norm[field] = {"mean": mean, "std": std}
        norm_all[table_name] = norm
    return norm_all


# ---------------------------------------------------------------------------
# PASO 8: class_dict (pesos de clase, solo con train)
# ---------------------------------------------------------------------------
def make_class_dict(labels_train):
    n_sig = int(np.sum(labels_train["flavour_label"] == SIGNAL_LABEL))
    n_bkg = int(np.sum(labels_train["flavour_label"] == BACKGROUND_LABEL))
    n_tot = n_sig + n_bkg
    weights = [n_tot / (2 * n_sig), n_tot / (2 * n_bkg)]  # orden: [señal, fondo]
    return {LABEL_OUT: {"flavour_label": weights}}


# ---------------------------------------------------------------------------
# PASO 9: resumen de la separación (split_summary.yaml en la carpeta de salida)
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
        "tablas": {name: list(arr.dtype.names) for name, arr in procs[0]["tables"].items()},
        "procesos": {},
        "totales": {},
    }

    for p in procs:
        entry = {
            "rutas": list(p["rutas"]),
            "eventos_leidos": int(p["n"]),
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
    procs.append({"numero": 0, "nombre": "senal", "rutas": args.signal, "label": SIGNAL_LABEL,
                  "tables": read_process(args.signal), "rest_file": "pp_output_rest_signal.h5"})
    for number, patterns in enumerate(args.background, start=1):
        print(f"Leyendo fondo {number}: {' '.join(patterns)}")
        procs.append({"numero": number, "nombre": "fondo", "rutas": patterns, "label": BACKGROUND_LABEL,
                      "tables": read_process(patterns), "rest_file": f"pp_output_rest_bkg{number}.h5"})

    # todos los procesos tienen que tener las mismas tablas, con la misma estructura
    ref_names = set(procs[0]["tables"])
    for p in procs[1:]:
        if set(p["tables"]) != ref_names:
            raise ValueError(f"El fondo {p['numero']} tiene las tablas {sorted(p['tables'])}, pero la señal "
                             f"tiene {sorted(ref_names)}. Usá el mismo config del dumper.")
    sources = [f"proceso {p['numero']}" for p in procs]
    for table_name in procs[0]["tables"]:
        arrays = harmonize([p["tables"][table_name] for p in procs], table_name, sources)
        for p, arr in zip(procs, arrays):
            p["tables"][table_name] = arr

    print("\nTablas que se guardan en todos los archivos:")
    for name, arr in procs[0]["tables"].items():
        print(f"  {name:<15} forma por evento {arr.shape[1:]}  campos: {', '.join(arr.dtype.names)}")

    # PASO 2: cuántos eventos usar de cada proceso
    n_avail = [len(p["tables"][TRACKS]) for p in procs]
    n_use, modo = choose_counts(n_avail, args)
    print(f"\nModo: {modo}")
    for p, a, u in zip(procs, n_avail, n_use):
        print(f"  proceso {p['numero']} ({p['nombre']}): {u:,} de {a:,} eventos")

    # PASOS 3 y 4: separar y crear labels de cada proceso
    for p, u in zip(procs, n_use):
        n = len(p["tables"][TRACKS])
        p["n"] = n
        p["idx"] = pick_events(n, u, args.frac_train, args.frac_val, rng)
        p["labels"] = make_labels(n, p["label"])
        p["process"] = np.full(n, p["numero"], dtype="i4")

    # PASO 5: juntar procesos (train y val mezclados; test y rest en orden)
    train = shuffle(gather(procs, "train"), rng)
    val = shuffle(gather(procs, "val"), rng)
    test_sig = gather(procs[:1], "test")
    test_bkg = gather(procs[1:], "test")

    # PASO 6: escribir
    print("\nEscribiendo archivos...")
    write_h5(outdir / "pp_output_train.h5", train, with_process=False)
    write_h5(outdir / "pp_output_val.h5", val, with_process=False)
    write_h5(outdir / "pp_output_test_signal.h5", test_sig, with_process=True)
    write_h5(outdir / "pp_output_test_background.h5", test_bkg, with_process=True)
    for p in procs:                               # un archivo 'rest' por proceso (si sobran eventos)
        if len(p["idx"]["rest"]) > 0:
            write_h5(outdir / p["rest_file"], gather([p], "rest"), with_process=True)

    # PASOS 7 y 8
    with open(outdir / "norm_dict.yaml", "w") as f:
        yaml.safe_dump(make_norm_dict(train["tables"]), f, sort_keys=False)
    with open(outdir / "class_dict.yaml", "w") as f:
        yaml.safe_dump(make_class_dict(train["labels"]), f)

    # PASO 9
    write_summary(outdir / "split_summary.yaml", args, modo, procs)

    # Resumen en pantalla
    print(f"\n{'proceso':<12} {'train':>10} {'val':>10} {'test':>10} {'rest':>10}")
    for p in procs:
        name = f"{p['numero']} {p['nombre']}"
        n = [len(p["idx"][s]) for s in ("train", "val", "test", "rest")]
        print(f"{name:<12} {n[0]:>10,} {n[1]:>10,} {n[2]:>10,} {n[3]:>10,}")


if __name__ == "__main__":
    main()
