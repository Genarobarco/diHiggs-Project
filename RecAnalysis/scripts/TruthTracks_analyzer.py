import uproot as up
import awkward as ak
import matplotlib.pyplot as plt
import vector as vec
import numpy as np
import pandas as pd
import glob
import os
import gc
from pathlib import Path
from scipy import stats as st
from matplotlib.ticker import MultipleLocator, FuncFormatter
from matplotlib.colors import LogNorm
import Functions as f

vec.register_awkward()

# ============================================================================
# ===                                                                      ===
# ===        Tracks de reconstruccion matcheados a los taus Truth          ===
# ===                                                                      ===
# ============================================================================
#
# Este script es la parte de ROOT_analyzer.py que usa la branch Particle. Lee los
# Tracks de nivel reconstruccion y los taus truth, y plotea unicamente las
# comparaciones entre los dos: cuantos tracks cae en el cono de cada tau, y como se
# distribuyen los tracks matcheados frente a todos los tracks.
#
# No se cargan las branches de Jet: aca no se usan, y son la mitad del volumen de
# reco. ROOT_analyzer.py se queda con todo lo que es solo reconstruccion.

# ============================================================================
# Parameters
# ============================================================================

saving_path = '/home/gbarco/DiHiggsProject/RecAnalysis/'
# saving_path = 'RecAnalysis/'

# MET Selection

MET_LowerBond = 100    # GeV

# Tracks preselection cuts
Pre_PT_track = 0      # GeV
Pre_eta_track = 2.5

Delphes = "HL-LHC"
Energy_label = "14TeV"
BenchMark = "BM500"
process = "gg-hh_pp-tth"

# Cross-sections and Branching Ratios

xs_signal = 6646.179    # ab

# BG1 = ttbarHj
   
bg1_xs_had = 17973.669      # ab (W decays to u d s c t b)
bg1_xs_semilep = 11481.687  # ab (W decays to u d s c)
bg1_xs_lep = 1833.643       # ab (W decays to e u)

# BG2 =  ttbar

bg2_xs_had = 230177964.000  # ab (W decays to u d s c t b) 
bg2_xs_lep = 5870589.240    # ab (W decays to ta)

# Cross-sections and Branching Ratios                                                                                                                                                                                                                                                                                                                                           
xs_signal = 6646.179    # ab                                                                                                                                                                                                                                                                                                                                                    
# BG1 = ttbarHj                                                                                                                                                                                                                                                                                                                                                                 
bg1_xs_had = 17973.669      # ab (W decays to u d s c t b)
bg1_xs_semilep = 11481.687  # ab (W decays to u d s c)
bg1_xs_lep = 1833.643       # ab (W decays to e u)                                                                                                                                                                                                                                                                                                                              

# BG 2 = ttbar

bg2_xs_had = 230.177964 * 1e6        # ab (W decays to u d s c b)
bg2_xs_sl = 226.4 * 1e6              # ab (W decays to u d s c b and e u ta)
bg2_xs_lep = 55.76 * 1e6             # ab (W decays to e u ta)

bg3_xs_semilep_NoTau = 150.93 * 1e6  # ab (W decays to u d s c b and  e u)
bg3_xs_lep_NoTau = 24.78 * 1e6       # ab (W decays to e u)                                                                                                                                                                                                                                                                                                                               
                                                                                                                                                                                                                                                                                                                                                                                
# Paths 
# Estructura de dos niveles:                                                                                                                                                                            
#   rutas = { "nombre de la muestra": { "subproceso": dict(patron=..., xs=...), ... } } 
# Cada subproceso se lee UNA sola vez. Los subprocesos de una misma key se concatenan
# en un unico array (asi truth y tracks ven la key como una muestra sola), y se guarda
# un indice por evento que dice de que subproceso vino, para poder separarlos en los                        
# plots de Jets

# xs: seccion eficaz matched, en ab, promediada sobre los .out con matched_xs.py.                               
#     Es lo que fija la mezcla fisica entre subprocesos. Si se pesara solo por el                                           
#     numero de eventos, la mezcla quedaria determinada por cuantos eventos se  
#     generaron de cada uno y no por la fisica.                                                                                                                                                                                                                                                                                                                                 
rutas = {
     "LQ - gg > hhj": {"BP500": dict(patron=["/mnt/R5/gbarco/BM500_gghhj_1800k/ROOTs/output_ggHH_bbtata_BP1_81_*_delphes_events.root",                                                                                                                  "/mnt/R5/gbarco/BM500_gghhj-3M/ROOTs/output_gg_hhj-3M_116_*_delphes_events.root"],
                                     xs=xs_signal),
                    },

    "BG1 - pp > tthj": {
        "leptonico": dict(patron="/mnt/R5/gbarco/pp_tthj_1800k/ROOTs/output_*_delphes_events.root",   
                             xs=bg1_xs_lep),
        "semi-lep": dict(patron="/mnt/R5/gbarco/pp_tthj-semilep/ROOTs/output_*_delphes_events.root",    
                             xs=bg1_xs_semilep),
        "hadronico": dict(patron="/mnt/R5/gbarco/pp_tthj-had/ROOTs/output_*_delphes_events.root",    
                             xs=bg1_xs_had),
                    },

    "BG2 - pp > ttbar": {
        "leptonico": dict(patron="/mnt/R5/gbarco/pp_ttbar-lep/ROOTs/output_*_delphes_events.root",
                            xs=bg2_xs_lep),
        "semi-lep": dict(patron="/mnt/R5/gbarco/pp_ttbar-semilep/ROOTs/output_*_delphes_events.root",
                            xs=bg2_xs_sl),
        "hadronico": dict(patron="/mnt/R5/gbarco/pp_ttbar-had_Matched_4M/ROOTs/output_*_delphes_events.root",
                            xs=bg2_xs_had),
                    }, 


#    "BG3 - pp > ttbar - NoTau": {
#        "leptonico": dict(patron="/mnt/R5/gbarco/pp_ttbar-lep-NoTau/ROOTs/output_*_delphes_events.root", 
#                             xs=bg3_xs_lep_NoTau),
#        "semi-lep": dict(patron="/mnt/R5/gbarco/pp_ttbar-semilep-NoTau/ROOTs/output_*_delphes_events.root",
#                             xs=bg3_xs_semilep_NoTau),
#        "hadronico": dict(patron="/mnt/R5/gbarco/pp_ttbar-had_Matched_4M/ROOTs/output_*_delphes_events.root",
#                             xs=bg2_xs_had),                                                                                                             
#     },
}
# ============================================================================
# Data Loading
# ============================================================================

print('Loading Data...')

data_to_analyse = f"{Delphes}_{Energy_label}_{BenchMark}_{process}"

# Solo los Tracks y el MET: las branches de Jet no se usan en este script.
reco_keys = ["MissingET.MET",
             "Track.PT", "Track.Eta", "Track.Phi", "Track.DZ", "Track.D0", "Track.Charge"]

truth_keys = ["Particle.PID", "Particle.Status",
              "Particle.Px", "Particle.Py", "Particle.Pz", "Particle.E",
              "Particle.X", "Particle.Y", "Particle.Z"]

def _archivos(paths):
    """Expande los patrones a una lista concreta y ordenada de archivos."""
    salida = []
    for p in ([paths] if isinstance(paths, str) else paths):
        hits = sorted(glob.glob(p))
        if not hits:
            raise FileNotFoundError(f"Ningun archivo matchea: {p}")
        salida += hits
    return salida


STEP_SIZE = "500 MB"     # tamanio del lote de lectura de up.iterate

# FIX: step_size estaba en "10000 MB", o sea 10 GB por lote, lo que anula el chunking
#      y vuelve a cargar la branch Particle entera en memoria.
def taus_del_lote(batch):
    """De un lote, conserva solo los taus (status 2), con su cuadrivector cartesiano
    y su vertice. Es lo que achica la branch Particle: entra entera en el lote y sale
    reducida a dos o tres taus por evento."""
    es_tau = (abs(batch["Particle.PID"]) == 15) & (batch["Particle.Status"] == 2)
    # ak.to_packed es lo que hace efectiva la reduccion: sin el, el zip queda como una
    # vista que retiene los buffers de la branch Particle completa del lote, que es
    # justamente lo que se quiere soltar.
    return ak.to_packed(ak.zip({
        "px":  batch["Particle.Px"][es_tau],
        "py":  batch["Particle.Py"][es_tau],
        "pz":  batch["Particle.Pz"][es_tau],
        "E":   batch["Particle.E"][es_tau],
        "pid": batch["Particle.PID"][es_tau],
        "status": batch["Particle.Status"][es_tau],
        "vx":  batch["Particle.X"][es_tau],
        "vy":  batch["Particle.Y"][es_tau],
        "vz":  batch["Particle.Z"][es_tau],
    }, with_name="Momentum4D"))


# NUEVO: reco y truth se leen en UNA sola pasada (antes eran dos up.iterate sobre los
#        mismos archivos), y el corte de MET se aplica DENTRO del loop de lotes.
#
#        up.iterate por si solo acota el buffer de lectura, pero no lo que queda
#        residente: si se concatenan todos los lotes, el array final sigue siendo el
#        total de eventos generados. Cortando adentro, lo unico que sobrevive al loop
#        son los eventos que pasan MET.
#
#        Leer las dos cosas juntas ademas garantiza que la mascara de MET se aplique
#        exactamente a los mismos eventos en reco y en truth, sin depender de que los
#        dos recorridos partan los archivos igual.
def data_loader(rutas, MET_LowerBond=MET_LowerBond, step_size=STEP_SIZE):
    """Lee cada subproceso por lotes, corta en MET y concatena los de una misma key.

    Devuelve:
      reco[key]       -> branches de reco de los eventos que PASAN el corte de MET
      truth[key]      -> taus truth de esos mismos eventos
      origen[key]     -> indice de subproceso de todos los eventos generados
      orig_MET[key]   -> indice de subproceso de los eventos que pasan el corte
      subnombres[key] -> lista de nombres de subproceso, en el orden de ese indice
      xs_sub[key]     -> lista de secciones eficaces, en el mismo orden
    """
    reco, truth, origen, orig_MET, subnombres, xs_sub = {}, {}, {}, {}, {}, {}

    for k, subs in rutas.items():

        subnombres[k] = list(subs.keys())
        xs_sub[k]     = np.array([subs[n]["xs"] for n in subnombres[k]], dtype=float)

        partes_reco, partes_truth, etiq_gen, etiq_met = [], [], [], []

        for i, nombre in enumerate(subnombres[k]):
            archivos = _archivos(subs[nombre]["patron"])
            n_gen_sub, n_met_sub = 0, 0

            for batch in up.iterate([f"{a}:Delphes" for a in archivos],
                                    reco_keys + truth_keys, step_size=step_size):

                etiq_gen.append(np.full(len(batch), i, dtype=np.int16))
                n_gen_sub += len(batch)

                # OJO: ak.to_packed no es opcional. batch[mascara] no copia los datos:
                # devuelve una vista que se queda con los buffers del lote ENTERO y le
                # agrega un indice. Sin empaquetar, cada trozo que se guarda arrastra
                # tambien los eventos descartados y el corte no ahorra casi nada.
                sel = batch[f.MET_trigger(batch, MET_LowerBond)]
                partes_reco.append(ak.to_packed(sel[reco_keys]))
                partes_truth.append(taus_del_lote(sel))
                etiq_met.append(np.full(len(sel), i, dtype=np.int16))
                n_met_sub += len(sel)

                del sel

            gc.collect()
            acc = 100 * n_met_sub / n_gen_sub if n_gen_sub else 0.0
            print(f"   {k} / {nombre}: {len(archivos)} archivos, {n_gen_sub:,} eventos generados, "
                  f"{n_met_sub:,} pasan MET ({acc:.2f}%), xs = {subs[nombre]['xs']:.1f} ab")

        reco[k]     = ak.concatenate(partes_reco)
        truth[k]    = ak.concatenate(partes_truth)
        origen[k]   = np.concatenate(etiq_gen)
        orig_MET[k] = np.concatenate(etiq_met)

        assert len(reco[k]) == len(truth[k]), \
            f"{k}: reco {len(reco[k])} != truth {len(truth[k])}"

        del partes_reco, partes_truth, etiq_gen, etiq_met
        gc.collect()

        print(f"{k}: {len(origen[k]):,} eventos generados, {len(reco[k]):,} pasan MET")

    return reco, truth, origen, orig_MET, subnombres, xs_sub

all_data, truth_taus, origen, orig_MET, subnombres, xs_sub = data_loader(rutas)


# Peso crudo por subproceso: xs_s / N_s(generados). Es lo que hace que la mezcla entre
# subprocesos sea la de las secciones eficaces y no la de cuantos eventos se generaron.
# No esta normalizado: cada plot lo normaliza sobre la poblacion que efectivamente
# dibuja, para que las curvas de los subprocesos sumen exactamente la curva total.

W_SUB = {}
for key in origen:
    N_gen = np.array([np.sum(origen[key] == i) for i in range(len(xs_sub[key]))], dtype=float)
    W_SUB[key] = xs_sub[key] / np.where(N_gen > 0, N_gen, 1.0)


def peso_fisico(key, origen_arr):
    """Pesos normalizados a 1 sobre los eventos que recibe, con la mezcla de xs."""
    w = W_SUB[key][origen_arr]
    s = w.sum()
    return w / s if s else w


# Un color por key y un estilo de linea por subproceso.
COLOR_KEY = {key: c for key, c in zip(rutas.keys(),
                                      plt.rcParams["axes.prop_cycle"].by_key()["color"])}
ESTILO_SUB = ["--", ":", "-.", (0, (3, 1, 1, 1))]

LW_TOTAL = 2.4     # grosor de la curva total de cada key
LW_SUB   = 1.8     # grosor de las curvas de cada subproceso


def por_subproceso(key, orig_arr, w_arr):
    """Itera (nombre, mascara, pesos, estilo) sobre los subprocesos de una key."""
    for i, nombre in enumerate(subnombres[key]):
        m = (orig_arr == i)
        yield nombre, m, w_arr[m], ESTILO_SUB[i % len(ESTILO_SUB)]


Global_folder_path = f'{saving_path}/{data_to_analyse}'

f.print_sample_info(Delphes, Energy_label, BenchMark, process, data_to_analyse)

os.makedirs(Global_folder_path, exist_ok=True)

SubFolder_TruthMatch = f"{Global_folder_path}/TruthMatch/MET{MET_LowerBond}_PT{Pre_PT_track}_Eta{Pre_eta_track}"

os.makedirs(SubFolder_TruthMatch, exist_ok=True)

Data_text_ID_tracks = ("BenchMark: " f"{BenchMark}" "\n"
                    f"Process: {process}" "\n"
                    fr"Delphes: {Delphes}" "\n"
                    r"$\sqrt{s}$" f" = {Energy_label}" "\n"
                    fr"MET > {MET_LowerBond} GeV" "\n"
                    fr"$p_T$ > {Pre_PT_track} GeV" "\n"
                    rf"$|\eta| < {Pre_eta_track}$")


# ============================================================================
# Tracks & Truth taus construction
# ============================================================================

print('Building Tracks and Truth taus')

# f.Selected_data arma jets y tracks a la vez, y necesita las branches de Jet. Aca solo
# hacen falta los tracks, asi que se arma la version de tracks sola con las mismas
# funciones de Functions.py.
def tracks_seleccionados(data, MET_LB, PT_LB_tracks, Eta_AB_tracks):
    MET_mask = f.MET_trigger(data, MET_LB)
    data_selected = data[MET_mask]

    tracks = ak.zip({"pt": data_selected["Track.PT"], "eta": data_selected["Track.Eta"],
                     "phi": data_selected["Track.Phi"],
                     "mass": ak.zeros_like(data_selected["Track.PT"]),
                     "charge": f.campo_o_ceros(data_selected, "Track.Charge"),
                     "d0":  data_selected["Track.D0"],
                     "dz":  data_selected["Track.DZ"]},
                    with_name="Momentum4D")

    return tracks[f.preselection_cut(tracks, PT_LB_tracks, Eta_AB_tracks)], MET_mask


# NUEVO: el corte de MET ya se aplico en el loader, sobre reco y truth a la vez, asi
#        que gen y orig_MET salen directo. El corte que vuelve a hacer
#        tracks_seleccionados es idempotente y por eso su mascara se descarta; el
#        assert deja constancia de que efectivamente pasan todos.
def build_objects(data, truth, MET_LowerBond, Pre_PT_track, Pre_eta_track):
    tracks, gen = {}, {}
    for key, d in data.items():
        tracks[key], MET_mask = tracks_seleccionados(
            d, MET_LowerBond, Pre_PT_track, Pre_eta_track)
        assert ak.all(MET_mask), f"{key}: el corte de MET del loader no fue idempotente"
        gen[key] = truth[key]
    return tracks, gen

tracks, gen = build_objects(all_data, truth_taus, MET_LowerBond,
                            Pre_PT_track, Pre_eta_track)

# NUEVO: las branches crudas y la coleccion de taus sin recortar no se usan mas: de
#        aca en adelante todo sale de tracks, gen y origen.
del all_data, truth_taus
gc.collect()


# ============================================================================
# Pesos de eventos y de tracks
# ============================================================================

# El peso de un EVENTO es W_SUB[subproceso] = xs_s / N_gen_s: la mezcla entre
# subprocesos queda fijada por las secciones eficaces y la suma sobre los eventos que
# sobreviven a un corte da xs_s * eficiencia_s, que es el rinde esperado.
#
# El peso de un TRACK es el peso de SU EVENTO, repetido en cada uno de sus tracks. Asi
# la mezcla entre subprocesos a nivel track es xs_s * <n_tracks>_s, o sea que conserva
# la diferencia de multiplicidad entre canales. La alternativa (xs_s / N_tracks_s)
# cancelaria la multiplicidad y los canales entrarian solo por su xs, perdiendo
# justamente que un canal hadronico produce muchos mas tracks por evento que uno
# leptonico.

def total_tracks_por_subproceso(key, orig_eventos, n_por_evento):
    """Cantidad total de tracks de cada subproceso de una key."""
    return np.array([n_por_evento[orig_eventos == i].sum()
                     for i in range(len(xs_sub[key]))], dtype=float)


# Denominadores de la key: la suma de los pesos de evento y la suma de los pesos de
# track, los dos post corte de MET y sobre TODOS los tracks. Se calculan una vez para
# que cualquier subconjunto (matcheados, top-50) se dibuje como la fraccion que
# representa del total y no renormalizado a 1.
NORM_EV, NORM_TRK, N_TRK_SUB = {}, {}, {}

for key in tracks:
    n_trk_ev = ak.to_numpy(ak.num(tracks[key], axis=1))
    N_TRK_SUB[key] = total_tracks_por_subproceso(key, orig_MET[key], n_trk_ev)
    NORM_EV[key]   = W_SUB[key][orig_MET[key]].sum()
    NORM_TRK[key]  = W_SUB[key][np.repeat(orig_MET[key], n_trk_ev)].sum()


def peso_ev(key, orig_eventos=None, propio=False):
    """Pesos por EVENTO, con la mezcla de xs.

    propio=False -> normaliza con el total de eventos post-MET de la key.
    propio=True  -> normaliza con su propia suma (equivale a density).
    """
    if orig_eventos is None:
        orig_eventos = orig_MET[key]
    w = W_SUB[key][orig_eventos]
    s = w.sum() if propio else NORM_EV[key]
    return w / s if s else w


def peso_trk(key, coleccion, orig_eventos=None, propio=False):
    """Pesos por TRACK: el peso del EVENTO, repetido en cada uno de sus tracks.

    coleccion: el array jagged que se va a aplanar y plotear. np.repeat usa su
               multiplicidad por evento, asi que la funcion sirve igual para todos los
               tracks o para cualquier subconjunto de ellos.
    orig_eventos: el indice de subproceso de los eventos de `coleccion`. Hay que pasarlo
               cuando la coleccion no tiene un evento por cada evento post-MET, que es
               el caso de todo lo que sale del matcheo (lleva la mascara `ok`).
    propio=False -> normaliza con el total de tracks de la key.
    propio=True  -> normaliza con su propia suma (equivale a density).
    """
    if orig_eventos is None:
        orig_eventos = orig_MET[key]
    n = ak.to_numpy(ak.num(coleccion, axis=1))
    w = W_SUB[key][np.repeat(orig_eventos, n)]
    s = w.sum() if propio else NORM_TRK[key]
    return w / s if s else w


def orig_de_ok(key, m):
    """Indice de subproceso de los eventos que sobreviven a la mascara `ok` del matcheo."""
    return orig_MET[key][ak.to_numpy(m["ok"])]


print('')
print('Tracks totales por subproceso (post corte de MET):')
for key in tracks:
    print(f'{key}:')
    for i, nombre in enumerate(subnombres[key]):
        n_ev   = int(np.sum(orig_MET[key] == i))
        n_trk  = int(N_TRK_SUB[key][i])
        aporte = 100 * W_SUB[key][i] * N_TRK_SUB[key][i] / NORM_TRK[key] if NORM_TRK[key] else 0.0
        print(f'   {nombre:<15} {n_trk:>12,} tracks en {n_ev:>9,} eventos '
              f'({(n_trk/n_ev if n_ev else 0):>6.1f} trk/ev)   aporte {aporte:>6.2f}%')
    print('')


W_MET = {key: peso_ev(key) for key in orig_MET}                # una entrada por evento post-MET
W_TRK = {key: peso_trk(key, tracks[key]) for key in tracks}    # una entrada por track


# ============================================================================
# Matching Tracks to Truth Taus
# ============================================================================


# ---- parámetros ----
DR_TAU   = 0.2    # radio del cono alrededor del tau truth
PT_TRACK = 1    # umbral mínimo de pT de los tracks [GeV]

print('')
print(f"Matching Tracks to Truth Taus with:")
print(f"DR < {DR_TAU} and pT > {PT_TRACK} GeV")
print('')

def match_tracks_to_truth_taus(gen_ev, tracks_ev, dr_tau=DR_TAU, pt_track=PT_TRACK):
    trk = tracks_ev[tracks_ev.pt > pt_track]

    t2 = gen_ev[(abs(gen_ev.pid) == 15) & (gen_ev.status == 2)]
    tm_all, tp_all = t2[t2.pid > 0], t2[t2.pid < 0]

    ok = (ak.num(tm_all, axis=1) >= 1) & (ak.num(tp_all, axis=1) >= 1)
    tm, tp, trk = tm_all[ok], tp_all[ok], trk[ok]

    # el tau del Higgs es el duro; los extra son secundarios del shower (hadrones B)
    # FIX: argmax con keepdims devuelve tipo opcional, y despues ak.to_numpy da un
    #      MaskedArray que rompe np.median con un warning. argsort + [:, 0] da el
    #      mismo objeto con el tipo limpio.
    taum = tm[ak.argsort(tm.pt, axis=1, ascending=False)][:, 0]
    taup = tp[ak.argsort(tp.pt, axis=1, ascending=False)][:, 0]

    en_m = taum.deltaR(trk) < dr_tau
    en_p = taup.deltaR(trk) < dr_tau

    return {"taum": taum, "taup": taup, "tracks": trk,
            "en_taum": en_m, "en_taup": en_p,
            "tracks_taum": trk[en_m], "tracks_taup": trk[en_p],
            "tracks_taus": trk[en_m | en_p],
            "n_m": ak.num(trk[en_m], axis=1),
            "n_p": ak.num(trk[en_p], axis=1),
            "ok": ok}

Tracks_truthTaus = {key: match_tracks_to_truth_taus(gen[key], tracks[key]) for key in gen}

# Pesos de los tracks matcheados. Los eventos son el subconjunto `ok`, asi que hay que
# pasarle el indice de subproceso recortado por esa mascara. El denominador sigue
# siendo el total de tracks de la key, de modo que la curva se lee como la fraccion de
# los tracks esperados que cae en el cono de un tau truth.
W_TRK_MAT = {key: peso_trk(key, m["tracks_taus"], orig_de_ok(key, m))
             for key, m in Tracks_truthTaus.items()}

# Pesos por EVENTO de los eventos que pasan el matcheo (para los plots de prongs).
W_EV_OK = {key: peso_ev(key, orig_de_ok(key, m))
           for key, m in Tracks_truthTaus.items()}

for key, m in Tracks_truthTaus.items():
    print(f"{key}: ok {ak.sum(m['ok'])}/{len(m['ok'])}  "
          f"prongs- {np.bincount(ak.to_numpy(m['n_m']), minlength=5)[:5]}  "
          f"prongs+ {np.bincount(ak.to_numpy(m['n_p']), minlength=5)[:5]}")

bines = np.arange(-0.5, 8.5, 1)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)

for ax, campo, lab in [(axes[0], "n_m", r"$\tau^-$ truth"),
                       (axes[1], "n_p", r"$\tau^+$ truth")]:
    for key, m in Tracks_truthTaus.items():
        a = ak.to_numpy(m[campo])
        ax.hist(a, bins=bines, histtype="step", linewidth=LW_TOTAL,
                weights=W_EV_OK[key], color=COLOR_KEY[key],
                label=f"{key}  (N={len(a)}, 1p {100*(a==1).mean():.0f}%, "
                      f"3p {100*(a==3).mean():.0f}%)")

        if len(subnombres[key]) > 1:
            for nombre, msk, w, ls in por_subproceso(key, orig_de_ok(key, m), W_EV_OK[key]):
                ax.hist(a[msk], bins=bines, histtype="step", linewidth=LW_SUB,
                        linestyle=ls, color=COLOR_KEY[key], weights=w,
                        label=f"   {nombre}")

    ax.text(0.97, 0.87, fr"$\Delta R < {DR_TAU}$, $p_T^{{track}} > {PT_TRACK}$ GeV",
         ha="right", va="top", fontsize=9, family="DejaVu Serif", transform=ax.transAxes)
    ax.set_title(lab, fontsize=13)
    ax.set_xlabel("Tracks en el cono")
    ax.set_xticks(range(0, 8))
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Fracción de eventos esperados")
axes[0].legend(fontsize=8, loc="upper right")

plt.tight_layout(rect=(0, 0, 1, 0.93))
plt.savefig(f"{SubFolder_TruthMatch}/Prongs_truth_matched.png", dpi=300)
plt.close()


# ============================================================================
# Eta, Phi and PT
# ============================================================================

print('Plotting Eta, Phi and PT Distributions of Tracks')

pt_data = {key: ak.to_numpy(ak.flatten(tracks[key].pt)) for key in tracks}
eta_data = {key: ak.to_numpy(ak.flatten(tracks[key].eta)) for key in tracks}
phi_data = {key: ak.to_numpy(ak.flatten(tracks[key].phi)) for key in tracks}

pt_data_taus = {key: ak.to_numpy(ak.flatten(Tracks_truthTaus[key]["tracks_taus"].pt)) for key in Tracks_truthTaus}
eta_data_taus = {key: ak.to_numpy(ak.flatten(Tracks_truthTaus[key]["tracks_taus"].eta)) for key in Tracks_truthTaus}
phi_data_taus = {key: ak.to_numpy(ak.flatten(Tracks_truthTaus[key]["tracks_taus"].phi)) for key in Tracks_truthTaus}

# limites

lim_inf_pt, lim_sup_pt, p_debajo_pt, p_dentro_pt, p_encima_pt = f.calculo_rangos(0, 100, list(pt_data.values()))
lim_inf_eta, lim_sup_eta, p_debajo_eta, p_dentro_eta, p_encima_eta = f.calculo_rangos(-5,5, list(eta_data.values()))
lim_inf_phi, lim_sup_phi, p_debajo_phi, p_dentro_phi, p_encima_phi = f.calculo_rangos(-3.2,3.2, list(phi_data.values()))

texto_pt = (f"Debajo de {lim_inf_pt} GeV : {p_debajo_pt:.2f}%\n"f"Dentro del rango : {p_dentro_pt:.2f}%\n"f"Encima de {lim_sup_pt} GeV : {p_encima_pt:.2f}%")
texto_eta = (f"Debajo de {lim_inf_eta}: {p_debajo_eta:.2f}%\n"f"Dentro del rango : {p_dentro_eta:.2f}%\n"f"Encima de {lim_sup_eta}: {p_encima_eta:.2f}%")
texto_phi = (f"Debajo de {lim_inf_phi}: {p_debajo_phi:.2f}%\n"f"Dentro del rango : {p_dentro_phi:.2f}%\n"f"Encima de {lim_sup_phi}: {p_encima_phi:.2f}%")

kw = dict(bins=50, histtype="step", linewidth=2)

fig, axes = plt.subplots(1, 3, figsize=(18,6), sharey=False)

for i, (key, pt) in enumerate(pt_data.items()):
        axes[0].hist(pt, range=(lim_inf_pt, lim_sup_pt), **kw, label=f"{key}-Tracks", weights=W_TRK[key], color=COLOR_KEY[key])
        axes[0].hist(pt_data_taus[key], range=(lim_inf_pt, lim_sup_pt), **kw, label=f"{key} Truth-Tau Tracks", weights=W_TRK_MAT[key], color=COLOR_KEY[key], linestyle="--")

for j, (key, eta) in enumerate(eta_data.items()):
        axes[1].hist(eta, range=(lim_inf_eta, lim_sup_eta), **kw, label=f"{key}-Tracks", weights=W_TRK[key], color=COLOR_KEY[key])
        axes[1].hist(eta_data_taus[key], range=(lim_inf_eta, lim_sup_eta), **kw, label=f"{key} Truth-Tau Tracks", weights=W_TRK_MAT[key], color=COLOR_KEY[key], linestyle="--")

for k, (key, phi) in enumerate(phi_data.items()):
        axes[2].hist(phi, range=(lim_inf_phi, lim_sup_phi), **kw, label=f"{key}-Tracks", weights=W_TRK[key], color=COLOR_KEY[key])
        axes[2].hist(phi_data_taus[key], range=(lim_inf_phi, lim_sup_phi), **kw, label=f"{key} Truth-Tau Tracks", weights=W_TRK_MAT[key], color=COLOR_KEY[key], linestyle="--")

axes[0].text(0.98, 0.97,texto_pt,transform=axes[0].transAxes,ha="right",va="top",bbox=dict(facecolor="white", alpha=0.85))
axes[0].set_ylabel("Fracción de tracks esperados")
axes[0].set_xlabel("pT [GeV]")
axes[0].legend(loc = 'center right', fontsize=9)

axes[1].text(0.98, 0.97,texto_eta,transform=axes[1].transAxes,ha="right",va="top",bbox=dict(facecolor="white", alpha=0.85))
axes[1].set_xlabel(r"$\eta$")

axes[2].xaxis.set_major_locator(MultipleLocator(np.pi / 2))
axes[2].xaxis.set_major_formatter(FuncFormatter(f.pi_formatter))
axes[2].set_xlabel(r"$\phi$")

for ax in axes:
        ax.grid()
        ax.text(0.98, 0.82, Data_text_ID_tracks, transform=ax.transAxes,
        ha="right", va="top", fontsize=10, family="DejaVu Serif")


plt.tight_layout()
plt.savefig(f"{SubFolder_TruthMatch}/Tracks_distributions.png", dpi=300)
plt.close()


# ============================================================================
# 2D Eta and Phi
# ============================================================================

print('Plotting 2D Distributions tracks eta and phi')


list_keys = list(rutas.keys())
rango = [[-4, 4], [-4, 4]]

filas = [("Todos los tracks", eta_data,      phi_data),
         ("Matcheados a taus truth", eta_data_taus, phi_data_taus)]

fig, axes = plt.subplots(2, len(list_keys),
                         figsize=(5.5*len(list_keys), 11),
                         sharex=True, sharey=True, squeeze=False)

for r, (titulo_fila, eta_d, phi_d) in enumerate(filas):
    # norma comun a la fila: mismo color = mismo numero de tracks
    vmax = max(np.histogram2d(eta_d[k], phi_d[k], bins=50, range=rango)[0].max()
               for k in list_keys)
    norm = LogNorm(vmin=1, vmax=max(vmax, 2))

    for c, key in enumerate(list_keys):
        ax = axes[r, c]
        x, y = eta_d[key], phi_d[key]
        h = ax.hist2d(x, y, bins=50, range=rango, cmap="magma", norm=norm, cmin=1)

        ax.set_facecolor("black")
        ax.grid(False)
        if r == 0:
            ax.set_title(key, fontsize=12)
        if r == len(filas) - 1:
            ax.set_xlabel(r"$\eta$", fontsize=13)
        ax.text(0.02, 0.97, f"N = {len(x)}", transform=ax.transAxes,
                ha="left", va="top", fontsize=9, color="white")

        # FIX: era Data_text_ID_jets en un plot de tracks, o sea mostraba el corte
        #      de pT de jets sobre una distribucion de tracks.
        ax.text(0.97, 0.995, Data_text_ID_tracks, ha="right", va="top",
         fontsize=9, family="DejaVu Serif", transform=ax.transAxes, color="white")

    axes[r, 0].set_ylabel(f"{titulo_fila}\n" + r"$\phi$", fontsize=11)
    fig.colorbar(h[3], ax=axes[r, :].tolist(), label="Tracks",
                 fraction=0.025, pad=0.02)

plt.savefig(f"{SubFolder_TruthMatch}/2D-eta_phi_todos_vs_matched.png", dpi=300)
plt.close()


# ============================================================================
# Vertex Parameters -- D0 and Dz
# ============================================================================

print('Plotting Vertex Parameters')

d0_data = {key: ak.to_numpy(ak.flatten(tracks[key].d0)) for key in tracks}
dz_data = {key: ak.to_numpy(ak.flatten(tracks[key].dz)) for key in tracks}

d0_truthtau_tracks = {key: ak.to_numpy(ak.flatten(Tracks_truthTaus[key]["tracks_taus"].d0)) for key in Tracks_truthTaus}
dz_truthtau_tracks = {key: ak.to_numpy(ak.flatten(Tracks_truthTaus[key]["tracks_taus"].dz)) for key in Tracks_truthTaus}

kw = dict(bins=200, histtype="step", linewidth=2)

lim_inf_d0, lim_sup_d0, p_debajo_d0, p_dentro_d0, p_encima_d0 = f.calculo_rangos(-10,10, list(d0_data.values()))
lim_inf_dz, lim_sup_dz, p_debajo_dz, p_dentro_dz, p_encima_dz = f.calculo_rangos(-10,10, list(dz_data.values()))

texto0 = (f"Debajo de {lim_inf_d0} mm : {p_debajo_d0:.2f}%\n"f"Dentro del rango : {p_dentro_d0:.2f}%\n"f"Encima de {lim_sup_d0} mm : {p_encima_d0:.2f}%")
texto1 = (f"Debajo de {lim_inf_dz} mm : {p_debajo_dz:.2f}%\n"f"Dentro del rango : {p_dentro_dz:.2f}%\n"f"Encima de {lim_sup_dz} mm : {p_encima_dz:.2f}%")

fig, axes = plt.subplots(1, 2, figsize=(14,5), sharey=True)

axes[0].text(0.98, 0.97,texto0,transform=axes[0].transAxes,ha="right",va="top",bbox=dict(facecolor="white", alpha=0.85))
axes[1].text(0.98, 0.97,texto1,transform=axes[1].transAxes,ha="right",va="top",bbox=dict(facecolor="white", alpha=0.85))

for i, (key, d0) in enumerate(d0_data.items()):
        axes[0].hist(d0, range=(lim_inf_d0, lim_sup_d0), **kw, label=f"{key}", weights=W_TRK[key], color=COLOR_KEY[key])
        axes[0].hist(d0_truthtau_tracks[key], range=(lim_inf_d0, lim_sup_d0), **kw, label=f"{key} Truth-Tau Tracks", weights=W_TRK_MAT[key], color=COLOR_KEY[key], linestyle="--")

for j, (key, dz) in enumerate(dz_data.items()):
        axes[1].hist(dz, range=(lim_inf_dz, lim_sup_dz), **kw, label=f"{key}", weights=W_TRK[key], color=COLOR_KEY[key])
        axes[1].hist(dz_truthtau_tracks[key], range=(lim_inf_dz, lim_sup_dz), **kw, label=f"{key} Truth-Tau Tracks", weights=W_TRK_MAT[key], color=COLOR_KEY[key], linestyle="--")

axes[0].set_xlabel(r"$d_0$ [mm]")
axes[0].set_ylabel("Fracción de tracks esperados")
axes[0].set_yscale('log')
axes[0].set_title('Transverse displacement (d0)')

axes[1].set_xlabel(r"$d_z$ [mm]")
axes[1].set_title('Longitudinal displacement (dz)')

for ax in axes:
    ax.grid(alpha=0.3)
    ax.legend(loc = 'upper left', fontsize=9)
    ax.text(0.98, 0.8, Data_text_ID_tracks, transform=ax.transAxes,
        ha="right", va="top", fontsize=10, family="DejaVu Serif")

plt.tight_layout()
plt.savefig(f"{SubFolder_TruthMatch}/Vertex_displacement.png", dpi=300)
plt.close()


# ============================================================================
# Tracks per Event
# ============================================================================

print('Plotting Number of Tracks per Event')

ntrk_data = {key: ak.to_numpy(ak.num(tracks[key], axis=1)) for key in tracks}
ntrk_truthtau = {key: ak.to_numpy(ak.num(Tracks_truthTaus[key]["tracks_taus"], axis=1)) for key in Tracks_truthTaus}

lim_inf_ntrk, lim_sup_ntrk, p_debajo_ntrk, p_dentro_ntrk, p_encima_ntrk = f.calculo_rangos(0,250, list(ntrk_data.values()))

texto0 = (f"Debajo de {lim_inf_ntrk}: {p_debajo_ntrk:.2f}%\n"f"Dentro del rango : {p_dentro_ntrk:.2f}%\n"f"Encima de {lim_sup_ntrk} : {p_encima_ntrk:.2f}%")

plt.figure(figsize=(8,6))

plt.text(0.98, 0.97,texto0,transform=plt.gca().transAxes,ha="right",va="top",bbox=dict(facecolor="white", alpha=0.85))
plt.text(0.98, 0.8, Data_text_ID_tracks, transform=plt.gca().transAxes,
        ha="right", va="top", fontsize=10, family="DejaVu Serif")

# FIX: las dos curvas tenian density=True con rangos y bines distintos (250 bines sobre
#      0-250 contra 50 sobre 0-50), asi que cada una se normalizaba a su propia integral
#      y no se podian comparar. Ahora comparten rango y bines, y las dos llevan el peso
#      de EVENTO con el denominador de la key. Ademas el label de "All Tracks" no
#      llevaba la key, con lo que todas las muestras aparecian con la misma entrada.

for i, (key, ntrk) in enumerate(ntrk_data.items()):
        plt.hist(ntrk, bins=125, weights=W_MET[key], range=(lim_inf_ntrk, lim_sup_ntrk), histtype="step", linewidth=LW_TOTAL, label=f"{key} - All Tracks", color=COLOR_KEY[key])
        plt.hist(ntrk_truthtau[key], bins=125, weights=W_EV_OK[key], range=(lim_inf_ntrk, lim_sup_ntrk), histtype="step", linewidth=LW_SUB, linestyle="--", label=f"{key} Truth-Tau Tracks", color=COLOR_KEY[key])

plt.xlabel(r"Number of Tracks")
plt.ylabel("Fracción de eventos esperados")
plt.grid()
plt.legend(loc = 'upper right', fontsize=9)

plt.tight_layout()
plt.savefig(f"{SubFolder_TruthMatch}/Number_of_Tracks.png", dpi=300)
plt.close()


# ============================================================================
# 50 Tracks de mayor PT
# ============================================================================

print('Sorting tracks')

N_MAX = 50

def PT_hierachy_50_tracks(tracks_entry, N_MAX = 50):
    tracks_ordenados = {}
    for key, trk in tracks_entry.items():
        orden = ak.argsort(trk.pt, axis=1, ascending=False)
        tracks_ordenados[key] = trk[orden][:, :N_MAX]

    return tracks_ordenados

tracks_ord = PT_hierachy_50_tracks(tracks)

W_TRK_ORD = {key: peso_trk(key, tracks_ord[key]) for key in tracks_ord}

print(' ')
print('====================')
print('Matching Ordered Tracks to Truth taus')


# Los tracks de mayor Pt están asociados a taus truth?

Ordered_tracks_truthTaus = {key: match_tracks_to_truth_taus(gen[key], tracks_ord[key]) for key in gen}

W_TRK_ORD_MAT = {key: peso_trk(key, m["tracks_taus"], orig_de_ok(key, m))
                 for key, m in Ordered_tracks_truthTaus.items()}

W_EV_OK_ORD = {key: peso_ev(key, orig_de_ok(key, m))
               for key, m in Ordered_tracks_truthTaus.items()}

print(' ')
print('      Diagnose:     ')
print(' ')

for key in Tracks_truthTaus:
    n_mat = ak.sum(ak.num(Tracks_truthTaus[key]["tracks_taus"], axis=1))
    n_ord = ak.sum(ak.num(Ordered_tracks_truthTaus[key]["tracks_taus"], axis=1))
    print(f"{key}: tau tracks {n_mat}, sobreviven al top-{N_MAX} {n_ord} "
          f"({100*n_ord/n_mat:.1f}%)")

print(' ')

for key, m in Ordered_tracks_truthTaus.items():
    print(f"{key}: ok {ak.sum(m['ok'])}/{len(m['ok'])}  "
          f"prongs- {np.bincount(ak.to_numpy(m['n_m']), minlength=5)[:5]}  "
          f"prongs+ {np.bincount(ak.to_numpy(m['n_p']), minlength=5)[:5]}")

print(' ')
print('====================')
print(' ')


print('Plotting sorted tracks kinematic and geometric variable distributions')

bines = np.arange(-0.5, 8.5, 1)

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)

for ax, campo, lab in [(axes[0], "n_m", r"$\tau^-$ truth"),
                       (axes[1], "n_p", r"$\tau^+$ truth")]:
    for key, m in Ordered_tracks_truthTaus.items():
        a = ak.to_numpy(m[campo])
        ax.hist(a, bins=bines, histtype="step", linewidth=LW_TOTAL,
                weights=W_EV_OK_ORD[key], color=COLOR_KEY[key],
                label=f"{key}  (N={len(a)}, 1p {100*(a==1).mean():.0f}%, "
                      f"3p {100*(a==3).mean():.0f}%)")

        if len(subnombres[key]) > 1:
            for nombre, msk, w, ls in por_subproceso(key, orig_de_ok(key, m), W_EV_OK_ORD[key]):
                ax.hist(a[msk], bins=bines, histtype="step", linewidth=LW_SUB,
                        linestyle=ls, color=COLOR_KEY[key], weights=w,
                        label=f"   {nombre}")

    ax.text(0.97, 0.87, fr"$\Delta R < {DR_TAU}$, $p_T^{{track}} > {PT_TRACK}$ GeV",
         ha="right", va="top", fontsize=9, family="DejaVu Serif", transform=ax.transAxes)
    ax.set_title(lab, fontsize=13)
    ax.set_xlabel("Tracks en el cono")
    ax.set_xticks(range(0, 8))
    ax.grid(alpha=0.3)

axes[0].set_ylabel("Fracción de eventos esperados")
axes[0].legend(fontsize=8, loc="upper right")

plt.tight_layout(rect=(0, 0, 1, 0.93))
plt.savefig(f"{SubFolder_TruthMatch}/Prongs_truth_matched_to_ordered_tracks.png", dpi=300)
plt.close()

# Que parámetros geométricos y distribuciones cinemáticas tienen estos tracks?

def aplanar(diccionario, campo, sub=None):
    """dict muestra -> array plano. sub: key interna si el valor es un dict (Tracks_truthTaus)."""
    salida = {}
    for key, valor in diccionario.items():
        arr = valor[sub] if sub is not None else valor
        salida[key] = ak.to_numpy(ak.flatten(arr[campo]))
    return salida

def porcentajes(a, lo, hi):
    """Fracciones debajo / dentro / encima del rango que se va a plotear."""
    n = len(a)
    if n == 0:
        return 0.0, 0.0, 0.0
    return (100.0 * np.sum(a < lo) / n,
            100.0 * np.sum((a >= lo) & (a <= hi)) / n,
            100.0 * np.sum(a > hi) / n)

pt_all, eta_all, phi_all = (aplanar(tracks, c)     for c in ("pt", "eta", "phi"))
pt_ord, eta_ord, phi_ord = (aplanar(tracks_ord, c) for c in ("pt", "eta", "phi"))
pt_mat, eta_mat, phi_mat = (aplanar(Tracks_truthTaus, c, sub="tracks_taus") for c in ("pt", "eta", "phi"))
pt_ord_mat, eta_ord_mat, phi_ord_mat = (aplanar(Ordered_tracks_truthTaus, c, sub="tracks_taus") for c in ("pt", "eta", "phi"))


SERIE_REF = "All tracks"      # define el rango y el cuadro de porcentajes

# Cada serie viaja con su diccionario de pesos: el peso de un track es el de su evento,
# asi que cambia con la coleccion (cambia la multiplicidad por evento) y no se puede
# compartir entre series.
paneles = [
    dict(series={SERIE_REF: (pt_all, W_TRK), "Matched a taus truth": (pt_mat, W_TRK_MAT),
                 f"Top-{N_MAX} por pT": (pt_ord, W_TRK_ORD), "Ordered and matched": (pt_ord_mat, W_TRK_ORD_MAT)},
         xlabel=r"$p_T$ [GeV]", rango=(0, 100),     unidad=" GeV", phi=False, loc="center right"),
    dict(series={SERIE_REF: (eta_all, W_TRK), "Matched a taus truth": (eta_mat, W_TRK_MAT),
                 f"Top-{N_MAX} por pT": (eta_ord, W_TRK_ORD), "Ordered and matched": (eta_ord_mat, W_TRK_ORD_MAT)},
         xlabel=r"$\eta$",      rango=(-5, 5),      unidad="",     phi=False, loc="upper right"),
    dict(series={SERIE_REF: (phi_all, W_TRK), "Matched a taus truth": (phi_mat, W_TRK_MAT),
                 f"Top-{N_MAX} por pT": (phi_ord, W_TRK_ORD), "Ordered and matched": (phi_ord_mat, W_TRK_ORD_MAT)},
         xlabel=r"$\phi$",      rango=(-3.2, 3.2),  unidad="",     phi=True,  loc="best"),
]

# FIX: kw traia density=True, que renormalizaba cada serie a su propia integral y
#      anulaba tanto la mezcla de xs como la comparacion entre series.
kw = dict(bins=50, histtype="step", linewidth=2)

filas = list(rutas.keys())
n_filas = len(filas)

# Los limites se calculan UNA vez por columna, sobre todas las muestras,
# para que las filas sean comparables entre si.
limites = []
for panel in paneles:
    datos_ref = panel["series"][SERIE_REF][0]
    lim_inf, lim_sup, *_ = f.calculo_rangos(*panel["rango"], list(datos_ref.values()))
    limites.append((lim_inf, lim_sup))

fig, axes = plt.subplots(n_filas, 3, figsize=(18, 5 * n_filas),
                         sharex="col", sharey="col", squeeze=False)

for i_fila, key in enumerate(filas):
    for i_col, panel in enumerate(paneles):

        ax = axes[i_fila][i_col]
        lim_inf, lim_sup = limites[i_col]

        for nombre_serie, (datos, pesos) in panel["series"].items():
            if key not in datos:
                continue
            ax.hist(datos[key], range=(lim_inf, lim_sup), weights=pesos[key],
                    label=nombre_serie, **kw)

        # porcentajes de ESTA muestra, en la primera columna de cada fila
        if i_col == 0:
            p_debajo, p_dentro, p_encima = porcentajes(
                panel["series"][SERIE_REF][0][key], lim_inf, lim_sup
            )
            u = panel["unidad"]
            texto = (f"[{SERIE_REF}]\n"
                     f"Debajo de {lim_inf}{u} : {p_debajo:.2f}%\n"
                     f"Dentro del rango : {p_dentro:.2f}%\n"
                     f"Encima de {lim_sup}{u} : {p_encima:.2f}%")
            ax.text(0.98, 0.97, texto, transform=ax.transAxes, ha="right", va="top",
                    bbox=dict(facecolor="white", alpha=0.85))
            ax.set_ylabel(f"{key}\nFracción de tracks esperados")

        # el ID del dataset y la leyenda, una sola vez (fila superior)
        if i_fila == 0:
            ax.legend(loc=panel["loc"], fontsize=8)
            if i_col == 0:
                ax.text(0.98, 0.79, Data_text_ID_tracks, transform=ax.transAxes,
                        ha="right", va="top", fontsize=10, family="DejaVu Serif")

        # el xlabel solo en la fila de abajo (las columnas comparten eje x)
        if i_fila == n_filas - 1:
            ax.set_xlabel(panel["xlabel"])

        ax.grid(alpha=0.3)

        if panel["phi"]:
            ax.xaxis.set_major_locator(MultipleLocator(np.pi / 2))
            ax.xaxis.set_major_formatter(FuncFormatter(f.pi_formatter))

plt.tight_layout()
plt.savefig(f"{SubFolder_TruthMatch}/Tracks_distributions_ordered_tracks.png", dpi=300)
plt.close()


d0_all,  dz_all        = (aplanar(tracks, c)     for c in ("d0", "dz"))
d0_ord,  dz_ord        = (aplanar(tracks_ord, c) for c in ("d0", "dz"))
d0_mat,  dz_mat        = (aplanar(Tracks_truthTaus, c, sub="tracks_taus") for c in ("d0", "dz"))
d0_ord_mat, dz_ord_mat = (aplanar(Ordered_tracks_truthTaus, c, sub="tracks_taus") for c in ("d0", "dz"))

SERIE_REF = "All tracks"      # define el rango y el cuadro de porcentajes

paneles = [
    dict(series={SERIE_REF: (d0_all, W_TRK), "Matched a taus truth": (d0_mat, W_TRK_MAT),
                 f"Top-{N_MAX} por pT": (d0_ord, W_TRK_ORD), "Ordered and matched": (d0_ord_mat, W_TRK_ORD_MAT)},
         xlabel=r"$d_0$ [mm]", titulo="Transverse displacement (d0)",   rango=(-2,2),   unidad=" mm", loc="lower center"),
    dict(series={SERIE_REF: (dz_all, W_TRK), "Matched a taus truth": (dz_mat, W_TRK_MAT),
                 f"Top-{N_MAX} por pT": (dz_ord, W_TRK_ORD), "Ordered and matched": (dz_ord_mat, W_TRK_ORD_MAT)},
         xlabel=r"$d_z$ [mm]", titulo="Longitudinal displacement (dz)", rango=(-5,5), unidad=" mm", loc="lower center"),
]

kw = dict(bins=50, histtype="step", linewidth=2)

filas = list(rutas.keys())
n_filas = len(filas)

# Limites una vez por columna, sobre todas las muestras, para que las filas sean comparables.
limites = []
for panel in paneles:
    datos_ref = panel["series"][SERIE_REF][0]
    lim_inf, lim_sup, *_ = f.calculo_rangos(*panel["rango"], list(datos_ref.values()))
    limites.append((lim_inf, lim_sup))

fig, axes = plt.subplots(n_filas, 2, figsize=(14, 5 * n_filas),
                         sharex="col", sharey=True, squeeze=False)

for i_fila, key in enumerate(filas):
    for i_col, panel in enumerate(paneles):

        ax = axes[i_fila][i_col]
        lim_inf, lim_sup = limites[i_col]

        for nombre_serie, (datos, pesos) in panel["series"].items():
            if key not in datos:
                continue
            ax.hist(datos[key], range=(lim_inf, lim_sup), weights=pesos[key],
                    label=nombre_serie, **kw)

        # porcentajes de ESTA muestra, en las dos columnas: las colas son la fisica
        p_debajo, p_dentro, p_encima = porcentajes(
            panel["series"][SERIE_REF][0][key], lim_inf, lim_sup
        )
        u = panel["unidad"]
        texto = (f"[{SERIE_REF}]\n"
                 f"Debajo de {lim_inf}{u} : {p_debajo:.2f}%\n"
                 f"Dentro del rango : {p_dentro:.2f}%\n"
                 f"Encima de {lim_sup}{u} : {p_encima:.2f}%")
        ax.text(0.98, 0.97, texto, transform=ax.transAxes, ha="right", va="top",
                bbox=dict(facecolor="white", alpha=0.85))

        if i_col == 0:
            ax.set_ylabel(f"{key}\nFracción de tracks esperados [1/mm]")

        # titulo, leyenda e ID del dataset una sola vez (fila superior)
        if i_fila == 0:
            ax.set_title(panel["titulo"])
            ax.legend(loc=panel["loc"], fontsize=8)
            if i_col == 0:
                ax.text(0.98, 0.72, Data_text_ID_tracks, transform=ax.transAxes,
                        ha="right", va="top", fontsize=10, family="DejaVu Serif")

        if i_fila == n_filas - 1:
            ax.set_xlabel(panel["xlabel"])

        ax.set_yscale("log")
        ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{SubFolder_TruthMatch}/Vertex_displacement_ordered_tracks.png", dpi=300)
plt.close()


# ============================================================================
# ===                                                                      ===
# ===                        CRITERIA ANALYSIS                             ===
# ===                                                                      ===
# ============================================================================

print('Selecting Tracks with D0 < 1 mm')

# construyo los tracks con D0 < 1mm

null_D0_tracks = {key: tracks[key][abs(tracks[key].d0) < 1] for key in tracks.keys()}

# los ordeno en pt
null_tracks_ord = PT_hierachy_50_tracks(null_D0_tracks)

W_TRK_NULL_ORD = {key: peso_trk(key, null_tracks_ord[key]) for key in null_tracks_ord}


# los matcheo con taus_truth
DR_TAU   = 0.2    # radio del cono alrededor del tau truth
PT_TRACK = 1    # umbral mínimo de pT de los tracks [GeV]

# FIX: matcheaba contra null_D0_tracks (sin ordenar) pero los plots de abajo lo
#      etiquetan como "Null Matched Tracks Ordered". Ahora matchea contra los ordenados,
#      que es lo que dicen los labels.
Null_Tracks_truthTaus = {key: match_tracks_to_truth_taus(gen[key], null_tracks_ord[key]) for key in gen}

W_TRK_NULL_MAT = {key: peso_trk(key, m["tracks_taus"], orig_de_ok(key, m))
                  for key, m in Null_Tracks_truthTaus.items()}


print('Kinematic distributions of Null Tracks ordered')

pt_null_ord = {key: ak.to_numpy(ak.flatten(null_tracks_ord[key].pt)) for key in null_tracks_ord}
eta_null_ord = {key: ak.to_numpy(ak.flatten(null_tracks_ord[key].eta)) for key in null_tracks_ord}
phi_null_ord = {key: ak.to_numpy(ak.flatten(null_tracks_ord[key].phi)) for key in null_tracks_ord}

pt_null_matched_ord = {key: ak.to_numpy(ak.flatten(Null_Tracks_truthTaus[key]["tracks_taus"].pt)) for key in Null_Tracks_truthTaus}
eta_null_matched_ord = {key: ak.to_numpy(ak.flatten(Null_Tracks_truthTaus[key]["tracks_taus"].eta)) for key in Null_Tracks_truthTaus}
phi_null_matched_ord = {key: ak.to_numpy(ak.flatten(Null_Tracks_truthTaus[key]["tracks_taus"].phi)) for key in Null_Tracks_truthTaus}

# FIX: los porcentajes del panel de pT se calculaban sobre MET_data en lugar de pt_data.
#      Los limites salian bien porque son los que se pasan, pero el cuadro de texto
#      describia la distribucion de MET, no la de pT de los tracks.
lim_inf_pt, lim_sup_pt, p_debajo_pt, p_dentro_pt, p_encima_pt = f.calculo_rangos(0, 100, list(pt_data.values()))
lim_inf_eta, lim_sup_eta, p_debajo_eta, p_dentro_eta, p_encima_eta = f.calculo_rangos(-5,5, list(eta_data.values()))
lim_inf_phi, lim_sup_phi, p_debajo_phi, p_dentro_phi, p_encima_phi = f.calculo_rangos(-3.2,3.2, list(phi_data.values()))

texto_pt = (f"Debajo de {lim_inf_pt} GeV : {p_debajo_pt:.2f}%\n"f"Dentro del rango : {p_dentro_pt:.2f}%\n"f"Encima de {lim_sup_pt} GeV : {p_encima_pt:.2f}%")
texto_eta = (f"Debajo de {lim_inf_eta}: {p_debajo_eta:.2f}%\n"f"Dentro del rango : {p_dentro_eta:.2f}%\n"f"Encima de {lim_sup_eta}: {p_encima_eta:.2f}%")
texto_phi = (f"Debajo de {lim_inf_phi}: {p_debajo_phi:.2f}%\n"f"Dentro del rango : {p_dentro_phi:.2f}%\n"f"Encima de {lim_sup_phi}: {p_encima_phi:.2f}%")

# FIX: kw traia density=True, que renormalizaba cada serie a su propia integral.
kw = dict(bins=50, histtype="step", linewidth=2)

fig, axes = plt.subplots(1, 3, figsize=(18,6), sharey=True)

for i, (key, pt) in enumerate(pt_data.items()):
        axes[0].hist(pt, range=(lim_inf_pt, lim_sup_pt), **kw, label=f"{key}-Tracks", weights=W_TRK[key])
        axes[0].hist(pt_null_ord[key], range=(lim_inf_pt, lim_sup_pt), **kw, label=f"{key}-Null Tracks Ordered", weights=W_TRK_NULL_ORD[key])
        axes[0].hist(pt_null_matched_ord[key], range=(lim_inf_pt, lim_sup_pt), **kw, label=f"{key}-Null Matched Tracks Ordered", weights=W_TRK_NULL_MAT[key])

for j, (key, eta) in enumerate(eta_data.items()):
        axes[1].hist(eta, range=(lim_inf_eta, lim_sup_eta), **kw, label=f"{key}-Tracks", weights=W_TRK[key])
        axes[1].hist(eta_null_ord[key], range=(lim_inf_eta, lim_sup_eta), **kw, label=f"{key}-Null Tracks Ordered", weights=W_TRK_NULL_ORD[key])
        axes[1].hist(eta_null_matched_ord[key], range=(lim_inf_eta, lim_sup_eta), **kw, label=f"{key}-Null Matched Tracks Ordered ", weights=W_TRK_NULL_MAT[key])

for k, (key, phi) in enumerate(phi_data.items()):
        axes[2].hist(phi, range=(lim_inf_phi, lim_sup_phi), **kw, label=f"{key}-Tracks", weights=W_TRK[key])
        axes[2].hist(phi_null_ord[key], range=(lim_inf_phi, lim_sup_phi), **kw, label=f"{key}-Null Tracks Ordered", weights=W_TRK_NULL_ORD[key])
        # FIX: usaba los limites de eta en el panel de phi
        axes[2].hist(phi_null_matched_ord[key], range=(lim_inf_phi, lim_sup_phi), **kw, label=f"{key}-Null Matched Tracks Ordered", weights=W_TRK_NULL_MAT[key])

axes[0].text(0.98, 0.97,texto_pt,transform=axes[0].transAxes,ha="right",va="top",bbox=dict(facecolor="white", alpha=0.85))
axes[0].set_ylabel("Fracción de tracks esperados")
axes[0].set_xlabel("pT [GeV]")
axes[0].legend(loc = 'center right', fontsize=8)


axes[1].set_xlabel(r"$\eta$")

axes[2].xaxis.set_major_locator(MultipleLocator(np.pi / 2))
axes[2].xaxis.set_major_formatter(FuncFormatter(f.pi_formatter))
axes[2].set_xlabel(r"$\phi$")

for ax in axes:
        ax.grid()
        ax.text(0.98, 0.82, Data_text_ID_tracks, transform=ax.transAxes,
        ha="right", va="top", fontsize=10, family="DejaVu Serif")


plt.tight_layout()
plt.savefig(f"{SubFolder_TruthMatch}/Tracks_distributions_null_tracks.png", dpi=300)
plt.close()

print(' ')
print('Done.')
