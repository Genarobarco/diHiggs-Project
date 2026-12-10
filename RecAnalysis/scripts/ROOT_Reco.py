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
# Parameters
# ============================================================================

saving_path = '/home/gbarco/DiHiggsProject/RecAnalysis/'
# saving_path = 'RecAnalysis/'

# MET Selection

MET_LowerBond = 100    # GeV

# Jets preselection cuts
Pre_PT_jet = 20       # GeV
Pre_eta_jet = 2.5

# Tracks preselection cuts
Pre_PT_track = 0      # GeV
Pre_eta_track = 2.5

Delphes = "HL-LHC"
Energy_label = "14TeV"
<<<<<<< HEAD:RecAnalysis/scripts/ROOT_Reco.py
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


# Paths
#
# Estructura de dos niveles:
#
#   rutas = { "nombre de la muestra": { "subproceso": dict(patron=..., xs=...), ... } }
#
# Cada subproceso se lee UNA sola vez. Los subprocesos de una misma key se concatenan
# en un unico array (asi la key se ve como una muestra sola), y se guarda un indice por
# evento que dice de que subproceso vino, para poder separarlos en los plots.
#
# xs: seccion eficaz matched, en ab, promediada sobre los .out con matched_xs.py.
#     Es lo que fija la mezcla fisica entre subprocesos. Si se pesara solo por el
#     numero de eventos, la mezcla quedaria determinada por cuantos eventos se
#     generaron de cada uno y no por la fisica.


=======
BenchMark = "TracksPesados-Bg1&2"
process = "gg-hh_pp-tth_pp-ttbar"

# Cross-sections and Branching Ratios                                                                                                                                                                                                                                                                                                                                           
                                                                                                                                                                                                                                                                                                                                                                                
xs_signal = 6646.179    # ab                                                                                                                                                                                                                                                                                                                                                    
                                                                                                                                                                                                                                                                                                                                                                                
# BG1 = ttbarHj                                                                                                                                                                                                                                                                                                                                                                 
                                                                                                                                                                                                                                                                                                                                                                                
bg1_xs_had = 17973.669      # ab (W decays to u d s c t b)                                                                                                                                                                                                                                                                                                                      
bg1_xs_semilep = 11481.687  # ab (W decays to u d s c)                                                                                                                                                                                                                                                                                                                          
bg1_xs_lep = 1833.643       # ab (W decays to e u)                                                                                                                                                                                                                                                                                                                              
                                                                                                                                                                                                                                                                                                                                                                                
# BG2 =  ttbar                                                                                                                                                                                                                                                                                                                                                                  
                                                                                                                                                                                                                                                                                                                                                                                
bg2_xs_had = 230177964.000  # ab (W decays to u d s c t b)                                                                                                                                                                                                                                                                                                                      
bg2_xs_lep = 5870589.240    # ab (W decays to ta)                                                                                                                                                                                                                                                                                                                               
                                                                                                                                                                                                                                                                                                                                                                                
                                                                                                                                                                                                                                                                                                                                                                                
# Paths                                                                                                                                                                                                                                                                                                                                                                         
#                                                                                                                                                                                                                                                                                                                                                                               
# Estructura de dos niveles:                                                                                                                                                                                                                                                                                                                                                    
#                                                                                                                                                                                                                                                                                                                                                                               
#   rutas = { "nombre de la muestra": { "subproceso": dict(patron=..., xs=...), ... } }                                                                                                                                                                                                                                                                                         
#                                                                                                                                                                                                                                                                                                                                                                               
# Cada subproceso se lee UNA sola vez. Los subprocesos de una misma key se concatenan                                                                                                                                                                                                                                                                                           
# en un unico array (asi truth y tracks ven la key como una muestra sola), y se guarda                                                                                                                                                                                                                                                                                          
# un indice por evento que dice de que subproceso vino, para poder separarlos en los                                                                                                                                                                                                                                                                                            
# plots de Jets.                                                                                                                                                                                                                                                                                                                                                                
#                                                                                                                                                                                                                                                                                                                                                                               
# xs: seccion eficaz matched, en ab, promediada sobre los .out con matched_xs.py.                                                                                                                                                                                                                                                                                               
#     Es lo que fija la mezcla fisica entre subprocesos. Si se pesara solo por el                                                                                                                                                                                                                                                                                               
#     numero de eventos, la mezcla quedaria determinada por cuantos eventos se                                                                                                                                                                                                                                                                                                  
#     generaron de cada uno y no por la fisica.                                                                                                                                                                                                                                                                                                                                 
                                                                                                                                                                                                                                                                                                                                                                                
                                                                                                                                                                                                                                                                                                                                                                                
                                                                                                                                                                                                                                                                                                                                                                                
rutas = {                                                                                                                                                                                                                                                                                                                                                                       
     "LQ - gg > hhj": {                                                                                                                                                                                                                                                                                                                                                         
         "BP500": dict(patron=["/mnt/R5/gbarco/BM500_gghhj_1800k/ROOTs/output_ggHH_bbtata_BP1_81_*_delphes_events.root",                                                                                                                  "/mnt/R5/gbarco/BM500_gghhj-3M/ROOTs/output_gg_hhj-3M_116_*_delphes_events.root"],                                                                                 
                          xs=xs_signal),                                                                                                                                                                                                                                                                                                                                        
     },                                                                                                                                                                                                                                                                                                                                                                         
                                                                                                                                                                                                                                                                                                                                                                                
     "BG1 - pp > tthj": {                                                                                                                                                                                                                                                                                                                                                       
         "leptonico": dict(patron="/mnt/R5/gbarco/pp_tthj_1800k/ROOTs/output_*_delphes_events.root",                                                                                                                                   xs=bg1_xs_lep),                                                                                                                                                                                                                                                                                                                                      
         "semi-lep": dict(patron="/mnt/R5/gbarco/pp_tthj-semilep/ROOTs/output_*_delphes_events.root",                                                                                                                                  xs=bg1_xs_semilep),                                                                                                                                                                                                                                                                                                                                  
         "hadronico": dict(patron="/mnt/R5/gbarco/pp_tthj-had/ROOTs/output_*_delphes_events.root",                                                                                                                                     xs=bg1_xs_had),                                                                                                                                                                                                                                                                                                                                      
     },                                                                                                                                                                                                                                                                                                                                                                         
                                                                                                                                                                                                                                                                                                                                                                                
    "BG2 - pp > ttbar": {                                                                                                                                                                                                                                                                                                                                                       
        "leptonico": dict(patron="/mnt/R5/gbarco/pp_ttbarj_OnlyToTau-prueba/ROOTs/output_pp_ttbar-production_160_*_delphes_events.root",                                                                                                xs=bg2_xs_lep),                                                                                                                                                                                                                                                                                                                                       
#         "semi-lep": dict(patron="/mnt/R5/gbarco/pp_tthj-semilep/ROOTs/output_*_delphes_events.root",                                                                                          
#                           xs=xs_semilep),                                                                                                                                                                                                                                                                                                                                     
        "hadronico": dict(patron="/mnt/R5/gbarco/pp_ttbarj-prueba/ROOTs/output_pp_ttbar-production_159_*_delphes_events.root",  
                          xs=bg2_xs_had),                                                                                                             
     },                                                                                                                                                                                                                                                                                                                                                                             
                                                                                                                                                                                                                                                                                                                                                                                
}   
>>>>>>> 0da72c4 (nada):RecAnalysis/scripts/ROOT_analyzer_trackweights.py

rutas = {
     "LQ - gg > hhj": {
         "BP500": dict(patron=["/mnt/R5/gbarco/BM500_gghhj_1800k/ROOTs/output_ggHH_bbtata_BP1_81_*_delphes_events.root",
                                    "/mnt/R5/gbarco/BM500_gghhj-3M/ROOTs/output_gg_hhj-3M_116_*_delphes_events.root"],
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

#    "BG2 - pp > ttbar": {                                                                                                                                                                                 
#        "leptonico": dict(patron="/mnt/R5/gbarco/pp_ttbarj_OnlyToTau-prueba/ROOTs/output_pp_ttbar-production_160_*_delphes_events.root",                                                              
#                          xs=bg2_xs_lep),                                                                                                                                                                 
#         "semi-lep": dict(patron="/mnt/R5/gbarco/pp_tthj-semilep/ROOTs/output_*_delphes_events.root",                                                                                                      
#                           xs=xs_semilep),                                                                                                                                                                 
#        "hadronico": dict(patron="/mnt/R5/gbarco/pp_ttbarj-prueba/ROOTs/output_pp_ttbar-production_159_*_delphes_events.root",                                                                                                         xs=bg2_xs_had),                                                                                                                                                                     
#     },  



}

# ============================================================================
# Data Loading
# ============================================================================

print('Loading Data...')

data_to_analyse = f"{Delphes}_{Energy_label}_{BenchMark}_{process}"

reco_keys = ["Jet.PT", "Jet.Eta", "Jet.Phi", "Jet.Mass", "Jet.BTag", "Jet.TauTag",
             "MissingET.MET",
             "Track.PT", "Track.Eta", "Track.Phi", "Track.DZ", "Track.D0", "Track.Charge"]

def _archivos(paths):
    """Expande los patrones a una lista concreta y ordenada de archivos."""
    salida = []
    for p in ([paths] if isinstance(paths, str) else paths):
        hits = sorted(glob.glob(p))
        if not hits:
            raise FileNotFoundError(f"Ningun archivo matchea: {p}")
        salida += hits
    return salida


# NUEVO: la lectura de reco pasa de up.concatenate a up.iterate. up.concatenate abria
#        todos los archivos del subproceso y armaba el array completo de una sola vez,
#        asi que el pico de memoria era el de todas las branches de todos los archivos
#        juntas. Con up.iterate el buffer de lectura queda acotado a step_size y los
#        trozos se liberan en cuanto se concatenan.
#
#        Lo que up.iterate NO cambia: el array final sigue siendo el total de eventos,
#        y en el instante del ak.concatenate conviven los trozos y el resultado. Por eso
#        el `del` y el gc.collect(): sin eso la lista de trozos queda viva hasta el final
#        de la funcion y el pico es el doble del array final.
def load_reco(archivos, step_size="500 MB"):
    """Lee las branches de reco por lotes y las concatena en un unico array."""
    trozos = []
    for batch in up.iterate([f"{a}:Delphes" for a in archivos], reco_keys,
                            step_size=step_size):
        trozos.append(batch)
    r = ak.concatenate(trozos)
    del trozos
    gc.collect()
    return r


def data_loader(rutas):
    """Lee cada subproceso una sola vez y concatena los de una misma key.

    Devuelve, ademas de reco:
      origen[key]     -> array de enteros, uno por evento, con el indice del subproceso
      subnombres[key] -> lista de nombres de subproceso, en el orden de ese indice
      xs_sub[key]     -> lista de secciones eficaces, en el mismo orden
    """
    reco, origen, subnombres, xs_sub = {}, {}, {}, {}

    for k, subs in rutas.items():

        subnombres[k] = list(subs.keys())
        xs_sub[k]     = np.array([subs[n]["xs"] for n in subnombres[k]], dtype=float)

        partes_reco, etiquetas = [], []

        for i, nombre in enumerate(subnombres[k]):
            archivos = _archivos(subs[nombre]["patron"])
            r = load_reco(archivos)
            partes_reco.append(r)
            etiquetas.append(np.full(len(r), i, dtype=np.int16))
            print(f"   {k} / {nombre}: {len(archivos)} archivos, {len(r):,} eventos, xs = {subs[nombre]['xs']:.1f} ab")

        reco[k]   = ak.concatenate(partes_reco)
        origen[k] = np.concatenate(etiquetas)

        # NUEVO: libero las partes por subproceso en cuanto la key quedo armada. Antes
        #        quedaban vivas hasta el final del loop, de modo que el array de la key
        #        y sus partes ocupaban memoria a la vez.
        del partes_reco, etiquetas
        gc.collect()

        print(f"{k}: {len(reco[k]):,} eventos en total")

    return reco, origen, subnombres, xs_sub

all_data, origen, subnombres, xs_sub = data_loader(rutas)

# Peso crudo por subproceso: xs_s / N_s(generados). Es lo que hace que la mezcla entre
# subprocesos sea la de las secciones eficaces y no la de cuantos eventos se generaron.
# No esta normalizado: cada plot lo normaliza sobre la poblacion que efectivamente
# dibuja, para que las curvas de los subprocesos sumen exactamente la curva total.

W_SUB = {}
for key in origen:
    N_gen = np.array([np.sum(origen[key] == i) for i in range(len(xs_sub[key]))], dtype=float)
    W_SUB[key] = xs_sub[key] / np.where(N_gen > 0, N_gen, 1.0)


def peso_fisico(key, origen_arr):
    """Pesos normalizados a 1 sobre los eventos que recibe, con la mezcla de xs.

    Las rebanadas por subproceso de este array suman la distribucion total de la key.
    """
    w = W_SUB[key][origen_arr]
    s = w.sum()
    return w / s if s else w


# Un color por key y un estilo de linea por subproceso: asi se ve de un vistazo que
# las curvas finas de un color son las componentes de la gruesa del mismo color.
COLOR_KEY = {key: c for key, c in zip(rutas.keys(),
                                      plt.rcParams["axes.prop_cycle"].by_key()["color"])}
ESTILO_SUB = ["--", ":", "-.", (0, (3, 1, 1, 1))]

LW_TOTAL = 2.4     # grosor de la curva total de cada key
LW_SUB   = 1.8     # grosor de las curvas de cada subproceso


def por_subproceso(key, orig_arr, w_arr):
    """Itera (nombre, mascara, pesos, estilo) sobre los subprocesos de una key.

    La suma de los histogramas que salen de aca reproduce el histograma total.
    """
    for i, nombre in enumerate(subnombres[key]):
        m = (orig_arr == i)
        yield nombre, m, w_arr[m], ESTILO_SUB[i % len(ESTILO_SUB)]


# Pesos a nivel de generacion, para los plots anteriores al corte de MET.
W_GEN = {key: peso_fisico(key, origen[key]) for key in origen}

Global_folder_path = f'{saving_path}/{data_to_analyse}'

f.print_sample_info(Delphes, Energy_label, BenchMark, process, data_to_analyse)

os.makedirs(Global_folder_path, exist_ok=True)


# ============================================================================
# MET Distribution
# ============================================================================

print('Plotting MET Distribution')

MET_data = {key: all_data[key]["MissingET.MET"] for key in all_data}

lim_inf, lim_sup, p_debajo, p_dentro, p_encima = f.calculo_rangos(0,400, list(MET_data.values()))

Data_text_ID_precut = ( fr"BenchMark = {BenchMark}" "\n"
                        fr"Delphes: {Delphes} " "\n"
                        r"$\sqrt{s}$" f" = {Energy_label}")

plt.figure(figsize=(8,6))

texto = (f"Debajo de {lim_inf} GeV : {p_debajo:.2f}%\n"f"Dentro del rango : {p_dentro:.2f}%\n"f"Encima de {lim_sup} GeV : {p_encima:.2f}%")
plt.text(0.98, 0.97,texto,transform=plt.gca().transAxes,ha="right",va="top",bbox=dict(facecolor="white", alpha=0.85))

plt.text(0.98, 0.8, Data_text_ID_precut, transform=plt.gca().transAxes,
        ha="right", va="top", fontsize=10, family="DejaVu Serif")

# Este plot es ANTERIOR al corte de MET, asi que el indice y los pesos son los de
# generacion (origen / W_GEN), no los de post-MET.
for i, (key, MET) in enumerate(MET_data.items()):
        a = ak.to_numpy(ak.flatten(MET))
        plt.hist(a, bins=50, range=(lim_inf, lim_sup), weights=W_GEN[key],
                 histtype="step", linewidth=LW_TOTAL, color=COLOR_KEY[key],
                 label=f"{key} - MET")

        if len(subnombres[key]) > 1:
            for nombre, m, w, ls in por_subproceso(key, origen[key], W_GEN[key]):
                plt.hist(a[m], bins=50, range=(lim_inf, lim_sup), weights=w,
                         histtype="step", linewidth=LW_SUB, linestyle=ls,
                         color=COLOR_KEY[key], label=f"   {nombre}")

plt.axvline(MET_LowerBond, color="0.3", ls="--", lw=1, alpha=0.7)

plt.xlabel(r"Missing Energy Transverse (MET) [GeV]")
plt.ylabel("Fracción de eventos esperados")
plt.legend(loc = 'center right', fontsize=9)
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{Global_folder_path}/MET_distribution.png", dpi=300)
plt.close()


# ============================================================================
# Jets & Tracks construction
# ============================================================================

print('Building Jets and Tracks')

SubFolder_Jets = f"{Global_folder_path}/Jets/MET{MET_LowerBond}_PT{Pre_PT_jet}_Eta{Pre_eta_jet}"
SubFolder_Tracks = f"{Global_folder_path}/Tracks/MET{MET_LowerBond}_PT{Pre_PT_track}_Eta{Pre_eta_track}"

Data_text_ID_jets = ("BenchMark: " f"{BenchMark}" "\n"
                f"Process: {process}" "\n"
                fr"Delphes: {Delphes}" "\n"
                r"$\sqrt{s}$" f" = {Energy_label}" "\n"
                fr"MET > {MET_LowerBond} GeV" "\n"
                fr"$p_T$ > {Pre_PT_jet} GeV" "\n"
                rf"$|\eta| < {Pre_eta_jet}$")

Data_text_ID_tracks = ("BenchMark: " f"{BenchMark}" "\n"
                    f"Process: {process}" "\n"
                    fr"Delphes: {Delphes}" "\n"
                    r"$\sqrt{s}$" f" = {Energy_label}" "\n"
                    fr"MET > {MET_LowerBond} GeV" "\n"
                    fr"$p_T$ > {Pre_PT_track} GeV" "\n"
                    rf"$|\eta| < {Pre_eta_track}$")


os.makedirs(SubFolder_Jets, exist_ok=True)
os.makedirs(SubFolder_Tracks, exist_ok=True)

def build_objects(data, origen, MET_LowerBond, Pre_PT_jet, Pre_eta_jet,
                  Pre_PT_track, Pre_eta_track):
    jets, tracks, orig_MET = {}, {}, {}
    for key, d in data.items():
        jets[key], tracks[key], MET_mask = f.Selected_data(
            d, MET_LowerBond, Pre_PT_jet, Pre_eta_jet, Pre_PT_track, Pre_eta_track)
        orig_MET[key] = origen[key][MET_mask]   # el indice de subproceso sigue al mismo corte
    return jets, tracks, orig_MET

jets, tracks, orig_MET = build_objects(all_data, origen, MET_LowerBond,
                                       Pre_PT_jet, Pre_eta_jet,
                                       Pre_PT_track, Pre_eta_track)


# En este punto, los Jets y Tracks están formados por información de nivel
# recontrucción. Todo lo que involucra la branch Particle (taus truth y su
# matcheo con los tracks) vive en TruthTracks_analyzer.py.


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
# que cualquier subconjunto (top-50, |d0|<1mm) se dibuje como la fraccion que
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
               cuando la coleccion no tiene un evento por cada evento post-MET.
    propio=False -> normaliza con el total de tracks de la key.
    propio=True  -> normaliza con su propia suma (equivale a density).
    """
    if orig_eventos is None:
        orig_eventos = orig_MET[key]
    n = ak.to_numpy(ak.num(coleccion, axis=1))
    w = W_SUB[key][np.repeat(orig_eventos, n)]
    s = w.sum() if propio else NORM_TRK[key]
    return w / s if s else w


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


W_MET = {key: peso_ev(key) for key in orig_MET}    # una entrada por evento post-MET
W_TRK = {key: peso_trk(key, tracks[key]) for key in tracks}   # una entrada por track


# ============================================================================
# ===                                                                      ===
# ===                         Track Analysis                               ===
# ===                                                                      ===
# ============================================================================

print(' ')
print('====================')
print('   Track Analysis   ')
print('====================')
print(' ')

# Todo lo que compara los tracks contra los taus truth (branch Particle) esta en
# TruthTracks_analyzer.py. Aca quedan solo las series de nivel reconstruccion.


# ============================================================================
# 50 Tracks de mayor PT
# ============================================================================

# NUEVO: el ordenamiento por pT se movio al principio de la seccion porque ahora
#        casi todos los plots de abajo comparan "todos los tracks" contra el top-50.

print('Sorting tracks')

N_MAX = 50

def PT_hierachy_50_tracks(tracks_entry, N_MAX = 50):
    tracks_ordenados = {}
    for key, trk in tracks_entry.items():
        orden = ak.argsort(trk.pt, axis=1, ascending=False)
        tracks_ordenados[key] = trk[orden][:, :N_MAX]

    return tracks_ordenados

tracks_ord = PT_hierachy_50_tracks(tracks)

# Pesos por track del top-50. Es el mismo peso de evento que W_TRK, repetido tantas
# veces como tracks sobreviven al recorte, y normalizado por el total de tracks de la
# key: asi la curva del top-50 se lee como la fraccion que el recorte conserva.
W_TRK_ORD = {key: peso_trk(key, tracks_ord[key]) for key in tracks_ord}


# ============================================================================
# Eta, Phi and PT
# ============================================================================

print('Plotting Eta, Phi and PT Distributions of Tracks')

pt_data = {key: ak.to_numpy(ak.flatten(tracks[key].pt)) for key in tracks}
eta_data = {key: ak.to_numpy(ak.flatten(tracks[key].eta)) for key in tracks}
phi_data = {key: ak.to_numpy(ak.flatten(tracks[key].phi)) for key in tracks}

pt_data_ord = {key: ak.to_numpy(ak.flatten(tracks_ord[key].pt)) for key in tracks_ord}
eta_data_ord = {key: ak.to_numpy(ak.flatten(tracks_ord[key].eta)) for key in tracks_ord}
phi_data_ord = {key: ak.to_numpy(ak.flatten(tracks_ord[key].phi)) for key in tracks_ord}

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
        axes[0].hist(pt_data_ord[key], range=(lim_inf_pt, lim_sup_pt), **kw, label=f"{key} Top-{N_MAX} por pT", weights=W_TRK_ORD[key], color=COLOR_KEY[key], linestyle="--")

for j, (key, eta) in enumerate(eta_data.items()):
        axes[1].hist(eta, range=(lim_inf_eta, lim_sup_eta), **kw, label=f"{key}-Tracks", weights=W_TRK[key], color=COLOR_KEY[key])
        axes[1].hist(eta_data_ord[key], range=(lim_inf_eta, lim_sup_eta), **kw, label=f"{key} Top-{N_MAX} por pT", weights=W_TRK_ORD[key], color=COLOR_KEY[key], linestyle="--")

for k, (key, phi) in enumerate(phi_data.items()):
        axes[2].hist(phi, range=(lim_inf_phi, lim_sup_phi), **kw, label=f"{key}-Tracks", weights=W_TRK[key], color=COLOR_KEY[key])
        axes[2].hist(phi_data_ord[key], range=(lim_inf_phi, lim_sup_phi), **kw, label=f"{key} Top-{N_MAX} por pT", weights=W_TRK_ORD[key], color=COLOR_KEY[key], linestyle="--")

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
plt.savefig(f"{SubFolder_Tracks}/Tracks_distributions.png", dpi=300)
plt.close()


# ============================================================================
# 2D Eta and Phi
# ============================================================================

print('Plotting 2D Distributions tracks eta and phi')


list_keys = list(rutas.keys())
rango = [[-4, 4], [-4, 4]]

filas = [("Todos los tracks", eta_data,     phi_data),
         (f"Top-{N_MAX} por pT", eta_data_ord, phi_data_ord)]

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

plt.savefig(f"{SubFolder_Tracks}/2D-eta_phi_todos_vs_top50.png", dpi=300)
plt.close()


# ============================================================================
# Vertex Parameters -- D0 and Dz
# ============================================================================

print('Plotting Vertex Parameters')

d0_data = {key: ak.to_numpy(ak.flatten(tracks[key].d0)) for key in tracks}
dz_data = {key: ak.to_numpy(ak.flatten(tracks[key].dz)) for key in tracks}

d0_data_ord = {key: ak.to_numpy(ak.flatten(tracks_ord[key].d0)) for key in tracks_ord}
dz_data_ord = {key: ak.to_numpy(ak.flatten(tracks_ord[key].dz)) for key in tracks_ord}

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
        axes[0].hist(d0_data_ord[key], range=(lim_inf_d0, lim_sup_d0), **kw, label=f"{key} Top-{N_MAX} por pT", weights=W_TRK_ORD[key], color=COLOR_KEY[key], linestyle="--")

for j, (key, dz) in enumerate(dz_data.items()):
        axes[1].hist(dz, range=(lim_inf_dz, lim_sup_dz), **kw, label=f"{key}", weights=W_TRK[key], color=COLOR_KEY[key])
        axes[1].hist(dz_data_ord[key], range=(lim_inf_dz, lim_sup_dz), **kw, label=f"{key} Top-{N_MAX} por pT", weights=W_TRK_ORD[key], color=COLOR_KEY[key], linestyle="--")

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
plt.savefig(f"{SubFolder_Tracks}/Vertex_displacement.png", dpi=300)
plt.close()



# ============================================================================
# Tracks per Event
# ============================================================================

print('Plotting Number of Tracks per Event')

ntrk_data = {key: ak.to_numpy(ak.num(tracks[key], axis=1)) for key in tracks}
ntrk_ord_data = {key: ak.to_numpy(ak.num(tracks_ord[key], axis=1)) for key in tracks_ord}

lim_inf_ntrk, lim_sup_ntrk, p_debajo_ntrk, p_dentro_ntrk, p_encima_ntrk = f.calculo_rangos(0,250, list(ntrk_data.values()))

texto0 = (f"Debajo de {lim_inf_ntrk}: {p_debajo_ntrk:.2f}%\n"f"Dentro del rango : {p_dentro_ntrk:.2f}%\n"f"Encima de {lim_sup_ntrk} : {p_encima_ntrk:.2f}%")

plt.figure(figsize=(8,6))

plt.text(0.98, 0.97,texto0,transform=plt.gca().transAxes,ha="right",va="top",bbox=dict(facecolor="white", alpha=0.85))
plt.text(0.98, 0.8, Data_text_ID_tracks, transform=plt.gca().transAxes,
        ha="right", va="top", fontsize=10, family="DejaVu Serif")

# FIX: las dos curvas tenian density=True con rangos y bines distintos (250 bines sobre
#      0-250 contra 50 sobre 0-50), asi que cada una se normalizaba a su propia integral
#      y no se podian comparar. Ahora comparten rango y bines, y el peso es el de EVENTO
#      (W_MET), el mismo para las dos. Ademas el label de "All Tracks" no llevaba
#      la key, con lo que todas las muestras aparecian con la misma entrada en la leyenda.

for i, (key, ntrk) in enumerate(ntrk_data.items()):
        plt.hist(ntrk, bins=125, weights=W_MET[key], range=(lim_inf_ntrk, lim_sup_ntrk), histtype="step", linewidth=LW_TOTAL, label=f"{key} - All Tracks", color=COLOR_KEY[key])
        plt.hist(ntrk_ord_data[key], bins=125, weights=W_MET[key], range=(lim_inf_ntrk, lim_sup_ntrk), histtype="step", linewidth=LW_SUB, linestyle="--", label=f"{key} - Top-{N_MAX} por pT", color=COLOR_KEY[key])

        # desglose por subproceso de la multiplicidad total: es la variable que mas
        # separa un canal hadronico de uno leptonico, y la que hace que el peso de
        # track sea distinto del peso de evento.
        if len(subnombres[key]) > 1:
            for nombre, m, w, ls in por_subproceso(key, orig_MET[key], W_MET[key]):
                plt.hist(ntrk[m], bins=125, weights=w, range=(lim_inf_ntrk, lim_sup_ntrk),
                         histtype="step", linewidth=LW_SUB, linestyle=ls,
                         color=COLOR_KEY[key], label=f"   {nombre}")

plt.xlabel(r"Number of Tracks")
plt.ylabel("Fracción de eventos esperados")
plt.grid()
plt.legend(loc = 'upper right', fontsize=9)

plt.tight_layout()
plt.savefig(f"{SubFolder_Tracks}/Number_of_Tracks.png", dpi=300)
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

# Pesos de las dos colecciones de |d0| < 1 mm. Las dos tienen una entrada por evento
# post-MET, asi que alcanza el orig_MET por defecto.
W_TRK_NULL     = {key: peso_trk(key, null_D0_tracks[key])  for key in null_D0_tracks}
W_TRK_NULL_ORD = {key: peso_trk(key, null_tracks_ord[key]) for key in null_tracks_ord}


print('Kinematic distributions of Null Tracks ordered')

# Que parametros geometricos y distribuciones cinematicas tienen estos tracks?

def aplanar(diccionario, campo, sub=None):
    """dict muestra -> array plano. sub: key interna si el valor es un dict."""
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

pt_null, eta_null, phi_null = (aplanar(null_D0_tracks, c)  for c in ("pt", "eta", "phi"))
pt_null_ord, eta_null_ord, phi_null_ord = (aplanar(null_tracks_ord, c) for c in ("pt", "eta", "phi"))


SERIE_REF = "All tracks"      # define el rango y el cuadro de porcentajes

# Cada serie viaja con su diccionario de pesos: el peso de un track es el de su
# evento, asi que el peso depende de la coleccion (cambia la multiplicidad por
# evento) y no se puede compartir entre series.
paneles = [
    dict(series={SERIE_REF: (pt_data, W_TRK),
                 f"Top-{N_MAX} por pT": (pt_data_ord, W_TRK_ORD),
                 r"$|d_0| < 1$ mm": (pt_null, W_TRK_NULL),
                 rf"$|d_0| < 1$ mm, top-{N_MAX}": (pt_null_ord, W_TRK_NULL_ORD)},
         xlabel=r"$p_T$ [GeV]", rango=(0, 100),     unidad=" GeV", phi=False, loc="center right"),
    dict(series={SERIE_REF: (eta_data, W_TRK),
                 f"Top-{N_MAX} por pT": (eta_data_ord, W_TRK_ORD),
                 r"$|d_0| < 1$ mm": (eta_null, W_TRK_NULL),
                 rf"$|d_0| < 1$ mm, top-{N_MAX}": (eta_null_ord, W_TRK_NULL_ORD)},
         xlabel=r"$\eta$",      rango=(-5, 5),      unidad="",     phi=False, loc="upper right"),
    dict(series={SERIE_REF: (phi_data, W_TRK),
                 f"Top-{N_MAX} por pT": (phi_data_ord, W_TRK_ORD),
                 r"$|d_0| < 1$ mm": (phi_null, W_TRK_NULL),
                 rf"$|d_0| < 1$ mm, top-{N_MAX}": (phi_null_ord, W_TRK_NULL_ORD)},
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
plt.savefig(f"{SubFolder_Tracks}/Tracks_distributions_criteria.png", dpi=300)
plt.close()


print('Vertex distributions of Null Tracks ordered')

d0_null, dz_null         = (aplanar(null_D0_tracks, c)  for c in ("d0", "dz"))
d0_null_ord, dz_null_ord = (aplanar(null_tracks_ord, c) for c in ("d0", "dz"))

SERIE_REF = "All tracks"      # define el rango y el cuadro de porcentajes

paneles = [
    dict(series={SERIE_REF: (d0_data, W_TRK),
                 f"Top-{N_MAX} por pT": (d0_data_ord, W_TRK_ORD),
                 r"$|d_0| < 1$ mm": (d0_null, W_TRK_NULL),
                 rf"$|d_0| < 1$ mm, top-{N_MAX}": (d0_null_ord, W_TRK_NULL_ORD)},
         xlabel=r"$d_0$ [mm]", titulo="Transverse displacement (d0)",   rango=(-2,2),   unidad=" mm", loc="lower center"),
    dict(series={SERIE_REF: (dz_data, W_TRK),
                 f"Top-{N_MAX} por pT": (dz_data_ord, W_TRK_ORD),
                 r"$|d_0| < 1$ mm": (dz_null, W_TRK_NULL),
                 rf"$|d_0| < 1$ mm, top-{N_MAX}": (dz_null_ord, W_TRK_NULL_ORD)},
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
plt.savefig(f"{SubFolder_Tracks}/Vertex_displacement_criteria.png", dpi=300)
plt.close()


print('Plotting PT distributions of tracks ordered per event')

# Distribución de PT por evento de tracks_ord

N_EVENTOS = 9        # eventos aleatorios por muestra
SEED      = 42       # fijo, para que el plot sea reproducible

rng      = np.random.default_rng(SEED)
columnas = list(rutas.keys())

fig, axes = plt.subplots(1, len(columnas), figsize=(7 * len(columnas), 5),
                         sharex=True, sharey=True, squeeze=False)

for i_col, key in enumerate(columnas):
    ax     = axes[0][i_col]
    n_disp = len(tracks_ord[key])
    idxs   = np.sort(rng.choice(n_disp, size=min(N_EVENTOS, n_disp), replace=False))

    for idx in idxs:
        pt = ak.to_numpy(tracks_ord[key][idx].pt)
        pt_max = pt.max()

        nbins = int(pt_max * 1.25)

        ax.hist(pt, bins=nbins, histtype="step",
                linewidth=2, label=f"evento {idx} ({len(pt)} tracks)")

    ax.set_title(key)
    ax.set_xlabel(r"$p_T$ [GeV]")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

axes[0][0].set_ylabel("Tracks")

plt.tight_layout()
plt.savefig(f"{SubFolder_Tracks}/Tracks_ordered_PT_distribution_per_event.png", dpi=300)
plt.close()


# ============================================================================
# ===                                                                      ===
# ===                           JETS ANALYSIS                              ===
# ===                                                                      ===
# ============================================================================

print(' ')
print('====================')
print('    Jet Analysis    ')
print('====================')
print(' ')

# ============================================================================
# Selection and Observables buildup
# ============================================================================

def build_taus_and_bjets(jets_input):
    
    taus, bjets, NEvents, NTaus, NBjets = {}, {}, {}, {}, {}
    for key, d in jets_input.items():
        taus[key], bjets[key], NEvents[key], NTaus[key], NBjets[key] = f.Taus_and_bjets(d)
    return taus, bjets, NEvents, NTaus, NBjets

def build_selected_pairs(taus, bjets):
    out = {}
    for key in taus:
        # kinematic_hierarchical_order ahora devuelve tambien la mascara de la seleccion
        # 2tau+2b, para poder arrastrar el indice de subproceso hasta aca.
        t1, t2, bb1, bb2, tc, bc, mask = f.kinematic_hierarchical_order(taus[key], bjets[key])
        out[key] = {"tau1": t1, "tau2": t2, "b1": bb1, "b2": bb2,
                    "taus": tc, "bjets": bc, "mask": mask}
    return out

def build_observables(sel):
    obs = {}
    for key, s in sel.items():
        t1, t2, bb1, bb2 = s["tau1"], s["tau2"], s["b1"], s["b2"]
        tup_tt, tup_bb, tup_hh = f.PT_and_IM_of_products(t1, t2, bb1, bb2)

        obs[key] = {
            "m_tautau": tup_tt[0],  "m_bb": tup_bb[0],  "m_hh": tup_hh[0],
            "pt_tautau": tup_tt[1], "pt_bb": tup_bb[1], "pt_hh": tup_hh[1],
            "dR_tautau": t1.deltaR(t2),
            "dR_bb":     bb1.deltaR(bb2),
            "dR_hh": (t1+t2).deltaR(bb1 + bb2)
        }
    return obs


print('Identifying Taus and Bjets')

taus, bjets, NEvents, NTaus, NBjets = build_taus_and_bjets(jets)    # Selecciono los Taus y Bs de cada Dataset

print('Selection of 2tau+2bjets events')

Selection_dictionary = build_selected_pairs(taus, bjets)            # Recorto a eventos con al menos 2 Taus y 2 Bs, y los ordeno por Pt

print('Calculating Observables')

Observables = build_observables(Selection_dictionary)               # Calculo los observables de cada par de Taus y Bs seleccionados

ncols = len(Observables)



# ============================================================================
# Eventos que sobreviven a la selección de 2 Taus + 2 Bjets
# ============================================================================


N_events_selected = {key: len(sel["taus"]) for key, sel in Selection_dictionary.items()} # Si bien tomo la columna "taus", todos los eventos 
                                                                                         # seleccionados tienen al menos 2 Taus y 2 Bjets, 
                                                                                         # por lo que es equivalente a tomar "bjets" o "taus+bjets"


N_taus_selected = {key: ak.sum(ak.num(sel['taus'], axis=1)) for key, sel in Selection_dictionary.items()}
N_bjet_selected = {key: ak.sum(ak.num(sel['bjets'], axis=1)) for key, sel in Selection_dictionary.items()}

print('')
print('Average Number of Jets per Selected event (2tau+2bjet): ')
for key in Selection_dictionary.keys():
    print(f'{key}:')
    print('taus: ', N_taus_selected[key] / N_events_selected[key])
    print('bjets: ', N_bjet_selected[key] / N_events_selected[key])
    print('')

# ============================================================================
# Pesos
# ============================================================================

N_events_MET = {key: len(jets[key]) for key in jets}

def peso(a, N):
    """1/N por entrada: el histograma queda en fraccion de eventos."""
    n = len(a)
    return np.full(n, 1.0 / N) if N else np.zeros(n)


# Indice de subproceso despues de la seleccion 2tau+2b, y los pesos fisicos
# correspondientes a cada etapa. Los pesos estan normalizados a 1 sobre la key, con la
# mezcla dada por las secciones eficaces, de modo que las curvas de los subprocesos
# suman exactamente la curva total de la key.

orig_SEL = {key: orig_MET[key][ak.to_numpy(Selection_dictionary[key]["mask"])]
            for key in Selection_dictionary}

# W_MET ya quedo definido en la seccion de pesos, junto con W_TRK. peso_ev(key) y
# peso_fisico(key, orig_MET[key]) dan lo mismo: los dos usan W_SUB = xs_s / N_gen_s y
# normalizan sobre los eventos post-MET de la key.
W_SEL = {key: peso_fisico(key, orig_SEL[key]) for key in orig_SEL}   # una entrada por evento seleccionado


print('')
print('Mezcla por subproceso (pesada por xs), tras la seleccion 2tau+2b:')
for key in orig_SEL:
    print(f'{key}:')
    for nombre, m, w, _ in por_subproceso(key, orig_SEL[key], W_SEL[key]):
        print(f'   {nombre:<15} {int(m.sum()):>9,} eventos   peso {100*w.sum():>6.2f}%')
    print('')



# ============================================================================
# Aceptancies
# ============================================================================

print('Calculating Aceptancies')

def doubletag_events(j):
    dt = (j['TauTag'] == 1) & (j['BTag'] == 1)
    n_dt = int(ak.sum(ak.num(j[dt], axis=1) > 0))
    n_ev = len(j)
    return n_dt, 100 * n_dt / n_ev if n_ev else 0.0

lineas = [Data_text_ID_jets, ""]
lineas.append(f"{'Muestra':<18} {'Generados':>10} {'Pasan MET':>10} {'Acept. MET':>11} "
              f"{'Sel. 2t+2b':>11} {'Acept.':>8} {'Acept. tot.':>12} "
              f"{'Ev. doble tag':>14} {'% doble':>8}")
lineas.append("-" * 112)

for key in all_data:
    n_gen = len(all_data[key])
    n_met = len(jets[key])
    n_sel = len(Selection_dictionary[key]["taus"])

    acc_met = 100 * n_met / n_gen if n_gen else 0.0
    acc_sel = 100 * n_sel / n_met if n_met else 0.0
    acc_tot = 100 * n_sel / n_gen if n_gen else 0.0

    n_dt, pct_dt = doubletag_events(jets[key])

    # desglose por subproceso: la aceptancia puede ser muy distinta entre canales,
    # y esa diferencia es la que se propaga a eff_bkg en el calculo de significancia.
    if len(subnombres[key]) > 1:
        for i, nombre in enumerate(subnombres[key]):
            s_gen = int(np.sum(origen[key]   == i))
            s_met = int(np.sum(orig_MET[key] == i))
            s_sel = int(np.sum(orig_SEL[key] == i))
            lineas.append(f"  {nombre:<16} {s_gen:>10} {s_met:>10} "
                          f"{(100*s_met/s_gen if s_gen else 0.0):>10.2f}% {s_sel:>11} "
                          f"{(100*s_sel/s_met if s_met else 0.0):>7.2f}% "
                          f"{(100*s_sel/s_gen if s_gen else 0.0):>11.2f}%")

    lineas.append(f"{key:<18} {n_gen:>10} {n_met:>10} {acc_met:>10.2f}% "
                  f"{n_sel:>11} {acc_sel:>7.2f}% {acc_tot:>11.2f}% "
                  f"{n_dt:>14} {pct_dt:>7.2f}%")

texto = "\n".join(lineas)


print(' ')
print('===============================================================================')
print('JETs Cutflow Summary:')
print(' ')
print(texto)
_ = (Path(SubFolder_Jets) / "cutflow.txt").write_text(texto + "\n")
print(' ')
print('===============================================================================')
print(' ')

# ============================================================================
# Taus and Bjets per event
# ============================================================================

print('Plotting Num of Taus and Bjets per event')

lim_inf_Ntaus, lim_sup_Ntaus, p_debajo_Ntaus, p_dentro_Ntaus, p_encima_Ntaus = f.calculo_rangos(0, 10, list(NTaus.values()))
lim_inf_Nbjets, lim_sup_Nbjets, p_debajo_Nbjets, p_dentro_Nbjets, p_encima_Nbjets = f.calculo_rangos(0, 10, list(NBjets.values()))

texto_Ntaus = (f"Debajo de {lim_inf_Ntaus} GeV : {p_debajo_Ntaus:.2f}%\n"f"Dentro del rango : {p_dentro_Ntaus:.2f}%\n"f"Encima de {lim_sup_Ntaus} GeV : {p_encima_Ntaus:.2f}%")
texto_Nbjets = (f"Debajo de {lim_inf_Nbjets} GeV : {p_debajo_Nbjets:.2f}%\n"f"Dentro del rango : {p_dentro_Nbjets:.2f}%\n"f"Encima de {lim_sup_Nbjets} GeV : {p_encima_Nbjets:.2f}%")

kw = dict(bins=10, histtype="step", linewidth=LW_TOTAL)

fig, axes = plt.subplots(1, 2, figsize=(15,5), sharey=True)

axes[0].text(0.98, 0.97, Data_text_ID_jets, transform=axes[0].transAxes,
        ha="right", va="top", fontsize=10, family="DejaVu Serif")

# La curva gruesa es el total de la key; las finas son sus subprocesos, pesados por
# xs y normalizados por el total de la key, de modo que suman la curva gruesa.

for key, arr in NTaus.items():
    a = ak.to_numpy(arr)
    axes[0].hist(a, range=(lim_inf_Ntaus, lim_sup_Ntaus), color=COLOR_KEY[key],
                 weights=W_MET[key], **kw, label=key)
    if len(subnombres[key]) > 1:
        for nombre, m, w, ls in por_subproceso(key, orig_MET[key], W_MET[key]):
            axes[0].hist(a[m], range=(lim_inf_Ntaus, lim_sup_Ntaus), bins=10,
                         weights=w, histtype="step", linewidth=LW_SUB, linestyle=ls,
                         color=COLOR_KEY[key], label=f"   {nombre}")

axes[0].set_xlabel(r"Number of Taus per event")
axes[0].set_ylabel("Fracción de eventos esperados")
axes[0].legend(loc = "center right", fontsize=8)
axes[0].grid(alpha=0.3)

for key, arr in NBjets.items():
    a = ak.to_numpy(arr)
    axes[1].hist(a, range=(lim_inf_Nbjets, lim_sup_Nbjets), color=COLOR_KEY[key],
                 weights=W_MET[key], **kw, label=key)
    if len(subnombres[key]) > 1:
        for nombre, m, w, ls in por_subproceso(key, orig_MET[key], W_MET[key]):
            axes[1].hist(a[m], range=(lim_inf_Nbjets, lim_sup_Nbjets), bins=10,
                         weights=w, histtype="step", linewidth=LW_SUB, linestyle=ls,
                         color=COLOR_KEY[key], label=f"   {nombre}")

axes[1].set_xlabel(r"Number of b-jets per event")
axes[1].legend(loc = "center right")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{SubFolder_Jets}/Taus&Bjets_in_events.png", dpi=300)
plt.close()



# ============================================================================
# PT Distribution
# ============================================================================

print('Plotting PT Distribution of single particles')

tau1_pt_data = {key: ak.to_numpy(Selection_dictionary[key]["tau1"].pt) for key in Selection_dictionary}
tau2_pt_data = {key: ak.to_numpy(Selection_dictionary[key]["tau2"].pt) for key in Selection_dictionary}
bjet1_pt_data = {key: ak.to_numpy(Selection_dictionary[key]["b1"].pt) for key in Selection_dictionary}
bjet2_pt_data = {key: ak.to_numpy(Selection_dictionary[key]["b2"].pt) for key in Selection_dictionary}

pt_all = {key: [tau1_pt_data[key],tau2_pt_data[key],bjet1_pt_data[key],bjet2_pt_data[key]]
          for key in Selection_dictionary}

rangos = {key: f.calculo_rangos(0, 500, pt_all[key]) for key in pt_all}

textos_rangos_pt = {}
for key, (li, ls, p_deb, p_den, p_enc) in rangos.items():
    textos_rangos_pt[key] = (f"Debajo de {li} GeV: {p_deb:.2f}%\n"
                   f"Dentro del rango: {p_den:.2f}%\n"
                   f"Encima de {ls} GeV: {p_enc:.2f}%")
    
labels = [r"$\tau_{1, \text{vis}}$", r"$\tau_{2, \text{vis}}$", r"$b\text{-}jet_1$", r"$b\text{-}jet_2$"]

kw = dict(bins=50, range=(0,500), histtype="step", linewidth=2)

fig, axes = plt.subplots(1, len(Observables.keys()), figsize=(5.5*ncols,5), sharey=True, squeeze=False)
axes = axes[0]
for i, (key) in enumerate(Selection_dictionary.keys()):

    # Este panel ya tiene cuatro curvas (los cuatro objetos); desglosarlo ademas por
    # subproceso lo volveria ilegible. Se queda a nivel de key, pero con el peso fisico
    # W_SEL en lugar de 1/N, asi la mezcla entre subprocesos es la de las xs.
    W = W_SEL[key]

    axes[i].hist(tau1_pt_data[key], weights=W, **kw, label=labels[0])
    axes[i].hist(tau2_pt_data[key], weights=W, **kw, label=labels[1])
    axes[i].hist(bjet1_pt_data[key], weights=W, **kw, label=labels[2])
    axes[i].hist(bjet2_pt_data[key], weights=W, **kw, label=labels[3])
    axes[i].set_title(fr"{key}")
    axes[i].set_xlabel("pT [GeV]")
    axes[i].grid()
    axes[i].legend(loc = 'lower right')
    axes[i].text(0.98, 0.97, textos_rangos_pt[key], transform=axes[i].transAxes,
            ha="right", va="top", bbox=dict(facecolor="white", alpha=0.85))

axes[0].text(0.98, 0.8, Data_text_ID_jets, transform=axes[0].transAxes,
        ha="right", va="top", fontsize=10, family="DejaVu Serif")
axes[0].set_ylabel("Normalized Events")

plt.tight_layout()
plt.savefig(f"{SubFolder_Jets}/pt_distribution.png", dpi=300)
plt.close()



# ============================================================================
# Pairs Analysis - PT and IM
# ============================================================================

print('Plotting PT and IM Distribution of pairs')

filas = [
    ("pt_tautau", "pt_bb", (0, 600),  50, r"$p_T$ [GeV]",
     r"$p_T(\tau_{\mathrm{vis}}\tau_{\mathrm{vis}})$", r"$p_T(b\bar{b})$"),
    ("m_tautau",  "m_bb",  (15, 500), 30, r"Invariant Mass [GeV]",
     r"$M(\tau_{\mathrm{vis}}\tau_{\mathrm{vis}})$", r"$M(b\bar{b})$"),
]

ffig, axes = plt.subplots(2, len(Observables.keys()), figsize=(5.5*ncols, 10),
                         sharey='row', squeeze=False)

for r, (k_tt, k_bb, (lo, hi), nbins, xlabel, lab_tt, lab_bb) in enumerate(filas):
    for c, key in enumerate(Observables):
        ax = axes[r, c]
        li, ls, p_deb, p_den, p_enc = f.calculo_rangos(
            lo, hi, [Observables[key][k_tt], Observables[key][k_bb]])

        a_tt = ak.to_numpy(Observables[key][k_tt])
        a_bb = ak.to_numpy(Observables[key][k_bb])
        # dos curvas por panel: se queda a nivel de key, con el peso fisico
        w = W_SEL[key]

        kw = dict(bins=nbins, range=(li, ls), histtype="step", linewidth=2, weights=w)
        ax.hist(a_tt, label=lab_tt, **kw)
        ax.hist(a_bb, label=lab_bb, **kw)

        ax.set_xlabel(xlabel)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(alpha=0.3)

        txt = (f"Debajo de {li} GeV: {p_deb:.2f}%\n"
               f"Dentro del rango: {p_den:.2f}%\n"
               f"Encima de {ls} GeV: {p_enc:.2f}%")
        ax.text(0.98, 0.97, txt, transform=ax.transAxes, ha="right", va="top",
                fontsize=9, bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

        if r == 0:
            ax.set_title(fr'{key}')

axes[0, 0].set_ylabel("Fracción de eventos esperados")
axes[1, 0].set_ylabel("Fracción de eventos esperados")

axes[0, 0].text(0.98, 0.80, Data_text_ID_jets, transform=axes[0, 0].transAxes, ha="right", va="top",
         fontsize=9, family="DejaVu Serif")

plt.tight_layout(rect=(0, 0, 1, 0.93))
plt.savefig(f"{SubFolder_Jets}/pT_and_IM_pairs.png", dpi=300)
plt.close()



# ============================================================================
# Decayed Products IM
# ============================================================================


print('Plotting IM Distribution of (tatabb)')


Higgs_mass = {key: ak.to_numpy(Observables[key]["m_hh"]) for key in Observables}

w_higgs = {key: W_SEL[key] for key in Observables}   # peso fisico (xs) en lugar de 1/N

lim_inf_mhh, lim_sup_mhh, p_debajo_mhh, p_dentro_mhh, p_encima_mhh = f.calculo_rangos(130,1500, list(Higgs_mass.values()))

texto_Higgs = (f"Debajo de {lim_inf_mhh} GeV : {p_debajo_mhh:.2f}%\n"f"Dentro del rango : {p_dentro_mhh:.2f}%\n"f"Encima de {lim_sup_mhh} GeV : {p_encima_mhh:.2f}%")

plt.figure(figsize=(8,6))

plt.text(0.98, 0.84, Data_text_ID_jets, transform=plt.gca().transAxes,
        ha="right", va="top", fontsize=10, family="DejaVu Serif")

plt.text(0.98, 0.98,texto_Higgs,transform=plt.gca().transAxes,ha="right",va="top",bbox=dict(facecolor="white", alpha=0.85))

for key, arr in Higgs_mass.items():
    plt.hist(ak.to_numpy(arr), bins=40, density=False, range=(lim_inf_mhh, lim_sup_mhh),
             histtype="step", linewidth=LW_TOTAL, label=fr'{key}', weights= w_higgs[key],
             color=COLOR_KEY[key])

    # desglose por subproceso: las finas suman la gruesa
    if len(subnombres[key]) > 1:
        for nombre, m, w, ls in por_subproceso(key, orig_SEL[key], W_SEL[key]):
            plt.hist(ak.to_numpy(arr)[m], bins=40, range=(lim_inf_mhh, lim_sup_mhh),
                     histtype="step", linewidth=LW_SUB, linestyle=ls, color=COLOR_KEY[key],
                     label=f"   {nombre}", weights=w)

plt.xlabel(r"$M$ [GeV]")
plt.ylabel("Fracción de eventos esperados")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{SubFolder_Jets}/InvariantMass_distribution.png", dpi=300)
plt.close()




# ============================================================================
# Angular Analysis
# ============================================================================

print('Plotting Angular Distributions')

DeltaR_TT = {key: ak.to_numpy(Observables[key]["dR_tautau"]) for key in Observables}
DeltaR_BB = {key: ak.to_numpy(Observables[key]["dR_bb"]) for key in Observables}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16,6), sharey=True)

ax1.text(0.98, 0.80, Data_text_ID_jets, transform=ax1.transAxes,
        ha="right", va="top", fontsize=10, family="DejaVu Serif")

ax2.text(0.98, 0.80, Data_text_ID_jets, transform=ax2.transAxes,
        ha="right", va="top", fontsize=10, family="DejaVu Serif")

# FIX: kw traia density=True ademas de los weights, asi que la normalizacion por
#      1/N quedaba anulada por la de density.
kw = dict(bins=50,range=(0,6),histtype="step", linewidth=LW_TOTAL)

for key, arr in DeltaR_TT.items():
    ax1.hist(arr, weights=W_SEL[key], color=COLOR_KEY[key], **kw, label=fr"{key}")
    if len(subnombres[key]) > 1:
        for nombre, m, w, ls in por_subproceso(key, orig_SEL[key], W_SEL[key]):
            ax1.hist(arr[m], bins=50, range=(0,6), histtype="step", linewidth=LW_SUB,
                     linestyle=ls, color=COLOR_KEY[key], weights=w, label=f"   {nombre}")

ax1.set_xlabel(r"$\Delta R(\tau_{\text{vis}},\tau_{\text{vis}})$", fontsize=14)
ax1.set_ylabel("Fracción de eventos", fontsize=14)
ax1.grid(alpha=0.3)
ax1.legend(fontsize=9)

for key, arr in DeltaR_BB.items():
    ax2.hist(arr, weights=W_SEL[key], color=COLOR_KEY[key], **kw, label=fr"{key}")
    if len(subnombres[key]) > 1:
        for nombre, m, w, ls in por_subproceso(key, orig_SEL[key], W_SEL[key]):
            ax2.hist(arr[m], bins=50, range=(0,6), histtype="step", linewidth=LW_SUB,
                     linestyle=ls, color=COLOR_KEY[key], weights=w, label=f"   {nombre}")

ax2.set_xlabel(r"$\Delta R(b,\bar{b})$", fontsize=14)
ax2.grid(alpha=0.3)
ax2.legend(fontsize=9)

plt.tight_layout()
plt.savefig(f"{SubFolder_Jets}/DeltaR_distribution.png", dpi=300)
plt.close()


# ============================================================================
# 2D Analysis tau-tau and b-b
# ============================================================================

list_keys = list(DeltaR_TT.keys())
rango = [[0, 6], [0, 6]]
norm  = LogNorm(vmin=1, vmax=50)

fig, axes = plt.subplots(1, len(list_keys), figsize=(5.5*len(list_keys), 6),
                         sharex=True, sharey=True, squeeze=False)
axes = axes[0]

for ax, key in zip(axes, list_keys):
    x = ak.to_numpy(DeltaR_TT[key])
    y = ak.to_numpy(DeltaR_BB[key])
    h = ax.hist2d(x, y, bins=50, range=rango, cmap="magma", norm = norm, cmin=1)

    ax.set_facecolor("black")
    ax.set_title(key, fontsize=12)
    ax.set_xlabel(r"$\Delta R(\tau_{\rm vis},\tau_{\rm vis})$", fontsize=13)
    ax.text(0.02, 0.97, f"N = {len(x)}", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, color="white")
    ax.text(0.97, 0.99, Data_text_ID_jets, ha="right", va="top", transform=ax.transAxes,
         fontsize=9, family="DejaVu Serif", color = 'white')

axes[0].set_ylabel(r"$\Delta R(b,\bar{b})$", fontsize=13)

fig.colorbar(h[3], ax=axes, label="Eventos", fraction=0.025, pad=0.02)

plt.savefig(f"{SubFolder_Jets}/2D-DeltaR_por_muestra.png", dpi=300)
plt.close()



# ============================================================================
# Higgses Analysis
# ============================================================================

print(' ')
print('====================')
print('   Higgs Analysis   ')
print('====================')
print(' ')


# ============================================================================
# 2D PT Distribution of H(tautau) and H(bb)
# ============================================================================

print('Plotting PT correlation between leptonic and hadronic H')


pT_h_tautau = {key: ak.to_numpy(Observables[key]["pt_tautau"]) for key in Observables}
pt_h_bb = {key: ak.to_numpy(Observables[key]["pt_bb"]) for key in Observables}

rango = [[0, 500], [0, 500]]
# norm  = LogNorm(vmin=1, vmax=50)

fig, axes = plt.subplots(1, len(list_keys), figsize=(5.5*len(list_keys), 6),
                         sharex=True, sharey=True, squeeze=False)
axes = axes[0]

for ax, key in zip(axes, list_keys):
    x = ak.to_numpy(pT_h_tautau[key])
    y = ak.to_numpy(pt_h_bb[key])
    h = ax.hist2d(x, y, bins=50, range=rango, cmap="magma", cmin=1)
    

    ax.axline((0, 0), slope=1, color="red", linestyle="--", linewidth=1)
    ax.set_facecolor("black")
    ax.set_title(key, fontsize=12)
    ax.set_xlabel(r"$p_T(\tau \tau)$ [GeV]", fontsize=13)
    ax.text(0.02, 0.97, f"N = {len(x)}", transform=ax.transAxes,
            ha="left", va="top", fontsize=9, color="white")
    ax.text(0.97, 0.99, Data_text_ID_jets, ha="right", va="top", transform=ax.transAxes,
         fontsize=9, family="DejaVu Serif", color = 'white')

axes[0].set_ylabel(r"$p_T(bb)$ [GeV]", fontsize=13)

fig.colorbar(h[3], ax=axes, label="Eventos", fraction=0.025, pad=0.02)

fig.savefig(f"{SubFolder_Jets}/2D-PT_hpair_distribution.png", dpi=300)
plt.close()


# ============================================================================
# DR Distribution between H(tautau) and H(bb)
# ============================================================================

print('Plotting DR distribution of H(tautau) and H(bb)')

DR_of_Higgses = {key: ak.to_numpy(Observables[key]["dR_hh"]) for key in Observables}

lim_inf_dRhh, lim_sup_dRhh, p_debajo_dRhh, p_dentro_dRhh, p_encima_dRhh = f.calculo_rangos(0, 6, list(DR_of_Higgses.values()))

texto_Higgs = (f"Debajo de {lim_inf_dRhh} GeV : {p_debajo_dRhh:.2f}%\n"f"Dentro del rango : {p_dentro_dRhh:.2f}%\n"f"Encima de {lim_sup_dRhh} GeV : {p_encima_dRhh:.2f}%")

plt.figure(figsize=(8,6))

plt.text(0.98, 0.84, Data_text_ID_jets, transform=plt.gca().transAxes,
        ha="right", va="top", fontsize=10, family="DejaVu Serif")

plt.text(0.98, 0.98,texto_Higgs,transform=plt.gca().transAxes,ha="right",va="top",bbox=dict(facecolor="white", alpha=0.85))

# FIX: el peso se calculaba con `a`, que no es la variable del loop (es `arr`). `a`
#      quedaba con el valor de un loop anterior, asi que el largo no tenia por que
#      coincidir y el peso era el de otra distribucion.
for key, arr in DR_of_Higgses.items():
    plt.hist(ak.to_numpy(arr), bins=40, weights=W_SEL[key], range=(lim_inf_dRhh, lim_sup_dRhh), histtype="step", linewidth=LW_TOTAL, label=fr'{key}', color=COLOR_KEY[key])

    if len(subnombres[key]) > 1:
        for nombre, m, w, ls in por_subproceso(key, orig_SEL[key], W_SEL[key]):
            plt.hist(ak.to_numpy(arr)[m], bins=40, range=(lim_inf_dRhh, lim_sup_dRhh),
                     histtype="step", linewidth=LW_SUB, linestyle=ls, color=COLOR_KEY[key],
                     weights=w, label=f"   {nombre}")

plt.xlabel(r"$\Delta R(h_{\tau \tau}, h_{bb})$")
plt.ylabel("Fracción de eventos esperados")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(f"{SubFolder_Jets}/DR_Htautau_Hbb.png", dpi=300)
plt.close()
