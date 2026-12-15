import uproot as up
import awkward as ak
import matplotlib.pyplot as plt
import vector as vec
import numpy as np
import pandas as pd
import os
from pathlib import Path
from scipy import stats as st
from matplotlib.ticker import MultipleLocator, FuncFormatter
from matplotlib.colors import LogNorm

vec.register_awkward()

saving_path = '/home/gbarco/DiHiggsProject/RecAnalysis'

carpeta_truth = f'{saving_path}/Truth'

os.makedirs(carpeta_truth, exist_ok=True)

rutas = {
    'signal': "/mnt/R5/gbarco/BM500_gghhj_1800k/ROOTs/output_ggHH_bbtata_BP1_81_0_delphes_events.root",
}

truth_keys = ["Particle.PID", "Particle.Status", "Particle.D1", "Particle.D2", "Particle.M1", "Particle.M2",
              "Particle.Px", "Particle.Py", "Particle.Pz", "Particle.E",
              "Particle.X", "Particle.Y", "Particle.Z"]

def load_truth_taus(path, step_size="500 MB"):
    trozos = []
    for batch in up.iterate(f"{path}:Delphes", truth_keys, step_size=step_size):
        trozos.append(ak.zip({
            "px":  batch["Particle.Px"],
            "py":  batch["Particle.Py"],
            "pz":  batch["Particle.Pz"],
            "E":   batch["Particle.E"],
            "pid": batch["Particle.PID"],
            "status": batch["Particle.Status"],
            "M1":  batch["Particle.M1"],
            "M2":  batch["Particle.M2"],
            "D1":  batch["Particle.D1"],
            "D2":  batch["Particle.D2"],
            "vx":  batch["Particle.X"],
            "vy":  batch["Particle.Y"],
            "vz":  batch["Particle.Z"],
        }, with_name="Momentum4D"))
    return ak.concatenate(trozos)

signal_truth = load_truth_taus(rutas['signal'], step_size="500 MB")

# Tomo las partículas hijas de un tau, que no son taus ni fotones:

madre = signal_truth['M1']

# OJO: M1 = -1 significa "sin madre", pero en Python -1 indexa la ÚLTIMA partícula
# del evento. Sin guarda te devuelve un pid cualquiera, en silencio y sin error.
madre_segura = ak.where(madre >= 0, madre, 0)
pid_madre    = ak.where(madre >= 0, signal_truth['pid'][madre_segura], 0)

daughters_mask = ((abs(signal_truth['pid']) != 15)
                  & (abs(signal_truth['pid']) != 22)
                  & (abs(pid_madre) == 15))

daughters = signal_truth[daughters_mask]

# Tomo los taus

m1_ok = ak.where(signal_truth.M1 >= 0, signal_truth.M1, 0)       # las sin madre traen -1
madre = ak.where(signal_truth.M1 >= 0, signal_truth.pid[m1_ok], 0)

taus_del_higgs = signal_truth[(abs(signal_truth.pid) == 15) & (madre == 25)]

E_d = ak.to_numpy(ak.flatten(daughters.E))
E_ta = ak.to_numpy(ak.flatten(taus_del_higgs.E))

vx = ak.to_numpy(ak.flatten(daughters.vx))
vy = ak.to_numpy(ak.flatten(daughters.vy))
vz = ak.to_numpy(ak.flatten(daughters.vz))

l = np.sqrt(vx**2 + vy**2 + vz**2)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].hist(l, bins=50, range=(0, 5), histtype="step", linewidth=2)
axes[0].axvline(87.03e-3, color="k", ls="--", lw=1.2, label=r"$c\tau_\tau$")
axes[0].set_xlabel(r"$L$ [mm]")
axes[0].legend()

# axes[1].hist(E_d, bins=50, range=(0, 500), histtype="step", linewidth=2)
axes[1].hist(E_ta, bins=50, range=(0, 500), histtype="step", linewidth=2)
axes[1].set_xlabel(r"$E$ [GeV]")

for ax in axes:
    ax.set_ylabel("Hijas por bin")
#    ax.set_yscale('log')
    ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('vuelo_tau.png', dpi = 300)
plt.close()
