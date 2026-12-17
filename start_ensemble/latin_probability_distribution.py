import pandas as pd
from scipy.integrate import odeint
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
sns.set(font_scale=1.25)
from scipy.stats import qmc #function name >>> lhs

ELEMENTS = {}
#Tipping limits, see Schellnhuber, et al., 2016:
ELEMENTS["limits_GIS"]= [0.8, 3.2]
ELEMENTS["limits_AMOC"]= [1.4, 8.0]
ELEMENTS["limits_WAIS"] = [1.0, 3.0]
ELEMENTS["limits_Amazonas"] = [2.0, 6.0]
ELEMENTS["limits_NINO"] = [3.0, 6.0]
ELEMENTS["limits_REEF"]=[1.0, 2.0]
ELEMENTS["limits_WAM"]=[2.0, 3.5]
ELEMENTS["limits_AWSI"]=[4.5, 8.7]
ELEMENTS["limits_PERM"]=[3.0, 6.0]
# elements["limits_ASSI"] = [1.3, 2.9]

###################################################
# PFs as given in Kriegler, with sign changed depending on what newer GTPRs list
#TO GIS
ELEMENTS["pf_WAIS_to_GIS"] = [1, 2]
ELEMENTS["pf_AMOC_to_GIS"] = [0.1, 1.]
ELEMENTS["pf_AWSI_to_GIS"] = [1, 2]

# TO AMOC
ELEMENTS["pf_GIS_to_AMOC"] = [1., 10.]
ELEMENTS["pf_NINO_to_AMOC"] = [0.5, 2]
ELEMENTS["pf_WAIS_to_AMOC"] = [0.3, 3] #Also, weak, but stabilizing influence in GTPR2025
ELEMENTS["pf_PERM_to_AMOC"] = [1, 1.5]
ELEMENTS["pf_AWSI_to_AMOC"] = [1, 3]
# elements["pf_ASSI_to_AMOC"] = [0.1, 0.5]
# TO WAIS. Generally, WAIS tips so often in an "intermediate" temperature trajectory that any factor greater than 2 is unattainable
ELEMENTS["pf_NINO_to_WAIS"] = [1, 5]
ELEMENTS["pf_AMOC_to_WAIS"]= [1, 1.5]
# TODO
ELEMENTS["pf_GIS_to_WAIS"]= [1, 10 ] # ultra sketch. I dont know how they imagine a tenfold increase between ice sheets (having very similar limiting temperature and all...)
#TO AMAZ
ELEMENTS["pf_NINO_to_Amazonas"] = [1, 10] # TODO
ELEMENTS["pf_AMOC_to_Amazonas"]= [0.5, 1] # sketch. Probably stabilizing, regional variations
#TO NINO
ELEMENTS["pf_AMOC_to_NINO"] = [1, 2]
# # TO ASSI
ELEMENTS["pf_AWSI_to_PERM"] = [1, 2]
ELEMENTS["pf_AMOC_to_AWSI"] = [0.3, 1]
ELEMENTS["pf_AMOC_to_WAM"] = [1, 1.5]
ELEMENTS["pf_NINO_to_REEF"] = [1, 10]

# TIMINGS
# Rosser 2024
ELEMENTS["GIS_time"]=[1000, 15000]
ELEMENTS["AMOC_time"]=[15, 300]
ELEMENTS["WAIS_time"]=[500, 13000]
ELEMENTS["NINO_time"]=[25, 200]
ELEMENTS["Amazonas_time"]=[50, 200]
ELEMENTS["REEF_time"]=[10, 11]
ELEMENTS["WAM_time"]=[10, 500]
ELEMENTS["AWSI_time"]=[10, 100]
ELEMENTS["PERM_time"]=[10, 300]
# elements["ASSI_time"]=[10,50]

def update_limits():
    with open(r"C:\Users\lukas\Documents\PhD\Paper 1\TemperateCascade\start_ensemble\limits.json", "w") as file:
        json.dump(ELEMENTS, file)


def _scale(points, names, limits):
    lower, upper = limits[:, 0], limits[:, 1]
    is_log = np.array([n.startswith("pf") for n in names])
    lo = np.where(is_log, np.log10(np.where(is_log, lower, 1.0)), lower)
    hi = np.where(is_log, np.log10(np.where(is_log, upper, 1.0)), upper)
    scaled = lo + points * (hi - lo)
    scaled[:, is_log] = 10 ** scaled[:, is_log]
    return scaled


def default_groups(names, elements=("GIS", "WAIS", "AMOC"), types=True):
    """
    Parameter groups for grouped Sobol indices.

    element_<E>: limits_<E>, <E>_time and every outgoing link pf_<E>_to_* (everything that defines
                 E as a *source* of influence).
    all_pf / all_limits / all_time: all parameters of one type.
    """
    groups = {}
    for element in elements:
        members = [n for n in names
                   if n == f"limits_{element}" or n == f"{element}_time" or n.startswith(f"pf_{element}_to_")]
        if members:
            groups[f"element_{element}"] = members
    if types:
        groups["all_pf"] = [n for n in names if n.startswith("pf_")]
        groups["all_limits"] = [n for n in names if n.startswith("limits_")]
        groups["all_time"] = [n for n in names if n.endswith("_time")]
    return groups


def _validated_groups(groups, names):
    if groups is None:
        return {}
    if isinstance(groups, str):
        if groups != "default":
            raise ValueError("groups must be 'default', None or a dict {group_name: [parameter names]}.")
        return default_groups(names)
    groups = {str(g): list(members) for g, members in groups.items()}
    for group, members in groups.items():
        if group in names or group == "dummy":
            raise ValueError(f"Group name '{group}' collides with a parameter name.")
        unknown = [m for m in members if m not in names]
        if unknown or not members or len(set(members)) != len(members):
            raise ValueError(f"Group '{group}' must list unique, known model parameters (bad: {unknown}).")
    return groups


def sample_parameters(n_samples=100, mode="lhs", n_base=4096, dummy=True, seed=None, groups="default"):
    """
    mode="lhs":    Latin hypercube, n_samples rows (as before).
    mode="sobol":  Saltelli design for first- and total-order indices, optionally with group blocks.
                   Rows are ordered [A; B; AB_1; ...; AB_k; AB_G1; ...; AB_Gm], each block n_base rows.
                   AB_i is A with column i taken from B. AB_G is A with all columns of group G taken
                   from B (exact grouped indices). Returns (DataFrame, design_info).
                   Do not shuffle or filter the rows.

    groups: "default" (see default_groups), None (no group blocks) or {group_name: [parameter names]}.
            Every group adds one block, i.e. n_base more rows (= model runs) per group.
    """
    names = list(ELEMENTS.keys())
    limits = np.array(list(ELEMENTS.values()), dtype=float)
    k = len(names)

    if mode == "lhs":
        points = qmc.LatinHypercube(d=k, seed=seed).random(n_samples)
        return pd.DataFrame(_scale(points, names, limits), columns=names), None

    if mode != "sobol":
        raise ValueError(mode)

    group_defs = _validated_groups(groups, names)
    k_tot = k + int(dummy)                       # dummy is a unit-cube column, never scaled
    all_names = names + (["dummy"] if dummy else [])
    column = {name: i for i, name in enumerate(all_names)}
    m = int(np.log2(n_base))
    assert 2**m == n_base, "n_base must be a power of 2"
    base = qmc.Sobol(d=2 * k_tot, scramble=True, seed=seed).random_base2(m)
    A, B = base[:, :k_tot], base[:, k_tot:]

    blocks = [A, B]
    for i in range(k_tot):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        blocks.append(ABi)
    for members in group_defs.values():
        idx = [column[member] for member in members]
        ABg = A.copy()
        ABg[:, idx] = B[:, idx]
        blocks.append(ABg)
    unit = np.vstack(blocks)                     # (n_base*(k_tot+2+n_groups), k_tot)

    scaled = _scale(unit[:, :k], names, limits)  # model parameters only
    df = pd.DataFrame(scaled, columns=names)
    if dummy:
        df["dummy"] = unit[:, k]                 # ignored by the model
    info = {
        "mode": "sobol",
        "n_base": n_base,
        "k": k_tot,                              # single-parameter blocks (incl. dummy)
        "k_model": k,
        "dummy": bool(dummy),
        "parameter_names": names,
        "names": all_names,                      # order of the AB_i blocks
        "groups": group_defs,                    # {group name: member parameters}, order of the AB_G blocks
        "group_names": list(group_defs),
        "block_order": ["A", "B", *[f"AB_{n}" for n in all_names], *[f"AB_{g}" for g in group_defs]],
        "n_rows": n_base * (k_tot + 2 + len(group_defs)),
    }
    return df, info

def average_interaction_strengths(df=None):
    from earth_sys.timing import individual_timescales
    if not isinstance(df, pd.DataFrame):
        df = sample_parameters(1000)
    connection_names = df.columns[df.columns.str.startswith("pf")]
    pfs = df[connection_names]
    calibration_df = pd.read_csv(r"..\calibrations\interaction_calibration.csv", header=[0, 1], index_col=0)
    niki = pd.DataFrame({"GIS_to_AMOC": [526, 8507],
                        "AMOC_to_GIS": [-10.08, -1.23],
                        "AMOC_to_WAIS": [-0.7, 1.19],
                        "WAIS_to_AMOC": [-1538, 487],
                        "AMOC_to_PERM": [-2.65, -0.33],
                        "AMOC_to_Amazonas": [-1.33, 0.42]})
    for name in connection_names:
        columns = calibration_df[name[3:]].dropna()
        cause, effect = name.split("_")[1], name.split("_")[3]
        if cause in ["WAIS", "GIS"] and effect == "AMOC":
            results = pd.DataFrame(
                [individual_timescales(e_p.to_dict(), temp_offset=1)
                 for _, e_p in df.iterrows()],
                index=df.index
            )
            df[results.columns] = results
            interaction_temperatures = (np.interp(pfs[name], columns["pf"], columns["interaction_fac"])
                * df[f"limits_{effect}"] * df[f"{cause}_time"]
                * (np.sqrt(27/4) / (np.sqrt(12) - 3))) # additional division due to normalization in Niki's model bc both states normalized. See https://claude.ai/chat/a69794f8-6079-4d04-9e9d-443725594afc
        else:
            interaction_temperatures = (np.interp(pfs[name], columns["pf"], columns["interaction_fac"])
             *df[f"limits_{effect}"]*(np.sqrt(27 / 4) / (np.sqrt(12) - 3))) # additional division due to normalization in Niki's model. See https://claude.ai/chat/a69794f8-6079-4d04-9e9d-443725594afc
        print(f"Average {name}: {np.mean(interaction_temperatures)}")
        print(f"Quantiles {name}: {np.quantile(interaction_temperatures, [0.1, 0.9])}")
        if name[3:] in niki.columns:
            print(f"Niki: {niki[name[3:]].mean()}")




# limit_filename = r"start_ensemble\limits.json"
# with open(limit_filename, "r") as file:
#     elements = json.load(file)
if __name__ == "__main__":
    mode = "lhs"
    s_df, info = sample_parameters(500, mode=mode, n_base = 256)
    if mode=="sobol":
        print(f"{len(s_df)} rows: {info['k']} single blocks + {len(info['groups'])} group blocks + A, B")
    s_df.to_csv(f"{mode}_prob.txt", index=False)
    with open(f"{mode}_prob_info.json", "w") as file:
        json.dump(info, file, indent=2)
    # average_interaction_strengths()
    print("Finish")
# np.savetxt("latin_prob.txt", array_limits, delimiter=" ")


#Create .sh file to run on the cluster
# sh_file = np.array(sh_file)
# np.savetxt("latin_sh_file.txt", sh_file, delimiter=" ", fmt="%s")




#tipping ranges and plots
# GIS = array_limits.T[0]
# AMOC = array_limits.T[1]
# WAIS = array_limits.T[2]
# Amazonas = array_limits.T[3]
#
#
# plt.grid(True)
# plt.hist(GIS, 24, facecolor='c', alpha=0.5, label="GIS")
# plt.hist(AMOC, 25, facecolor='b', alpha=0.5, label="AMOC")
# plt.hist(WAIS, 47, facecolor='k', alpha=0.5, label="WAIS")
# plt.hist(Amazonas, 10, facecolor='g', alpha=0.5, label="Amazonas")
# plt.legend(loc='best')
# plt.xlabel("Tipping range [°C]")
# plt.ylabel("N [#]")
# plt.tight_layout()
# plt.savefig("latin_prob_TR.png")
# plt.savefig("latin_prob_TR.pdf")
# #plt.show()
# plt.clf()
# plt.close()
#
#
# #coupling strength
# WAIS_to_GIS = array_limits.T[4]
# AMOC_to_GIS = array_limits.T[5]
# GIS_to_AMOC = array_limits.T[6]
# WAIS_to_AMOC = array_limits.T[7]
# AMOC_to_WAIS = array_limits.T[8]
# GIS_to_WAIS = array_limits.T[9]
# AMOC_to_Amazonas_pos = array_limits.T[10]
#
#
# plt.grid(True)
# plt.hist(WAIS_to_GIS, 10, facecolor='c', alpha=0.5, label="WAIS_to_GIS")
# plt.hist(AMOC_to_GIS, 100, facecolor='b', alpha=0.5, label="AMOC_to_GIS")
# plt.hist(GIS_to_AMOC, 100, facecolor='k', alpha=0.5, label="GIS_to_AMOC")
# plt.hist(WAIS_to_AMOC, 30, facecolor='r', alpha=0.5, label="WAIS_to_AMOC")
# plt.hist(AMOC_to_WAIS, 5, facecolor='#2D9575', alpha=0.5, label="AMOC_to_WAIS")
# plt.hist(GIS_to_WAIS, 100, facecolor='#8E58C3', alpha=0.5, label="GIS_to_WAIS")
# plt.hist(AMOC_to_Amazonas_pos, 40, facecolor='#FF5733', alpha=0.5, label="AMOC_to_Amazonas")
# plt.legend(loc='best')
# plt.xlabel("Probability fraction [a.u.]")
# plt.ylabel("N [#]")
# plt.tight_layout()
# plt.savefig("latin_prob_PF.png")
# plt.savefig("latin_prob_PF.pdf")
# #plt.show()
# plt.clf()
# plt.close()