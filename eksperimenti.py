"""
Eksperimenti za projekat "Naučeni Bloomovi filteri".

Pokretanje (iz foldera projekta):   python eksperimenti.py
Trajanje: nekoliko minuta (najduže: treniranje kandidata za model i mjerenje vremena).

Rezultati:  rezultati/tabele/*.csv,  rezultati/grafici/*.pdf|png

Podjela podataka (jedan fiksni seed = 42): i ključevi (zlonamjerni URL-ovi) i
bezopasni URL-ovi dijele se 60 / 20 / 20 na trening, validaciju i test.
  trening     -> samo treniranje modela
  validacija  -> izbor modela, pragova (tau, f1, f2), PLBF regiona i broja regiona k
  test        -> samo konačno mjerenje (FPR, AUC)
Filteri i dalje sadrže SVE ključeve iz K (0 lažno negativnih).

Eksperimenti (svi na istom, glavnom modelu, izabranom u E0):
  E0  model: izbor glavnog modela i raspodjela score-a
  E1  memorija naspram ciljanog FPR-a: klasični Bloom, LBF, sandwich, PLBF
  E2  vrijeme upita po fazama
  E3  promjena raspodjele upita: nova vrsta prijetnje (phishing)
  E4  naša izmjena PLBF-a (PLBF+): izbor broja regiona i pakovani bitovi
"""

import csv
import glob
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

import modeli  # noqa: E402
import naucni_bloom as nb  # noqa: E402

KORIJEN = os.path.dirname(os.path.abspath(__file__))
PODACI = os.path.join(KORIJEN, "podaci", "malicious_phish.csv")
DIR_TAB = os.path.join(KORIJEN, "rezultati", "tabele")
DIR_GRAF = os.path.join(KORIJEN, "rezultati", "grafici")
os.makedirs(DIR_TAB, exist_ok=True)
os.makedirs(DIR_GRAF, exist_ok=True)

SEED = 42
CILJANE_FPR = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
F_GLAVNI = 0.01          # ciljani FPR za izbor modela, E2 i grafikone s jednim F
KIB = 8 * 1024           # bita u KiB

STRUKTURE = [nb.KlasicniFilter, nb.NauceniFilter, nb.SandwichFilter, nb.PLBF]

# ---------------------------------------------------------------------------
# Izgled grafikona (pravila: bez okvira i pozadine, svijetle oznake, direktne
# oznake umjesto legende, malo nezasićenih boja, stupci od nule)
# ---------------------------------------------------------------------------
BOJE = {"Klasični Bloom": "#8c8c8c", "LBF (Kraska)": "#d9874c", "Sandwich": "#5b8fc9",
        "PLBF": "#2a9d8f", "PLBF+": "#1d5f57"}
MARKERI = {"Klasični Bloom": "o", "LBF (Kraska)": "s", "Sandwich": "^", "PLBF": "D", "PLBF+": "D"}
SIVA_TEKST = "#5a5a5a"
SIVA_SVIJETLA = "#c8c8c8"
NARANDZASTA = "#e08a4f"
LJUBICASTA = "#8f7ab8"
plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#b4b4b4", "axes.labelcolor": SIVA_TEKST, "axes.titlecolor": "#333333",
    "xtick.color": SIVA_TEKST, "ytick.color": SIVA_TEKST,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#ececec", "grid.linewidth": 0.6,
    "lines.linewidth": 1.6, "lines.markersize": 4.5, "legend.frameon": False,
    "axes.axisbelow": True,
})
ZAREZ = mticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def z(v, dec=1):
    """Broj s decimalnim zarezom (za oznake na grafikonima)."""
    return f"{v:.{dec}f}".replace(".", ",")


def spremi_csv(ime, redovi):
    with open(os.path.join(DIR_TAB, ime + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(redovi[0].keys()))
        w.writeheader()
        w.writerows(redovi)


def spremi_graf(fig, ime):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(DIR_GRAF, f"{ime}.{ext}"))
    plt.close(fig)


def ispisi(redovi):
    kol = list(redovi[0].keys())

    def fmt(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)
    sir = [max(len(c), *(len(fmt(r[c])) for r in redovi)) for c in kol]
    print(" | ".join(c.rjust(s) for c, s in zip(kol, sir)))
    for r in redovi:
        print(" | ".join(fmt(r[c]).rjust(s) for c, s in zip(kol, sir)))


def bita_po_kljucu(kib, n):
    return kib * KIB / n


# ===========================================================================
# Priprema podataka
# ===========================================================================

def pripremi():
    t0 = time.perf_counter()
    urlovi, oznake, stat = nb.ucitaj_skup(PODACI)
    print("PODACI:", stat)

    rng = np.random.default_rng(SEED)
    zlonamjerni = np.flatnonzero(oznake != "benign")
    bezopasni = np.flatnonzero(oznake == "benign")
    k_tr, k_val, k_test = nb.podijeli_60_20_20(zlonamjerni, rng)
    b_tr, b_val, b_test = nb.podijeli_60_20_20(bezopasni, rng)
    podjela = {"k_tr": k_tr, "k_val": k_val, "k_test": k_test,
               "b_tr": b_tr, "b_val": b_val, "b_test": b_test, "K": zlonamjerni}
    for a in ("k_tr", "k_val", "k_test", "b_tr", "b_val", "b_test"):
        stat[f"n_{a}"] = len(podjela[a])
    spremi_csv("e0_podaci", [stat])
    graf_klase(stat)
    print(f"Ključevi K: {len(zlonamjerni):,} = {len(k_tr):,} / {len(k_val):,} / {len(k_test):,}")
    print(f"Bezopasni:  {len(bezopasni):,} = {len(b_tr):,} / {len(b_val):,} / {len(b_test):,}")

    putanja_osobina = os.path.join(KORIJEN, "podaci", "osobine.npy")
    if os.path.exists(putanja_osobina):
        X = np.load(putanja_osobina)
    else:
        X = nb.matrica_osobina(urlovi)
        np.save(putanja_osobina, X)
    H1, H2 = nb.hashevi(urlovi)
    print(f"Osobine i hash vrijednosti: {time.perf_counter() - t0:.1f} s, X = {X.shape}")
    return urlovi, oznake, X, H1, H2, podjela


def graf_klase(stat):
    """Broj URL-ova po kategoriji nakon čišćenja (zlonamjerne kategorije su ključevi)."""
    klase = [("benign", stat["klasa_benign"]), ("defacement", stat["klasa_defacement"]),
             ("phishing", stat["klasa_phishing"]), ("malware", stat["klasa_malware"])]
    fig, ax = plt.subplots(figsize=(4.8, 2.6))
    y = np.arange(len(klase))[::-1]
    ax.barh(y, [v for _, v in klase], color=[SIVA_SVIJETLA] + [NARANDZASTA] * 3, height=0.62)
    ax.set_yticks(y, [k for k, _ in klase])
    for yi, (_, v) in zip(y, klase):
        ax.text(v + 6000, yi, f"{v:,}".replace(",", " "), va="center", fontsize=8, color=SIVA_TEKST)
    n_k = sum(v for k, v in klase if k != "benign")
    ax.plot([200000, 200000], [y[3] - 0.3, y[1] + 0.3], color=NARANDZASTA, linewidth=0.9)
    ax.text(210000, (y[1] + y[3]) / 2, f"ključevi K\n{n_k:,}".replace(",", " "), va="center",
            fontsize=8, color=NARANDZASTA)
    ax.set_xlim(0, 520000)
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_color(SIVA_SVIJETLA)
    ax.grid(False)
    ax.set_title("Broj URL-ova po kategoriji nakon čišćenja", loc="left")
    fig.tight_layout()
    spremi_graf(fig, "e0_klase")


# ===========================================================================
# Zajedničko: gradnja struktura i memorija
# ===========================================================================

def izgradi(Klasa, F, model_bita, H1, H2, skor, K, b_val):
    """Gradi strukturu nad SVIM ključevima K; pragove/regione bira na validaciji."""
    if Klasa is nb.KlasicniFilter:
        f = Klasa(F).izgradi(H1, H2, K)
    else:
        f = Klasa(F, model_bita).izgradi(H1, H2, K, skor=skor, validacijski_nekljucevi=b_val)
    fn = int((~f.upit_niz(H1, H2, skor, K)).sum())
    assert fn == 0, f"{Klasa.ime}: {fn} lažno negativnih!"
    return f


def fpr(f, H1, H2, skor, indeksi):
    return float(f.upit_niz(H1, H2, skor, indeksi).mean())


# ===========================================================================
# E0: izbor glavnog modela
# ===========================================================================

def procjena_plbf_validacija(skor, podjela, H1, H2, model_bita, n_ukupno):
    """
    Ukupna memorija PLBF-a pri F_GLAVNI procijenjena SAMO na validaciji:
    regioni i stope iz validacijskih ključeva i validacijskih bezopasnih URL-ova,
    a memorija filtera preračunata na veličinu cijelog skupa K.
    """
    f = nb.PLBF(F_GLAVNI, 0).izgradi(H1, H2, podjela["k_val"], skor=skor,
                                     validacijski_nekljucevi=podjela["b_val"])
    filteri = f.memorija_bita() * n_ukupno / len(podjela["k_val"])
    return filteri, filteri + model_bita


def izaberi_model(urlovi, X, H1, H2, podjela):
    """
    Trenira sve kandidate na treningu i bira glavni model po jednom pravilu,
    zadanom unaprijed: najmanja procijenjena ukupna memorija PLBF-a (model +
    filteri) pri FPR 1 %, računata samo na validacijskom skupu.
    """
    kt, kv, bt, bv = podjela["k_tr"], podjela["k_val"], podjela["b_tr"], podjela["b_val"]
    tren = np.concatenate([kt, bt])
    y = np.concatenate([np.ones(len(kt)), np.zeros(len(bt))])
    yv = np.concatenate([np.ones(len(kv)), np.zeros(len(bv))])
    n_K = len(podjela["K"])
    redovi, istrenirani = [], {}
    for m in modeli.kandidati(SEED):
        t0 = time.perf_counter()
        m.treniraj(urlovi, X, tren, y)
        t_tren = time.perf_counter() - t0
        skor = m.score_svi(urlovi, X)
        auc_val = roc_auc_score(yv, np.concatenate([skor[kv], skor[bv]]))
        filt, uk = procjena_plbf_validacija(skor, podjela, H1, H2, m.teorijska_bita, n_K)
        istrenirani[m.ime] = (m, skor)
        redovi.append({"model": m.ime, "opis": m.opis, "auc_validacija": auc_val,
                       "model_teor_KiB": m.teorijska_bita / KIB,
                       "model_pickle_KiB": m.pickle_bajta / 1024,
                       "trening_s": t_tren,
                       "plbf_filteri_val_KiB": filt / KIB,
                       "plbf_ukupno_val_KiB": uk / KIB})
        print(f"  {m.ime:18s} AUC(val) {auc_val:.3f}  model {m.teorijska_bita / KIB:8.1f} KiB"
              f"  PLBF ukupno (val) {uk / KIB:7.1f} KiB  trening {t_tren:5.1f} s", flush=True)
    glavni = min(redovi, key=lambda r: r["plbf_ukupno_val_KiB"])["model"]
    for r in redovi:
        r["izabran"] = r["model"] == glavni
    return istrenirani[glavni], redovi


def graf_odabir_modela(redovi, klasicni_kib):
    """Ukupna memorija PLBF-a (model + filteri) za svaki kandidat, uz klasični filter."""
    r = sorted(redovi, key=lambda x: -x["plbf_ukupno_val_KiB"])
    xmax = 460
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    y = np.arange(len(r))
    for i, x in enumerate(r):
        mdl, uk = x["model_teor_KiB"], x["plbf_ukupno_val_KiB"]
        boja_m = NARANDZASTA if x["izabran"] else "#e9c3a6"
        boja_f = "#2a9d8f" if x["izabran"] else "#a9d3cd"
        ax.barh(i, min(mdl, xmax), color=boja_m, height=0.6)
        if mdl < xmax:
            ax.barh(i, min(uk, xmax) - mdl, left=mdl, color=boja_f, height=0.6)
        oznaka = f"{uk:.0f} KiB".replace(".", ",") + ("  ►" if uk > xmax else "")
        ax.text(min(uk, xmax) + 5, i, oznaka, va="center", fontsize=8,
                color="#333333" if x["izabran"] else SIVA_TEKST,
                fontweight="bold" if x["izabran"] else "normal")
    ax.set_yticks(y, [f"{x['model']}  (AUC {z(x['auc_validacija'], 3)})" for x in r])
    for lbl, x in zip(ax.get_yticklabels(), r):
        if x["izabran"]:
            lbl.set_fontweight("bold")
            lbl.set_color("#333333")
    ax.axvline(klasicni_kib, color=SIVA_TEKST, linestyle="--", linewidth=0.9)
    ax.text(klasicni_kib + 4, len(r) - 0.45, f"klasični Bloom: {klasicni_kib:.0f} KiB",
            fontsize=8, color=SIVA_TEKST)
    gornji = len(r) - 1
    mg = r[gornji]
    if mg["model_teor_KiB"] < xmax:
        ax.text(min(mg["model_teor_KiB"], xmax) / 2, gornji + 0.42, "model", ha="center",
                fontsize=7.5, color=NARANDZASTA)
        ax.text((mg["model_teor_KiB"] + min(mg["plbf_ukupno_val_KiB"], xmax)) / 2, gornji + 0.42,
                "filteri", ha="center", fontsize=7.5, color="#2a9d8f")
    ax.set_xlim(0, xmax + 60)
    ax.set_ylim(-0.6, len(r) - 0.1)
    ax.set_xlabel("ukupna memorija PLBF-a pri FPR 1 % (KiB, procjena na validaciji)")
    ax.grid(False)
    ax.spines["left"].set_color(SIVA_SVIJETLA)
    fig.tight_layout()
    spremi_graf(fig, "e0_odabir_modela")


def graf_raspodjela_score(skor, kljucevi, nekljucevi, pragovi):
    """
    Raspodjela score-a s tri boje: dio koji dijele obje grupe (preklapanje),
    dio samo bezopasnih i dio samo zlonamjernih. Vertikalne linije: pragovi tau.
    Donji panel je isti grafikon s uvećanom y osom (0-5 %), da se vidi preklapanje.
    """
    korpe = np.linspace(0, 1, 41)
    hb = np.histogram(skor[nekljucevi], korpe)[0] / len(nekljucevi) * 100
    hk = np.histogram(skor[kljucevi], korpe)[0] / len(kljucevi) * 100
    zaj = np.minimum(hb, hk)
    sir = korpe[1] - korpe[0]
    x = korpe[:-1]
    vrh = max(hb.max(), hk.max())
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True,
                                   gridspec_kw={"height_ratios": [1.5, 1]})
    for ax in (ax1, ax2):
        ax.bar(x, zaj, width=sir, align="edge", color=LJUBICASTA, linewidth=0)
        ax.bar(x, hb - zaj, bottom=zaj, width=sir, align="edge", color=SIVA_SVIJETLA, linewidth=0)
        ax.bar(x, hk - zaj, bottom=zaj, width=sir, align="edge", color=NARANDZASTA, linewidth=0)
        for _, tau in pragovi:
            ax.axvline(tau, color="#333333", linestyle="--", linewidth=0.8)
        ax.yaxis.set_major_formatter(ZAREZ)
    ax1.set_ylim(0, vrh * 1.08)
    ax2.set_ylim(0, 5)
    ax1.text(x[0] + sir * 1.3, hb[0] * 0.95, "samo bezopasni", fontsize=8, color=SIVA_TEKST,
             va="top")
    ax1.text(x[-1] - sir * 0.3, hk[-1] * 0.95, "samo zlonamjerni", fontsize=8,
             color=NARANDZASTA, va="top", ha="right")
    for i, (opis, tau) in enumerate(pragovi):
        ax1.annotate(f"τ = {z(tau, 3)} ({opis})", xy=(tau, vrh * (0.62 - 0.17 * i)),
                     xytext=(0.5, vrh * (0.62 - 0.17 * i)), fontsize=7.5, color="#333333",
                     va="center", arrowprops={"arrowstyle": "->", "color": "#333333",
                                              "linewidth": 0.6})
    iz = int(np.argmax(np.where(x > 0.2, zaj, -1)))
    ax2.annotate("preklapanje: obje grupe imaju\nURL-ove s ovim score-om", xy=(x[iz] + sir / 2,
                 zaj[iz] * 0.6), xytext=(0.3, 3.6), fontsize=8, color=LJUBICASTA,
                 arrowprops={"arrowstyle": "-", "color": LJUBICASTA, "linewidth": 0.7})
    ax2.text(0.62, 4.7, "uvećano: y osa 0–5 %", ha="left", va="top", fontsize=7.5,
             color=SIVA_TEKST, style="italic")
    ax1.set_xlim(0, 1)
    ax2.xaxis.set_major_formatter(ZAREZ)
    ax2.set_xlabel("score modela s(x)")
    ax1.set_ylabel("udio URL-ova\nsvoje grupe (%)")
    ax2.set_ylabel("udio (%)")
    fig.tight_layout()
    spremi_graf(fig, "e0_raspodjela_score")


def e0_metrike(skor, H1, H2, podjela, model_bita):
    """Metrike glavnog modela na testu: AUC i (TPR, FPR) modela na pragovima LBF-a."""
    kt, bt = podjela["k_test"], podjela["b_test"]
    y = np.concatenate([np.ones(len(kt)), np.zeros(len(bt))])
    auc = roc_auc_score(y, np.concatenate([skor[kt], skor[bt]]))
    redovi, pragovi = [], []
    for F in (0.01, 0.001):
        lbf = izgradi(nb.NauceniFilter, F, model_bita, H1, H2, skor, podjela["K"], podjela["b_val"])
        redovi.append({"ciljani_fpr": F, "auc_test": auc, "tau": lbf.tau,
                       "tpr_modela_test": float((skor[kt] >= lbf.tau).mean()),
                       "fpr_modela_test": float((skor[bt] >= lbf.tau).mean()),
                       "fpr_modela_validacija": lbf.fp_val})
        pragovi.append((f"LBF, FPR {z(100 * F, 1 if F < 0.01 else 0)} %", lbf.tau))
    return redovi, pragovi


# ===========================================================================
# E1: memorija naspram ciljanog FPR-a
# ===========================================================================

def e1(H1, H2, skor, model, podjela):
    K, b_val, b_test = podjela["K"], podjela["b_val"], podjela["b_test"]
    n_K = len(K)
    redovi = []
    for F in CILJANE_FPR:
        for S in STRUKTURE:
            f = izgradi(S, F, model.teorijska_bita, H1, H2, skor, K, b_val)
            mb = 0 if S is nb.KlasicniFilter else model.teorijska_bita
            kib = f.memorija_bita() / KIB
            redovi.append({
                "ciljani_fpr": F, "filter": S.ime, "memorija_KiB": kib,
                "bita_po_kljucu": bita_po_kljucu(kib, n_K),
                "filteri_KiB": (f.memorija_bita() - mb) / KIB, "model_KiB": mb / KIB,
                "fpr_test": fpr(f, H1, H2, skor, b_test), "lazno_negativni": 0,
                "tau": getattr(f, "tau", ""), "fp_modela_val": getattr(f, "fp_val", ""),
                "f1": getattr(f, "f1", ""),
                "tau_na_rubu": getattr(f, "tau_na_rubu", ""),
                "f1_na_rubu": getattr(f, "f1_na_rubu", "")})
    return redovi


def e1_primjer(H1, H2, skor, model, podjela):
    """Parametri koje je optimizacija izabrala (za objašnjenje zašto LBF gubi pri 0,1 %)."""
    K, b_val = podjela["K"], podjela["b_val"]
    redovi = []
    for F, S in ((0.01, nb.NauceniFilter), (0.001, nb.NauceniFilter), (0.001, nb.SandwichFilter)):
        f = izgradi(S, F, model.teorijska_bita, H1, H2, skor, K, b_val)
        u_rez = int((skor[K] < f.tau).sum())
        if S is nb.SandwichFilter:
            poc = f.pocetni.memorija_bita() / KIB if f.pocetni else 0.0
            rez, fb = f.rezervni.memorija_bita() / KIB, f.f2
        else:
            poc, rez, fb = 0.0, f.bf.memorija_bita() / KIB, f.f_b
        redovi.append({"ciljani_fpr": F, "filter": S.ime, "tau": f.tau,
                       "fp_modela_val": f.fp_val, "f1": getattr(f, "f1", 1.0),
                       "fpr_backup": fb, "kljuceva_u_backup": u_rez,
                       "udio_kljuceva_u_backup": u_rez / len(K),
                       "pocetni_KiB": poc, "backup_KiB": rez,
                       "ukupno_KiB": f.memorija_bita() / KIB})
    return redovi


def e1_regioni(H1, H2, skor, model, podjela):
    K = podjela["K"]
    f = izgradi(nb.PLBF, F_GLAVNI, model.teorijska_bita, H1, H2, skor, K, podjela["b_val"])
    granice = np.concatenate([[0.0], f.pragovi, [1.0]])
    reg = np.searchsorted(f.pragovi, skor[K], side="right")
    return [{"region": i + 1, "score_od": float(granice[i]), "score_do": float(granice[i + 1]),
             "udio_kljuceva_g": float(f.g[i]), "udio_val_nekljuceva_h": float(f.h[i]),
             "fpr_regiona": float(f.f[i]), "kljuceva": int((reg == i).sum()),
             "memorija_KiB": (bf.memorija_bita() / KIB) if bf else 0.0}
            for i, bf in enumerate(f.filteri)]


def oznake_na_kraju(ax, tacke, x, min_razmak):
    """Direktne oznake linija na desnom kraju, razmaknute da se ne preklapaju."""
    tacke = sorted(tacke, key=lambda t: t[1])
    poz = []
    for ime, yv in tacke:
        yp = yv if not poz else max(yv, poz[-1] + min_razmak)
        poz.append(yp)
        ax.text(x, yp, ime, va="center", fontsize=8, color=BOJE[ime])


def graf_e1(redovi, n_K):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.5), gridspec_kw={"width_ratios": [1.35, 1]})
    kraj = []
    for S in STRUKTURE:
        r = [x for x in redovi if x["filter"] == S.ime]
        xs = [100 * x["ciljani_fpr"] for x in r]
        ax1.plot(xs, [x["bita_po_kljucu"] for x in r], color=BOJE[S.ime], marker=MARKERI[S.ime],
                 linestyle="--" if S is nb.KlasicniFilter else "-")
        ax2.plot(xs, [100 * x["fpr_test"] for x in r], color=BOJE[S.ime], marker=MARKERI[S.ime],
                 linestyle="none")
        kraj.append((S.ime, r[-1]["bita_po_kljucu"]))
    oznake_na_kraju(ax1, kraj, 5.8, 0.55)
    ax1.set_xscale("log")
    ax1.set_xlim(0.08, 30)
    ax1.set_xticks([0.1, 0.2, 0.5, 1, 2, 5])
    ax1.xaxis.set_major_formatter(ZAREZ)
    ax1.xaxis.set_minor_locator(mticker.NullLocator())
    ax1.spines["bottom"].set_bounds(0.08, 5.5)
    ax1.set_ylim(0, None)
    ax1.yaxis.set_major_formatter(ZAREZ)
    ax1.set_xlabel("ciljani FPR (%, log. skala)")
    ax1.set_ylabel("ukupna memorija (bita po ključu)")
    ax1.set_title("(a) memorija: filteri + model", loc="left")
    lim = [0.08, 6]
    ax2.plot(lim, lim, color="#333333", linewidth=0.7, linestyle=":")
    ax2.text(2.6, 1.6, "izmjereni = ciljani", fontsize=7.5, color="#333333", rotation=38)
    for ax in (ax2,):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5])
        ax.set_yticks([0.1, 0.2, 0.5, 1, 2, 5])
        ax.xaxis.set_major_formatter(ZAREZ)
        ax.yaxis.set_major_formatter(ZAREZ)
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax2.set_xlabel("ciljani FPR (%, log. skala)")
    ax2.set_ylabel("izmjereni FPR na testu (%, log. skala)")
    ax2.set_title("(b) izmjereni naspram ciljanog FPR-a", loc="left")
    fig.tight_layout()
    spremi_graf(fig, "e1_memorija_fpr")


# ===========================================================================
# E2: vrijeme upita po fazama
# ===========================================================================

PONAVLJANJA_POJ = 7
PONAVLJANJA_PAK = 5
PAKET = "paketno (svi test bezopasni)"


def _mjeri(fn, n_upita, ponavljanja):
    """Pokreće fn() više puta; vraća (medijana, min, max) u mikrosekundama po upitu."""
    t = []
    for _ in range(ponavljanja):
        t0 = time.perf_counter()
        fn()
        t.append((time.perf_counter() - t0) / n_upita * 1e6)
    return float(np.median(t)), float(np.min(t)), float(np.max(t))


def e2(urlovi, H1, H2, skor, model, podjela):
    """
    Vrijeme upita (LBF, FPR 1 %), razdvojeno po fazama:
      (a) osobine URL-a (ulaz za model), (b) predikcija modela,
      (c) upit u backup filter (hash vrijednosti + bitovi).
    Za poređenje: klasični Bloom (hash vrijednosti + bitovi). Medijana više ponavljanja.
    """
    K, b_val, b_test = podjela["K"], podjela["b_val"], podjela["b_test"]
    klasicni = nb.KlasicniFilter(F_GLAVNI).izgradi(H1, H2, K)
    lbf = nb.NauceniFilter(F_GLAVNI, model.teorijska_bita).izgradi(
        H1, H2, K, skor=skor, validacijski_nekljucevi=b_val)
    model.jedna_nit()
    rng = np.random.default_rng(SEED)
    uzorak = [urlovi[i] for i in rng.choice(b_test, 1000, replace=False)]
    redovi = []

    def red(nacin, komp, n, r):
        redovi.append({"nacin": nacin, "komponenta": komp, "medijana_us": r[0],
                       "min_us": r[1], "max_us": r[2], "ponavljanja": n})

    X1 = [model.osobine([u]) for u in uzorak]
    s1 = np.array([model.predikcija(x)[0] for x in X1])
    udio_poj = float(np.mean(s1 < lbf.tau))
    n = len(uzorak)

    def klas_poj():
        for u in uzorak:
            h1, h2 = nb.hashevi([u])
            klasicni.bf.upit(h1, h2)

    def osobine_poj():
        for u in uzorak:
            model.osobine([u])

    def model_poj():
        for x in X1:
            model.predikcija(x)

    def backup_poj():
        for u in uzorak:
            h1, h2 = nb.hashevi([u])
            lbf.bf.upit(h1, h2)

    def lbf_poj():
        for u in uzorak:
            if model.predikcija(model.osobine([u]))[0] < lbf.tau:
                h1, h2 = nb.hashevi([u])
                lbf.bf.upit(h1, h2)

    P = PONAVLJANJA_POJ
    red("pojedinačno", "Klasični Bloom (hash + bitovi)", P, _mjeri(klas_poj, n, P))
    red("pojedinačno", "(a) osobine URL-a", P, _mjeri(osobine_poj, n, P))
    red("pojedinačno", "(b) predikcija modela", P, _mjeri(model_poj, n, P))
    red("pojedinačno", "(c) backup filter (hash + bitovi)", P, _mjeri(backup_poj, n, P))
    red("pojedinačno", "LBF (Kraska), cijeli upit", P, _mjeri(lbf_poj, n, P))

    lista = [urlovi[i] for i in b_test]
    n = len(lista)
    Xp = model.osobine(lista)
    sp = model.predikcija(Xp)
    udio_pak = float(np.mean(sp < lbf.tau))
    lista_rez = [u for u, o in zip(lista, sp < lbf.tau) if o]

    def klas_pak():
        h1, h2 = nb.hashevi(lista)
        klasicni.bf.upit(h1, h2)

    def backup_pak():
        h1, h2 = nb.hashevi(lista_rez)
        lbf.bf.upit(h1, h2)

    def lbf_pak():
        s = model.predikcija(model.osobine(lista))
        sel = [u for u, o in zip(lista, s < lbf.tau) if o]
        h1, h2 = nb.hashevi(sel)
        lbf.bf.upit(h1, h2)

    P = PONAVLJANJA_PAK
    red(PAKET, "Klasični Bloom (hash + bitovi)", P, _mjeri(klas_pak, n, P))
    red(PAKET, "(a) osobine URL-a", P, _mjeri(lambda: model.osobine(lista), n, P))
    red(PAKET, "(b) predikcija modela", P, _mjeri(lambda: model.predikcija(Xp), n, P))
    red(PAKET, "(c) backup filter (hash + bitovi)", P, _mjeri(backup_pak, n, P))
    red(PAKET, "LBF (Kraska), cijeli upit", P, _mjeri(lbf_pak, n, P))
    return redovi, udio_poj, udio_pak


def graf_e2(redovi):
    """Vrijeme po upitu: klasični Bloom naspram LBF-a, LBF razložen na faze (a), (b), (c)."""
    boje_faza = ["#e9c3a6", NARANDZASTA, "#5b8fc9", "#e4e4e4"]
    imena_faza = ["(a) osobine", "(b) model", "(c) backup filter", "ostalo"]
    fig, osi = plt.subplots(1, 2, figsize=(7.4, 2.6))
    for ax, nacin, naslov in zip(osi, ["pojedinačno", PAKET],
                                 ["(a) pojedinačni upiti (µs po upitu)",
                                  "(b) paketni upiti (µs po upitu)"]):
        r = {x["komponenta"]: x["medijana_us"] for x in redovi if x["nacin"] == nacin}
        faze = [r["(a) osobine URL-a"], r["(b) predikcija modela"],
                r["(c) backup filter (hash + bitovi)"]]
        klas, cijeli = r["Klasični Bloom (hash + bitovi)"], r["LBF (Kraska), cijeli upit"]
        faze.append(max(0.0, cijeli - sum(faze)))      # rad Pythona između faza
        ax.barh(1, klas, color=BOJE["Klasični Bloom"], height=0.5)
        lijevo = 0.0
        for v, b in zip(faze, boje_faza):
            ax.barh(0, v, left=lijevo, color=b, height=0.5)
            lijevo += v
        xmax = lijevo * 1.25
        d = 2 if cijeli < 1 else 1
        ax.text(klas + xmax * 0.01, 1, z(klas, 2 if klas < 1 else 1), va="center", fontsize=8,
                color=SIVA_TEKST)
        ax.text(lijevo + xmax * 0.01, 0, z(cijeli, d), va="center", fontsize=8, color="#333333")
        opis = "  ".join(f"{n} {z(v, 2 if v < 1 else 1)}" for n, v in zip(imena_faza, faze))
        ax.text(0, -0.5, opis, fontsize=7, color=SIVA_TEKST, va="top")
        ax.set_yticks([1, 0], ["Klasični Bloom", "LBF (Kraska)"])
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.95, 1.45)
        ax.xaxis.set_major_formatter(ZAREZ)
        ax.grid(False)
        ax.spines["left"].set_color(SIVA_SVIJETLA)
        ax.set_title(naslov, loc="left")
    fig.tight_layout()
    spremi_graf(fig, "e2_vrijeme_upita")


# ===========================================================================
# E3: promjena raspodjele upita (phishing)
# ===========================================================================

def e3(urlovi, oznake, X, H1, H2, podjela, glavni):
    """
    Lista blokiranih = defacement + malware (ključevi K3). Model iste konfiguracije
    kao glavni trenira se na trening dijelu K3 i trening bezopasnim URL-ovima;
    phishing URL-ovi se NE koriste ni u treningu ni u validaciji, nego samo kao
    nepoznati upiti van K3. Upiti: (a) testni bezopasni URL-ovi, (b) svi phishing URL-ovi.
    """
    K3 = np.flatnonzero((oznake == "defacement") | (oznake == "malware"))
    phishing = np.flatnonzero(oznake == "phishing")
    rng = np.random.default_rng(SEED)
    k_tr, _, _ = nb.podijeli_60_20_20(K3, rng)
    b_tr, b_val, b_test = podjela["b_tr"], podjela["b_val"], podjela["b_test"]
    vidjeno = np.concatenate([k_tr, b_tr, b_val])
    assert not np.isin(phishing, vidjeno).any(), "phishing URL-ovi su u treningu/validaciji!"
    m = modeli.isti_kao(glavni, SEED)
    m.treniraj(urlovi, X, np.concatenate([k_tr, b_tr]),
               np.concatenate([np.ones(len(k_tr)), np.zeros(len(b_tr))]))
    skor = m.score_svi(urlovi, X)
    redovi = []
    for F in (0.01, 0.001):
        for S in STRUKTURE:
            f = izgradi(S, F, m.teorijska_bita, H1, H2, skor, K3, b_val)
            redovi.append({"ciljani_fpr": F, "filter": S.ime,
                           "memorija_KiB": f.memorija_bita() / KIB,
                           "fpr_bezopasni_test": fpr(f, H1, H2, skor, b_test),
                           "fpr_phishing": fpr(f, H1, H2, skor, phishing)})
    return redovi, len(K3), len(phishing)


def graf_e3(redovi):
    fig, osi = plt.subplots(1, 2, figsize=(7.4, 3.1))
    kratko = {"Klasični Bloom": "Klasični", "LBF (Kraska)": "LBF", "Sandwich": "Sandwich",
              "PLBF": "PLBF"}
    for ax, F in zip(osi, (0.01, 0.001)):
        r = [x for x in redovi if x["ciljani_fpr"] == F]
        x = np.arange(len(r))
        b = [100 * v["fpr_bezopasni_test"] for v in r]
        p = [100 * v["fpr_phishing"] for v in r]
        ax.bar(x - 0.2, b, width=0.38, color=SIVA_SVIJETLA)
        ax.bar(x + 0.2, p, width=0.38, color=[BOJE[v["filter"]] for v in r])
        dec = 2 if F < 0.01 else 1
        vrh = max(p + b)
        for i in range(len(r)):
            ax.text(i + 0.2, p[i] + vrh * 0.02, z(p[i], dec), ha="center", fontsize=7.5,
                    color="#333333")
        ax.axhline(100 * F, color="#333333", linestyle="--", linewidth=0.8)
        ax.text(len(r) - 0.5, 100 * F + vrh * 0.03, "ciljani FPR", fontsize=7.5,
                color="#333333", ha="right")
        ax.set_xticks(x, [kratko[v["filter"]] for v in r])
        ax.set_ylim(0, vrh * 1.15)
        ax.yaxis.set_major_formatter(ZAREZ)
        ax.set_ylabel("izmjereni FPR (%)")
        ax.set_title(f"ciljani FPR {'1' if F == 0.01 else '0,1'} %", loc="left")
    fig.text(0.01, 0.005, "sivo: bezopasni test URL-ovi (ista raspodjela kao trening);  "
             "u boji: phishing URL-ovi (nova vrsta upita, nikad viđena)",
             fontsize=7.5, color=SIVA_TEKST)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    spremi_graf(fig, "e3_promjena_upita")


# ===========================================================================
# E4: naša izmjena PLBF-a (PLBF+)
# ===========================================================================

def e4(urlovi, H1, H2, skor, model, podjela):
    """
    PLBF (k = 6, bool niz) naspram PLBF+ (k biran na validaciji, pakovani bitovi):
    teorijska memorija, izmjereni FPR, stvarna memorija, vrijeme izgradnje i upita.
    """
    K, b_val, b_test = podjela["K"], podjela["b_val"], podjela["b_test"]
    n_K = len(K)
    pickle_KiB = model.pickle_bajta / 1024
    redovi = []
    for F in CILJANE_FPR:
        for S in (nb.PLBF, nb.PLBFPlus):
            t0 = time.perf_counter()
            f = izgradi(S, F, model.teorijska_bita, H1, H2, skor, K, b_val)
            t_izg = time.perf_counter() - t0
            t_upit = _mjeri(lambda: f.upit_niz(H1, H2, skor, b_test), len(b_test), 5)[0]
            kib = f.memorija_bita() / KIB
            redovi.append({
                "ciljani_fpr": F, "filter": S.ime, "k_regiona": f.k_izabran,
                "memorija_KiB": kib, "bita_po_kljucu": bita_po_kljucu(kib, n_K),
                "fpr_test": fpr(f, H1, H2, skor, b_test),
                "filteri_stvarno_KiB": f.filteri_bajta_stvarno() / 1024,
                "model_pickle_KiB": pickle_KiB,
                "ukupno_stvarno_KiB": f.filteri_bajta_stvarno() / 1024 + pickle_KiB,
                "izgradnja_s": t_izg, "upit_paketno_us": t_upit})
    plus = izgradi(nb.PLBFPlus, F_GLAVNI, model.teorijska_bita, H1, H2, skor, K, b_val)
    po_k = [{"k": k, "filteri_KiB": v / KIB, "izabran": k == plus.k_izabran}
            for k, v in sorted(plus.memorija_po_k.items())]
    # klasični filter: bool niz i pakovani niz (radi poštenog poređenja stvarne memorije)
    m = nb.bita_za(n_K, F_GLAVNI)
    klas = {"bool_KiB": m / 1024, "pakovano_KiB": ((m + 7) // 8) / 1024}
    return redovi, po_k, klas


def graf_e4_regioni(po_k):
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    k = [x["k"] for x in po_k]
    v = [x["filteri_KiB"] for x in po_k]
    ax.plot(k, v, color=BOJE["PLBF"], linewidth=1.4)
    k6 = next(x for x in po_k if x["k"] == 6)
    kp = next(x for x in po_k if x["izabran"])
    ax.plot([6], [k6["filteri_KiB"]], marker="o", color=BOJE["PLBF"])
    ax.plot([kp["k"]], [kp["filteri_KiB"]], marker="D", color=BOJE["PLBF+"])
    ax.annotate(f"PLBF: k = 6, {z(k6['filteri_KiB'])} KiB", xy=(6, k6["filteri_KiB"]),
                xytext=(9, k6["filteri_KiB"] + max(v) * 0.12), fontsize=8, color=BOJE["PLBF"],
                arrowprops={"arrowstyle": "-", "color": BOJE["PLBF"], "linewidth": 0.7})
    ax.annotate(f"PLBF+: k = {kp['k']}, {z(kp['filteri_KiB'])} KiB",
                xy=(kp["k"], kp["filteri_KiB"]),
                xytext=(kp["k"] + 6, kp["filteri_KiB"] + max(v) * 0.18), fontsize=8,
                color=BOJE["PLBF+"],
                arrowprops={"arrowstyle": "-", "color": BOJE["PLBF+"], "linewidth": 0.7})
    ax.set_xlim(0, max(k) + 1)
    ax.set_ylim(0, max(v) * 1.08)
    ax.yaxis.set_major_formatter(ZAREZ)
    ax.set_xlabel("broj regiona k")
    ax.set_ylabel("memorija filtera (KiB)")
    ax.set_title("Memorija filtera PLBF-a naspram broja regiona (FPR 1 %, validacija)", loc="left")
    fig.tight_layout()
    spremi_graf(fig, "e4_broj_regiona")


def graf_e4_stvarna(redovi, klas):
    """Stvarna memorija pri FPR 1 %: bool niz naspram pakovanih bitova (+ model kao pickle)."""
    r = {x["filter"]: x for x in redovi if x["ciljani_fpr"] == F_GLAVNI}
    pk = r["PLBF"]["model_pickle_KiB"]
    stupci = [("Klasični Bloom\n(bool niz)", klas["bool_KiB"], 0.0, BOJE["Klasični Bloom"]),
              ("Klasični Bloom\n(pakovani bitovi)", klas["pakovano_KiB"], 0.0, BOJE["Klasični Bloom"]),
              ("PLBF\n(bool niz)", r["PLBF"]["filteri_stvarno_KiB"], pk, BOJE["PLBF"]),
              ("PLBF+\n(pakovani bitovi)", r["PLBF+"]["filteri_stvarno_KiB"], pk, BOJE["PLBF+"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = np.arange(len(stupci))
    vrh = max(f + m for _, f, m, _ in stupci)
    for i, (_, filt, mdl, boja) in enumerate(stupci):
        ax.bar(i, filt, width=0.55, color=boja)
        if mdl:
            ax.bar(i, mdl, bottom=filt, width=0.55, color="#e9c3a6")
        ax.text(i, filt + mdl + vrh * 0.02, f"{z(filt + mdl, 0)} KiB", ha="center", fontsize=8,
                color="#333333")
    ax.annotate(f"model (pickle): {z(pk, 0)} KiB", xy=(3.28, stupci[3][1] + pk / 2),
                xytext=(2.45, vrh * 0.45), fontsize=7.5, color="#9a5a2a",
                arrowprops={"arrowstyle": "-", "color": "#9a5a2a", "linewidth": 0.7})
    ax.set_xticks(x, [s[0] for s in stupci])
    ax.set_ylim(0, vrh * 1.12)
    ax.yaxis.set_major_formatter(ZAREZ)
    ax.set_ylabel("stvarna memorija u Pythonu (KiB)")
    ax.set_title("Stvarna memorija pri FPR 1 %", loc="left")
    fig.tight_layout()
    spremi_graf(fig, "e4_stvarna_memorija")


# ===========================================================================
# Glavni tok
# ===========================================================================

def main():
    t_start = time.perf_counter()
    for f in glob.glob(os.path.join(DIR_TAB, "*.csv")) + glob.glob(os.path.join(DIR_GRAF, "*.*")):
        os.remove(f)
    urlovi, oznake, X, H1, H2, podjela = pripremi()
    K, b_test = podjela["K"], podjela["b_test"]
    n_K = len(K)
    klasicni_kib = nb.bita_za(n_K, F_GLAVNI) / KIB

    print("\nE0 - IZBOR MODELA (trening 60 %, procjena na validaciji)")
    (glavni, skor), red_modeli = izaberi_model(urlovi, X, H1, H2, podjela)
    spremi_csv("e0_modeli", red_modeli)
    graf_odabir_modela(red_modeli, klasicni_kib)
    print(f"Glavni model: {glavni.ime} ({glavni.opis})")
    red_glavni, pragovi = e0_metrike(skor, H1, H2, podjela, glavni.teorijska_bita)
    ispisi(red_glavni)
    spremi_csv("e0_glavni_model", red_glavni)
    graf_raspodjela_score(skor, podjela["k_test"], b_test, pragovi)

    print(f"\nE1 - MEMORIJA NASPRAM CILJANOG FPR-a (model: {glavni.ime})")
    red_e1 = e1(H1, H2, skor, glavni, podjela)
    ispisi(red_e1)
    spremi_csv("e1_memorija_fpr", red_e1)
    rub = [r for r in red_e1 if r["tau_na_rubu"] is True or r["f1_na_rubu"] is True]
    print("Prag na rubu mreže:", "NEMA" if not rub else rub)
    graf_e1(red_e1, n_K)
    red_pr = e1_primjer(H1, H2, skor, glavni, podjela)
    ispisi(red_pr)
    spremi_csv("e1_primjer", red_pr)
    red_reg = e1_regioni(H1, H2, skor, glavni, podjela)
    ispisi(red_reg)
    spremi_csv("e1_plbf_regioni", red_reg)

    print("\nE2 - VRIJEME UPITA PO FAZAMA (LBF, FPR 1 %)")
    red_e2, udio_poj, udio_pak = e2(urlovi, H1, H2, skor, glavni, podjela)
    ispisi(red_e2)
    print(f"Udio upita koji stižu do backup filtera: {udio_poj:.3f} (pojedinačno), "
          f"{udio_pak:.3f} (paketno)")
    spremi_csv("e2_vrijeme", red_e2)
    graf_e2(red_e2)

    print("\nE3 - PROMJENA RASPODJELE UPITA (phishing)")
    red_e3, n_k3, n_ph = e3(urlovi, oznake, X, H1, H2, podjela, glavni)
    print(f"Ključevi (defacement + malware): {n_k3:,}; phishing upiti: {n_ph:,}")
    ispisi(red_e3)
    spremi_csv("e3_promjena_upita", red_e3)
    graf_e3(red_e3)

    print("\nE4 - NAŠA IZMJENA PLBF-a (PLBF+)")
    red_e4, po_k, klas = e4(urlovi, H1, H2, skor, glavni, podjela)
    ispisi(red_e4)
    spremi_csv("e4_plbf_plus", red_e4)
    spremi_csv("e4_memorija_po_k", po_k)
    print(f"Klasični Bloom pri FPR 1 %: bool niz {klas['bool_KiB']:.1f} KiB, "
          f"pakovano {klas['pakovano_KiB']:.1f} KiB")
    graf_e4_regioni(po_k)
    graf_e4_stvarna(red_e4, klas)

    print(f"\nUkupno trajanje: {time.perf_counter() - t_start:.0f} s")


if __name__ == "__main__":
    main()
