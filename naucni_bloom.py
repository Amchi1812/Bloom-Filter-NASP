"""
Naučeni Bloomovi filteri: klasični filter, osnovni naučeni filter, LBF (Kraska i
sar., 2018), sandwich (Mitzenmacher, 2018) i particionisani naučeni filter, PLBF
(Vaidya i sar., 2021), zajedno s pripremom podataka i osobinama URL-ova.

Naša izmjena (PLBF+, eksperiment E4):
  1. PLBF sam bira broj regiona k na validacijskom skupu (umjesto fiksnih k = 6);
  2. bit-nizovi se spremaju pakovano, 8 bitova u bajtu (PakovaniBloomFilter).

Svi filteri imaju isti interfejs:
    izgradi(...)                 -> napravi strukturu iz skupa ključeva
    upit_niz(indeksi)            -> NumPy niz True/False za zadane URL-ove
    memorija_bita()              -> teorijska memorija (filteri + model), u bitima
    filteri_bajta_stvarno()      -> stvarna memorija bit-nizova u Pythonu (nbytes)

Podjela podataka (podijeli_60_20_20): trening skup služi samo za treniranje
modela, validacijski bezopasni URL-ovi samo za izbor pragova/regiona, a test
skup samo za konačno mjerenje (FPR, AUC).
"""

import csv
import math
import pickle
import re
from collections import Counter

import mmh3
import numpy as np

LN2 = math.log(2)


# ===========================================================================
# 1. Podaci
# ===========================================================================

def normalizuj_url(url):
    """
    Uklanja 'http://', 'https://' i početno 'www.'. U skupu podataka bezopasni
    URL-ovi gotovo nikad nemaju shemu, a defacement URL-ovi gotovo uvijek imaju,
    pa bi model inače naučio tu prečicu umjesto stvarnih osobina URL-a.
    """
    u = url.strip()
    u = re.sub(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", "", u)
    if u.lower().startswith("www."):
        u = u[4:]
    return u


def ucitaj_skup(putanja):
    """
    Učitava malicious_phish.csv, normalizuje URL-ove, uklanja duplikate i
    URL-ove koji imaju više različitih oznaka. Vraća (urlovi, oznake, statistika).
    """
    oznake_po_urlu = {}
    ukupno = 0
    with open(putanja, encoding="utf-8", errors="replace", newline="") as f:
        citac = csv.reader(f)
        next(citac)
        for red in citac:
            if len(red) < 2:
                continue
            ukupno += 1
            u = normalizuj_url(red[0])
            if not u:
                continue
            oznake_po_urlu.setdefault(u, set()).add(red[1].strip())
    konfliktni = sum(1 for s in oznake_po_urlu.values() if len(s) > 1)
    urlovi, oznake = [], []
    for u, s in oznake_po_urlu.items():
        if len(s) == 1:
            urlovi.append(u)
            oznake.append(next(iter(s)))
    stat = {
        "redova_u_fajlu": ukupno,
        "jedinstvenih_nakon_normalizacije": len(oznake_po_urlu),
        "uklonjeno_konfliktnih": konfliktni,
        "zadrzano": len(urlovi),
        **{f"klasa_{k}": v for k, v in Counter(oznake).items()},
    }
    return urlovi, np.array(oznake), stat


def podijeli_60_20_20(indeksi, rng):
    """
    Nasumično dijeli niz indeksa na trening (60 %), validaciju (20 %) i test
    (20 %), bez preklapanja. Vraća tri sortirana niza.
    """
    p = rng.permutation(np.asarray(indeksi))
    n = len(p)
    a = int(round(0.6 * n))
    b = a + int(round(0.2 * n))
    return np.sort(p[:a]), np.sort(p[a:b]), np.sort(p[b:])


# ===========================================================================
# 2. Osobine URL-a (leksičke, kao u literaturi o zlonamjernim URL-ovima)
# ===========================================================================

SUMNJIVE_RIJECI = ("login", "secure", "account", "update", "bank", "verify",
                   "signin", "paypal", "ebay", "free", "confirm", "password",
                   "webscr", "admin", "wp-")
EKSTENZIJE = (".php", ".html", ".htm", ".exe", ".zip", ".js", ".asp")
IP_REGEX = re.compile(r"^\d{1,3}(\.\d{1,3}){3}(:\d+)?$")

IMENA_OSOBINA = (
    ["duzina", "duzina_hosta", "duzina_putanje", "duzina_upita",
     "tacke", "crtice", "donje_crte", "kose_crte", "upitnici", "jednako",
     "ampersand", "at", "postotak", "tilda", "cifre", "slova", "udio_cifara",
     "velika_slova", "ip_host", "poddomene", "port", "duzina_tld",
     "entropija", "najduza_rijec"]
    + [f"rijec_{r}" for r in SUMNJIVE_RIJECI]
    + [f"ext_{e[1:]}" for e in EKSTENZIJE]
)


def _entropija(s):
    if not s:
        return 0.0
    c = Counter(s)
    n = len(s)
    return -sum(v / n * math.log2(v / n) for v in c.values())


def osobine_jednog(u):
    host, _, ostatak = u.partition("/")
    putanja, _, upit = ostatak.partition("?")
    host_bez_porta = host.split(":")[0]
    nizak = u.lower()
    dijelovi_hosta = host_bez_porta.split(".")
    rijeci = re.split(r"[/.\-_?=&]", u)
    cifre = sum(ch.isdigit() for ch in u)
    v = [
        len(u), len(host), len(putanja), len(upit),
        u.count("."), u.count("-"), u.count("_"), u.count("/"), u.count("?"),
        u.count("="), u.count("&"), u.count("@"), u.count("%"), u.count("~"),
        cifre, sum(ch.isalpha() for ch in u), cifre / max(1, len(u)),
        sum(ch.isupper() for ch in u),
        1.0 if IP_REGEX.match(host) else 0.0,
        max(0, len(dijelovi_hosta) - 2), 1.0 if ":" in host else 0.0,
        len(dijelovi_hosta[-1]) if dijelovi_hosta else 0,
        _entropija(u), max((len(r) for r in rijeci), default=0),
    ]
    v += [1.0 if r in nizak else 0.0 for r in SUMNJIVE_RIJECI]
    v += [1.0 if e in nizak else 0.0 for e in EKSTENZIJE]
    return v


def matrica_osobina(urlovi):
    return np.array([osobine_jednog(u) for u in urlovi], dtype=np.float32)


# ===========================================================================
# 3. Hashiranje i klasični Bloomov filter
# ===========================================================================

def hashevi(urlovi, seed=0):
    """Jedno MurmurHash3 128-bitno hashiranje po URL-u -> (h1, h2) uint64."""
    h1 = np.empty(len(urlovi), dtype=np.uint64)
    h2 = np.empty(len(urlovi), dtype=np.uint64)
    maska = (1 << 64) - 1
    for i, u in enumerate(urlovi):
        h = mmh3.hash128(u.encode("utf-8"), seed, signed=False)
        h1[i] = h & maska
        h2[i] = h >> 64
    return h1, h2


def bita_za(n, f):
    """Broj bita optimalnog Bloomovog filtera za n ključeva i stopu f."""
    if n == 0 or f >= 1:
        return 0
    return math.ceil(-n * math.log(f) / LN2 ** 2)


class BloomFilter:
    """
    Klasični Bloomov filter s dvostrukim hashiranjem:
    g_i(x) = (h1 + i*h2) mod m. Bitovi u NumPy nizu (vektorizovani upiti).
    Memorija se računa kao m bita (idealno kompaktno spremanje).
    """

    def __init__(self, n, f, seed_offset=0):
        self.m = max(1, bita_za(n, f))
        self.k = max(1, round(self.m / max(1, n) * LN2))
        self.seed_offset = np.uint64(seed_offset)
        self.bits = np.zeros(self.m, dtype=np.bool_)

    def _pozicije(self, h1, h2):
        m = np.uint64(self.m)
        a = (h1 + self.seed_offset) % m
        b = h2 % m
        b[b == 0] = 1
        i = np.arange(self.k, dtype=np.uint64)
        return (a[:, None] + i[None, :] * b[:, None]) % m

    def dodaj(self, h1, h2):
        if len(h1):
            self.bits[self._pozicije(h1, h2).ravel()] = True

    def upit(self, h1, h2):
        if len(h1) == 0:
            return np.zeros(0, dtype=np.bool_)
        return self.bits[self._pozicije(h1, h2)].all(axis=1)

    def memorija_bita(self):
        """Teorijska memorija: m bita (idealno kompaktno spremanje)."""
        return self.m

    def bajta_stvarno(self):
        """Stvarna memorija niza u Pythonu: NumPy bool troši 1 bajt po bitu."""
        return int(self.bits.nbytes)


class PakovaniBloomFilter(BloomFilter):
    """
    Isti Bloomov filter, ali bit-niz je pakovan: 8 bitova u jednom bajtu
    (np.uint8). Stvarna memorija je m/8 bajta umjesto m bajta (np.bool_ troši
    cijeli bajt po bitu). Pozicije i odgovori su potpuno isti kao kod BloomFilter.
    """

    def __init__(self, n, f, seed_offset=0):
        super().__init__(n, f, seed_offset)
        self.bits = np.zeros((self.m + 7) // 8, dtype=np.uint8)

    def dodaj(self, h1, h2):
        if len(h1):
            p = self._pozicije(h1, h2).ravel()
            np.bitwise_or.at(self.bits, p >> np.uint64(3),
                             np.left_shift(1, (p & np.uint64(7)).astype(np.uint8)).astype(np.uint8))

    def upit(self, h1, h2):
        if len(h1) == 0:
            return np.zeros(0, dtype=np.bool_)
        p = self._pozicije(h1, h2)
        bajt = self.bits[p >> np.uint64(3)]
        return ((bajt >> (p & np.uint64(7)).astype(np.uint8)) & 1).astype(np.bool_).all(axis=1)


class KlasicniFilter:
    """Samo Bloomov filter nad svim ključevima (referenca)."""

    ime = "Klasični Bloom"

    def __init__(self, ciljana_fpr):
        self.F = ciljana_fpr

    def izgradi(self, H1, H2, kljucevi, **_):
        self.bf = BloomFilter(len(kljucevi), self.F)
        self.bf.dodaj(H1[kljucevi], H2[kljucevi])
        return self

    def upit_niz(self, H1, H2, skor, idx):
        return self.bf.upit(H1[idx], H2[idx])

    def memorija_bita(self):
        return self.bf.memorija_bita()

    def filteri_bajta_stvarno(self):
        return self.bf.bajta_stvarno()


# ===========================================================================
# 4. Naučeni filteri
# ===========================================================================

def _fpr_modela(skor_nekljuceva_sortiran, tau):
    """Udio neključeva sa skorom >= tau (model ih proglašava ključevima)."""
    n = len(skor_nekljuceva_sortiran)
    return (n - np.searchsorted(skor_nekljuceva_sortiran, tau, side="left")) / n


def mreza_pragova(skor_val_nekljuceva):
    """
    Kandidati za prag tau: kvantili 0,50-1,00 skora validacijskih neključeva.
    Ista mreža se koristi za osnovni naučeni filter i za sandwich, pa je sandwich
    (koji za f1 = 1 postaje osnovni filter) uvijek barem jednako dobar.
    """
    return np.unique(np.quantile(skor_val_nekljuceva, np.linspace(0.50, 1.0, 1001)))


def na_rubu(vrijednost, mreza):
    """True ako je izabrana vrijednost prva ili posljednja tačka mreže."""
    return bool(vrijednost == mreza[0] or vrijednost == mreza[-1])


class NauceniFilter:
    """
    Osnovni naučeni filter (Kraska i sar., 2018):
        skor(x) >= tau  -> "prisutan" (odluka modela)
        inače           -> rezervni Bloomov filter, koji sadrži ključeve
                           kojima je model dao skor < tau (zato nema lažno negativnih).
    Za ciljanu ukupnu stopu F i prag tau: F = Fp + (1 - Fp) * f_b, pa je
    f_b = (F - Fp) / (1 - Fp). Prag se bira na VALIDACIJSKIM neključevima tako
    da ukupna memorija bude najmanja; rezervni filter sadrži SVE ključeve iz K
    sa skorom < tau (i one koje model nije vidio u treningu).
    """

    ime = "LBF (Kraska)"

    def __init__(self, ciljana_fpr, velicina_modela_bita):
        self.F = ciljana_fpr
        self.model_bita = velicina_modela_bita

    def izgradi(self, H1, H2, kljucevi, skor, validacijski_nekljucevi, **_):
        sk = np.sort(skor[kljucevi])
        sn = np.sort(skor[validacijski_nekljucevi])
        mreza = mreza_pragova(sn)
        najbolje = None
        for tau in mreza:
            fp = _fpr_modela(sn, tau)
            if fp >= self.F:
                continue
            n_b = int(np.searchsorted(sk, tau, side="left"))   # ključevi sa skorom < tau
            fb = (self.F - fp) / (1 - fp)
            mem = bita_za(n_b, fb)
            if najbolje is None or mem < najbolje[0]:
                najbolje = (mem, tau, fb)
        _, self.tau, self.f_b = najbolje
        self.fp_val = _fpr_modela(sn, self.tau)
        self.tau_na_rubu = na_rubu(self.tau, mreza)
        rez = kljucevi[skor[kljucevi] < self.tau]
        self.bf = BloomFilter(len(rez), self.f_b, seed_offset=1)
        self.bf.dodaj(H1[rez], H2[rez])
        self.n_rezervnih = len(rez)
        return self

    def upit_niz(self, H1, H2, skor, idx):
        rez = skor[idx] >= self.tau
        ostali = ~rez
        rez[ostali] = self.bf.upit(H1[idx][ostali], H2[idx][ostali])
        return rez

    def memorija_bita(self):
        return self.bf.memorija_bita() + self.model_bita

    def filteri_bajta_stvarno(self):
        return self.bf.bajta_stvarno()


class SandwichFilter:
    """
    Sandwich (Mitzenmacher, 2018): početni Bloomov filter (svi ključevi, stopa f1)
    -> model (prag tau) -> rezervni filter (ključevi sa skorom < tau, stopa f2).
        F = f1 * (Fp + (1 - Fp) * f2)
    Parametri (f1, tau) traže se pretragom po mreži, uz minimalnu memoriju.
    """

    ime = "Sandwich"

    def __init__(self, ciljana_fpr, velicina_modela_bita):
        self.F = ciljana_fpr
        self.model_bita = velicina_modela_bita

    def izgradi(self, H1, H2, kljucevi, skor, validacijski_nekljucevi, **_):
        n = len(kljucevi)
        sk = np.sort(skor[kljucevi])
        sn = np.sort(skor[validacijski_nekljucevi])
        mreza = mreza_pragova(sn)
        mreza_f1 = np.append(np.geomspace(self.F * 1.0001, 1.0, 60)[:-1], 1.0)
        najbolje = None
        for tau in mreza:
            fp = _fpr_modela(sn, tau)
            n_b = int(np.searchsorted(sk, tau, side="left"))
            for f1 in mreza_f1:
                if f1 * fp >= self.F:
                    continue
                f2 = (self.F / f1 - fp) / (1 - fp)
                if f2 > 1:
                    f2 = 1.0
                mem = (bita_za(n, f1) if f1 < 1 else 0) + bita_za(n_b, f2)
                if najbolje is None or mem < najbolje[0]:
                    najbolje = (mem, tau, f1, f2)
        _, self.tau, self.f1, self.f2 = najbolje
        self.fp_val = _fpr_modela(sn, self.tau)
        self.tau_na_rubu = na_rubu(self.tau, mreza)
        # f1 = 1 je prirodna granica (nema početnog filtera), pa je rub samo donji kraj
        self.f1_na_rubu = bool(self.f1 == mreza_f1[0])
        self.pocetni = None
        if self.f1 < 1:
            self.pocetni = BloomFilter(n, self.f1, seed_offset=2)
            self.pocetni.dodaj(H1[kljucevi], H2[kljucevi])
        rez = kljucevi[skor[kljucevi] < self.tau]
        self.rezervni = BloomFilter(len(rez), self.f2, seed_offset=3)
        self.rezervni.dodaj(H1[rez], H2[rez])
        return self

    def upit_niz(self, H1, H2, skor, idx):
        h1, h2, s = H1[idx], H2[idx], skor[idx]
        prolaz = np.ones(len(idx), dtype=np.bool_)
        if self.pocetni is not None:
            prolaz = self.pocetni.upit(h1, h2)
        rez = prolaz & (s >= self.tau)
        provjera = prolaz & (s < self.tau)
        rez[provjera] = self.rezervni.upit(h1[provjera], h2[provjera])
        return rez

    def memorija_bita(self):
        m = self.rezervni.memorija_bita() + self.model_bita
        return m + (self.pocetni.memorija_bita() if self.pocetni else 0)

    def filteri_bajta_stvarno(self):
        b = self.rezervni.bajta_stvarno()
        return b + (self.pocetni.bajta_stvarno() if self.pocetni else 0)


class PLBF:
    """
    Particionisani naučeni filter (Vaidya i sar., 2021), pojednostavljena verzija.

    1. Skala skora se podijeli na N segmenata (kvantili skora ključeva i
       neključeva). Za segment j: G_j = udio ključeva, H_j = udio neključeva.
    2. Dinamičkim programiranjem segmenti se spoje u k regiona tako da
       se maksimizira  sum_i g_i * ln(g_i / h_i)  (za fiksne f_i optimalna
       memorija je proporcionalna  log(1/F) - sum g_i log(g_i/h_i)).
    3. Stope po regionu (KKT uslovi):  f_i = min(1, g_i / (lambda * h_i)),
       a lambda se traži bisekcijom tako da je sum_i h_i f_i = F.
    4. Svaki region s f_i < 1 dobija svoj Bloomov filter; region s f_i = 1
       nema filter (odgovor je "prisutan").
    Naša osnovna verzija: N = 100 segmenata i fiksan broj regiona k = 6.
    Ako je k=None, broj regiona se bira (1..k_maks) tako da ukupna memorija
    bude najmanja (vidi PLBFPlus).
    """

    ime = "PLBF"

    def __init__(self, ciljana_fpr, velicina_modela_bita, N=100, k=6, k_maks=60,
                 klasa_filtera=BloomFilter, tolerancija=0.01):
        self.F = ciljana_fpr
        self.tolerancija = tolerancija
        self.model_bita = velicina_modela_bita
        self.N, self.k, self.k_maks = N, k, k_maks
        self.klasa_filtera = klasa_filtera

    def izgradi(self, H1, H2, kljucevi, skor, validacijski_nekljucevi, **_):
        # g_i: svi ključevi iz K (filter ih mora sve sadržati);
        # h_i: validacijski neključevi (nezavisni od treninga modela i od testa)
        sk, sn = skor[kljucevi], skor[validacijski_nekljucevi]
        granice = np.unique(np.quantile(np.concatenate([sk, sn]),
                                        np.linspace(0, 1, self.N + 1)))
        granice[0], granice[-1] = -np.inf, np.inf
        G = np.histogram(sk, granice)[0] / len(sk)
        Hn = np.histogram(sn, granice)[0] / len(sn)
        N = len(G)
        k_gore = min(self.k if self.k else self.k_maks, N)
        cg, ch = np.concatenate([[0], np.cumsum(G)]), np.concatenate([[0], np.cumsum(Hn)])

        # dinamičko programiranje: dp[r, b] = najveća korist za segmente 0..b-1 u r regiona;
        # korist regiona (segmenti a..b-1) je g * ln(g / h), vektorizovano po a
        dp = np.full((k_gore + 1, N + 1), -np.inf)
        od = np.zeros((k_gore + 1, N + 1), dtype=int)
        dp[0, 0] = 0.0
        for r in range(1, k_gore + 1):
            for b in range(r, N + 1):
                a = np.arange(r - 1, b)
                g = cg[b] - cg[a]
                h = np.maximum(ch[b] - ch[a], 1e-12)
                with np.errstate(divide="ignore", invalid="ignore"):
                    korist = np.where(g > 0, g * np.log(g / h), 0.0)
                v = dp[r - 1, a] + korist
                j = int(np.argmax(v))
                dp[r, b], od[r, b] = v[j], a[j]

        n_k = len(kljucevi)

        def rjesenje(k):
            """Regioni, g, h i stope za k regiona; teorijska memorija filtera u bitima."""
            reg, b = [], N
            for r in range(k, 0, -1):
                a = od[r, b]
                reg.append((a, b))
                b = a
            reg.reverse()
            g = np.array([cg[b] - cg[a] for a, b in reg])
            h = np.array([ch[b] - ch[a] for a, b in reg])

            def stope(lam):
                with np.errstate(divide="ignore", invalid="ignore"):
                    f = np.where(h > 0, g / (lam * h), 1.0)
                return np.clip(f, 0, 1)

            lo, hi = 1e-6, 1e12
            for _ in range(200):
                mid = math.sqrt(lo * hi)
                if np.sum(h * stope(mid)) > self.F:
                    lo = mid
                else:
                    hi = mid
            f = stope(hi)
            bita = sum(bita_za(int(round(gi * n_k)), fi) for gi, fi in zip(g, f) if fi < 1)
            return reg, g, h, f, bita

        if self.k:                                  # osnovna verzija: fiksan k
            self.k_izabran = k_gore
        else:                                       # PLBF+: k s najmanjom memorijom
            memorija = {k: rjesenje(k)[4] for k in range(1, k_gore + 1)
                        if np.isfinite(dp[k, N])}
            # najmanji k čija je memorija najviše self.tolerancija iznad minimuma:
            # veliki k daje sve uže regione procijenjene na malo validacijskih
            # podataka (preprilagođavanje), a dodatna ušteda je zanemariva
            granica = min(memorija.values()) * (1 + self.tolerancija)
            self.k_izabran = min(k for k, m in memorija.items() if m <= granica)
            self.memorija_po_k = memorija
        reg, g, h, self.f, _ = rjesenje(self.k_izabran)
        self.pragovi = np.array([granice[a] for a, _ in reg[1:]])
        self.g, self.h = g, h
        reg_kljuca = np.searchsorted(self.pragovi, sk, side="right")
        self.filteri = []
        for i in range(len(reg)):
            if self.f[i] >= 1:
                self.filteri.append(None)
                continue
            kl = kljucevi[reg_kljuca == i]
            bf = self.klasa_filtera(len(kl), self.f[i], seed_offset=10 + i)
            bf.dodaj(H1[kl], H2[kl])
            self.filteri.append(bf)
        return self

    def upit_niz(self, H1, H2, skor, idx):
        r = np.searchsorted(self.pragovi, skor[idx], side="right")
        rez = np.zeros(len(idx), dtype=np.bool_)
        for i, bf in enumerate(self.filteri):
            maska = r == i
            if bf is None:
                rez[maska] = True
            elif maska.any():
                sel = idx[maska]
                rez[maska] = bf.upit(H1[sel], H2[sel])
        return rez

    def memorija_bita(self):
        return self.model_bita + sum(bf.memorija_bita() for bf in self.filteri if bf)

    def filteri_bajta_stvarno(self):
        return sum(bf.bajta_stvarno() for bf in self.filteri if bf)


class PLBFPlus(PLBF):
    """
    Naša izmjena PLBF-a (eksperiment E4):
      1. broj regiona k se bira (1..60) na istim validacijskim podacima koje PLBF
         već koristi za regione: najmanji k čija je memorija filtera najviše 1 %
         iznad najmanje (veći k bi se preprilagodio validacijskom skupu);
      2. filteri su PakovaniBloomFilter (8 bitova u bajtu).
    """

    ime = "PLBF+"

    def __init__(self, ciljana_fpr, velicina_modela_bita, N=100, k_maks=60, tolerancija=0.01):
        super().__init__(ciljana_fpr, velicina_modela_bita, N=N, k=None, k_maks=k_maks,
                         klasa_filtera=PakovaniBloomFilter, tolerancija=tolerancija)


# ===========================================================================
# 5. Veličina modela: teorijska procjena i stvarna (serijalizovana) veličina
# ===========================================================================

def velicina_modela_stvarno_bajta(model):
    """Stvarna veličina modela: dužina pickle serijalizacije u bajtima."""
    return len(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def velicina_modela_bita(model):
    """
    Dogovorena procjena (isti princip za sve modele):
      - linearni model: 32 bita po parametru (težine + slobodni član);
      - stablo/šuma: 128 bita (16 B) po čvoru: oznaka osobine, prag (float32),
        dva indeksa djece i vrijednost lista.
    Kod za izračun osobina se ne računa (isti je za sve modele).
    """
    if hasattr(model, "estimators_"):
        return sum(int(e.tree_.node_count) for e in model.estimators_) * 128
    if hasattr(model, "tree_"):
        return int(model.tree_.node_count) * 128
    if hasattr(model, "coef_"):
        return (model.coef_.size + np.size(model.intercept_)) * 32
    if hasattr(model, "steps"):           # Pipeline: zbroj koraka koji imaju parametre
        ukupno = 0
        for _, korak in model.steps:
            if hasattr(korak, "coef_") or hasattr(korak, "estimators_"):
                ukupno += velicina_modela_bita(korak)
            elif hasattr(korak, "mean_"):  # StandardScaler: srednja vrijednost + skala
                ukupno += 2 * korak.mean_.size * 32
        return ukupno
    raise ValueError("Nepoznat tip modela")
