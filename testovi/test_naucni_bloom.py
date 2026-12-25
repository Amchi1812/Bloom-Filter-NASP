"""Testovi ispravnosti: python -m pytest"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import naucni_bloom as nb  # noqa: E402

RNG = np.random.default_rng(0)
URLOVI = [f"primjer{i}.ba/stranica/{i}" for i in range(8000)]
H1, H2 = nb.hashevi(URLOVI)
KLJUCEVI = np.arange(0, 3000)
VALIDACIJA = np.arange(3000, 5000)       # validacijski neključevi (izbor pragova)
TEST = np.arange(5000, 8000)             # testni neključevi (samo mjerenje)
# skor koji djelimično razlikuje ključeve (kao nesavršen model)
SKOR = np.concatenate([RNG.beta(4, 2, 3000), RNG.beta(2, 4, 5000)])


def test_normalizacija():
    assert nb.normalizuj_url("http://www.Primjer.ba/x") == "Primjer.ba/x"
    assert nb.normalizuj_url("https://a.b/c") == "a.b/c"
    assert nb.normalizuj_url("a.b/c") == "a.b/c"


def test_osobine_broj():
    assert len(nb.osobine_jednog("a.b/c?d=1")) == len(nb.IMENA_OSOBINA)


def test_podjela_60_20_20():
    """Tri disjunktna dijela, zajedno cijeli skup, udjeli 60/20/20, ponovljivo."""
    indeksi = np.arange(10, 100010, 3)
    tr, val, te = nb.podijeli_60_20_20(indeksi, np.random.default_rng(42))
    n = len(indeksi)
    assert len(tr) + len(val) + len(te) == n
    assert abs(len(tr) / n - 0.6) < 1e-3
    assert abs(len(val) / n - 0.2) < 1e-3
    assert abs(len(te) / n - 0.2) < 1e-3
    assert len(np.intersect1d(tr, val)) == 0
    assert len(np.intersect1d(tr, te)) == 0
    assert len(np.intersect1d(val, te)) == 0
    assert np.array_equal(np.sort(np.concatenate([tr, val, te])), indeksi)
    tr2, val2, te2 = nb.podijeli_60_20_20(indeksi, np.random.default_rng(42))
    assert np.array_equal(tr, tr2) and np.array_equal(val, val2) and np.array_equal(te, te2)


def test_klasicni_bez_lazno_negativnih_i_stopa():
    f = nb.KlasicniFilter(0.01).izgradi(H1, H2, KLJUCEVI)
    assert f.upit_niz(H1, H2, SKOR, KLJUCEVI).all()
    assert f.upit_niz(H1, H2, SKOR, TEST).mean() < 0.03


def test_naucni_filteri_bez_lazno_negativnih():
    """0 lažno negativnih za SVE ključeve, i za one sa vrlo niskim skorom."""
    skor = SKOR.copy()
    skor[:50] = 0.0                       # ključevi koje model potpuno promaši
    for F in (0.001, 0.01, 0.05):
        for K in (nb.NauceniFilter, nb.SandwichFilter, nb.PLBF, nb.PLBFPlus):
            f = K(F, 1000).izgradi(H1, H2, KLJUCEVI, skor=skor,
                                   validacijski_nekljucevi=VALIDACIJA)
            assert f.upit_niz(H1, H2, skor, KLJUCEVI).all(), (K.ime, F)
            assert f.upit_niz(H1, H2, skor, TEST).mean() < 3 * F + 0.01, (K.ime, F)


def test_sandwich_nije_losiji_od_osnovnog():
    for F in (0.001, 0.01, 0.05):
        a = nb.NauceniFilter(F, 0).izgradi(H1, H2, KLJUCEVI, skor=SKOR,
                                           validacijski_nekljucevi=VALIDACIJA)
        b = nb.SandwichFilter(F, 0).izgradi(H1, H2, KLJUCEVI, skor=SKOR,
                                            validacijski_nekljucevi=VALIDACIJA)
        assert b.memorija_bita() <= a.memorija_bita() + 1


def test_plbf_stope_zadovoljavaju_cilj():
    f = nb.PLBF(0.02, 0).izgradi(H1, H2, KLJUCEVI, skor=SKOR, validacijski_nekljucevi=VALIDACIJA)
    assert abs(np.sum(f.h * f.f) - 0.02) < 1e-6
    assert np.all((f.f > 0) & (f.f <= 1))


def test_stvarna_memorija_filtera():
    f = nb.KlasicniFilter(0.01).izgradi(H1, H2, KLJUCEVI)
    assert f.filteri_bajta_stvarno() == f.memorija_bita()   # bool: 1 bajt po bitu


def test_bita_za():
    assert nb.bita_za(1000, 0.01) == 9586
    assert nb.bita_za(0, 0.01) == 0


def test_pakovani_filter_isti_odgovori():
    """Pakovani filter (8 bitova u bajtu) mora davati iste odgovore kao bool niz."""
    for f in (0.001, 0.01, 0.2):
        a = nb.BloomFilter(len(KLJUCEVI), f, seed_offset=3)
        b = nb.PakovaniBloomFilter(len(KLJUCEVI), f, seed_offset=3)
        a.dodaj(H1[KLJUCEVI], H2[KLJUCEVI])
        b.dodaj(H1[KLJUCEVI], H2[KLJUCEVI])
        sve = np.arange(len(URLOVI))
        assert np.array_equal(a.upit(H1[sve], H2[sve]), b.upit(H1[sve], H2[sve]))
        assert b.bajta_stvarno() == (b.m + 7) // 8


def test_plbf_plus_ne_trosi_vise_od_plbf():
    """PLBF+ bira k iz raspona koji sadrži k = 6, pa ne smije biti osjetno lošiji."""
    for F in (0.001, 0.01, 0.05):
        a = nb.PLBF(F, 0).izgradi(H1, H2, KLJUCEVI, skor=SKOR, validacijski_nekljucevi=VALIDACIJA)
        b = nb.PLBFPlus(F, 0).izgradi(H1, H2, KLJUCEVI, skor=SKOR,
                                      validacijski_nekljucevi=VALIDACIJA)
        assert b.memorija_bita() <= a.memorija_bita() * 1.01 + 64
        assert 1 <= b.k_izabran <= b.k_maks
