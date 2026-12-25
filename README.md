# Naučeni Bloomovi filteri: eksperimentalna provjera tvrdnji iz literature

Projekat iz predmeta *Napredni algoritmi i strukture podataka* (ETF Sarajevo).
Autori: Amer Zec, Amina Bećirević.

Poredimo klasični Bloomov filter s tri naučena filtera, koji isti model koriste na
različite načine: LBF (Kraska i sar., 2018), sandwich (Mitzenmacher, 2018) i PLBF
(Vaidya i sar., 2021). Na kraju uvodimo vlastitu izmjenu PLBF-a (PLBF+).

## Sadržaj

```
naucni_bloom.py     # podaci, osobine URL-a, Bloomov filter (i pakovani), LBF, sandwich, PLBF, PLBF+
modeli.py           # kandidati za model (LR, Random Forest, LR nad n-gramima), isti interfejs
eksperimenti.py     # E0-E4 (vidi ispod)
testovi/            # automatski testovi (python -m pytest)
podaci/             # ovdje stavite malicious_phish.csv (nije u repozitoriju, vidi podaci/README.md)
rezultati/          # tabele (CSV) i grafici (PDF/PNG) iz našeg pokretanja
izvjestaj/          # izvještaj: izvjestaj.tex (ACM acmart), reference.bib, slike/, izvjestaj.pdf
literatura/         # popis citiranih radova s linkovima (README.md)
```

## Pokretanje

```bash
git clone https://github.com/Amchi1812/Bloom-Filter-NASP.git
cd Bloom-Filter-NASP
```

1. Preuzmite skup *Malicious URLs Dataset* s Kagglea
   (https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) i stavite
   `malicious_phish.csv` u folder `podaci/`.
2. Instalirajte biblioteke i pokrenite:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest testovi                              # 11 testova (oko 1 s)
python eksperimenti.py > rezultati/izlaz_konzole.txt  # svi eksperimenti (oko 3 min)
```

Prvo pokretanje sprema osobine u `podaci/osobine.npy` (keš). Koristi se jedan fiksni
seed (42), pa su svi rezultati ponovljivi, osim izmjerenih vremena.

## Metodologija

- Ključevi K (208 032 zlonamjerna URL-a) i bezopasni URL-ovi dijele se **60 / 20 / 20**
  (trening / validacija / test, bez preklapanja).
- **Trening:** samo treniranje modela.
- **Validacija:** izbor modela, pragova (τ, f₁, f₂), PLBF regiona i broja regiona k.
- **Test:** samo konačne metrike (FPR, AUC, TPR).
- Filteri sadrže **sve** ključeve iz K, pa nema lažno negativnih (provjerava se u svakoj izgradnji).

## Eksperimenti

| | Šta mjeri | Glavni izlaz |
|---|---|---|
| E0 | izbor glavnog modela (najmanja ukupna memorija PLBF-a pri FPR 1 % na validaciji), raspodjela *score*-a | `e0_modeli.csv`, `e0_odabir_modela.png`, `e0_raspodjela_score.png` |
| E1 | memorija (bita po ključu) i izmjereni FPR za 4 strukture, 6 ciljanih FPR-ova | `e1_memorija_fpr.csv/.png`, `e1_primjer.csv`, `e1_plbf_regioni.csv` |
| E2 | vrijeme upita po fazama: osobine, model, backup filter | `e2_vrijeme.csv`, `e2_vrijeme_upita.png` |
| E3 | FPR na novoj vrsti upita (phishing URL-ovi kojih nema na listi) | `e3_promjena_upita.csv/.png` |
| E4 | PLBF naspram PLBF+ (izbor broja regiona k, pakovani bitovi) | `e4_plbf_plus.csv`, `e4_broj_regiona.png`, `e4_stvarna_memorija.png` |

## PLBF+ (naša izmjena)

1. **Broj regiona k se bira** na validaciji (1–60): najmanji k čija je memorija filtera
   najviše 1 % iznad najmanje. Originalna naša verzija koristi fiksan k = 6.
2. **Pakovani bitovi:** `PakovaniBloomFilter` sprema 8 bitova u bajt (`np.uint8`) umjesto
   jednog bita po bajtu (`np.bool_`). Odgovori su identični (provjereno testom).

Testirano na Python 3.9 (macOS) i Python 3.13 (Linux). Izmjerena vremena (E2, E4) zavise od računara.
