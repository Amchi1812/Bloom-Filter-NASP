"""
Modeli mašinskog učenja koji daju score s(x) za naučene filtere.

Svi modeli imaju isti interfejs, pa ih eksperimenti koriste na isti način:
    treniraj(urlovi, X, indeksi, y)   -> trenira model na zadanim URL-ovima
    score_svi(urlovi, X)              -> score za sve URL-ove (paketno)
    osobine(lista_urlova)             -> faza (a): ulaz za model
    predikcija(ulaz)                  -> faza (b): score za taj ulaz
    teorijska_bita                    -> veličina po pravilu iz izvještaja
    pickle_bajta                      -> stvarna (serijalizovana) veličina

Pravilo za teorijsku veličinu: 32 bita po parametru linearnog modela,
128 bita po čvoru stabla; StandardScaler 2 * broj_osobina * 32 bita.
"""
import pickle

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import naucni_bloom as nb


class ModelOsobine:
    """Model nad 46 leksičkih osobina URL-a (logistička regresija ili Random Forest)."""

    def __init__(self, ime, opis, konstruktor):
        self.ime, self.opis, self._konstruktor = ime, opis, konstruktor
        self.model = None

    def treniraj(self, urlovi, X, indeksi, y):
        self.model = self._konstruktor()
        self.model.fit(X[indeksi], y)
        return self

    def score_svi(self, urlovi, X):
        return self.model.predict_proba(X)[:, 1]

    def osobine(self, lista):
        return nb.matrica_osobina(lista)

    def predikcija(self, ulaz):
        return self.model.predict_proba(ulaz)[:, 1]

    def jedna_nit(self):
        """Pojedinačni upiti: bez pokretanja paralelnih niti za svaki poziv."""
        posljednji = self.model[-1] if hasattr(self.model, "steps") else self.model
        if hasattr(posljednji, "n_jobs"):
            posljednji.set_params(n_jobs=1)

    @property
    def teorijska_bita(self):
        return nb.velicina_modela_bita(self.model)

    @property
    def pickle_bajta(self):
        return nb.velicina_modela_stvarno_bajta(self.model)


class ModelNgram:
    """
    Logistička regresija nad znakovnim n-gramima URL-a (3 i 4 znaka).
    HashingVectorizer preslikava n-grame u fiksan broj osobina (2^b), pa je
    veličina modela poznata unaprijed: 2^b koeficijenata + slobodni član.
    """

    def __init__(self, ime, opis, bitovi):
        self.ime, self.opis = ime, opis
        self.vek = HashingVectorizer(analyzer="char", ngram_range=(3, 4), n_features=2 ** bitovi,
                                     alternate_sign=False, norm="l2")
        self.model = None

    def treniraj(self, urlovi, X, indeksi, y):
        self.model = SGDClassifier(loss="log_loss", alpha=1e-6, max_iter=20, tol=None,
                                   random_state=42)
        self.model.fit(self.vek.transform([urlovi[i] for i in indeksi]), y)
        return self

    def score_svi(self, urlovi, X):
        s = np.empty(len(urlovi))
        for a in range(0, len(urlovi), 100000):
            s[a:a + 100000] = self.model.predict_proba(self.vek.transform(urlovi[a:a + 100000]))[:, 1]
        return s

    def osobine(self, lista):
        return self.vek.transform(lista)

    def predikcija(self, ulaz):
        return self.model.predict_proba(ulaz)[:, 1]

    def jedna_nit(self):
        pass

    @property
    def teorijska_bita(self):
        return (self.model.coef_.size + 1) * 32

    @property
    def pickle_bajta(self):
        return len(pickle.dumps((self.vek, self.model), protocol=pickle.HIGHEST_PROTOCOL))


def kandidati(seed):
    """
    Kandidati za model. Konfiguracije su izabrane tako da pokriju raspon od
    vrlo malog do prevelikog modela u odnosu na klasični filter (~243 KiB pri
    FPR 1 %); za n-gram model probamo tri veličine (2^12, 2^14, 2^16 osobina).
    """
    return [
        ModelOsobine("LR (46 osobina)", "logistička regresija nad 46 leksičkih osobina",
                     lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))),
        ModelOsobine("RF 10×8", "Random Forest, 10 stabala, maks. dubina 8",
                     lambda: RandomForestClassifier(n_estimators=10, max_depth=8,
                                                    random_state=seed, n_jobs=-1)),
        ModelOsobine("RF 30×14", "Random Forest, 30 stabala, maks. dubina 14",
                     lambda: RandomForestClassifier(n_estimators=30, max_depth=14,
                                                    random_state=seed, n_jobs=-1)),
        ModelNgram("LR n-grami 2^12", "logistička regresija nad n-gramima, 2^12 osobina", 12),
        ModelNgram("LR n-grami 2^14", "logistička regresija nad n-gramima, 2^14 osobina", 14),
        ModelNgram("LR n-grami 2^16", "logistička regresija nad n-gramima, 2^16 osobina", 16),
    ]


def isti_kao(model, seed):
    """Novi, netrenirani primjerak modela iste konfiguracije (za E3)."""
    return next(m for m in kandidati(seed) if m.ime == model.ime)
