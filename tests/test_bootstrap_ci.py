"""Test di bootstrap_ci con un'implementazione Python indipendente (stesso generatore SplitMix64,
stessa derivazione del seed per replica, quantili di tipo 7, BCa con statistics.NormalDist).
CPython >=3.10, solo libreria standard. PJ_NATIVE_PATH seleziona una build preparata."""
import math, os, pathlib, random, statistics, sys, unittest
PROJECT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get('PJ_NATIVE_PATH', str(PROJECT / 'dist/python')))
import pj_stats_rust as rust

M = (1 << 64) - 1
ND = statistics.NormalDist()


class SplitMix64:
    def __init__(self, state):
        self.state = state & M

    def next(self):
        self.state = (self.state + 0x9E3779B97F4A7C15) & M
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & M
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & M
        return z ^ (z >> 31)

    def index(self, n):
        soglia = ((-n) & M) % n
        while True:
            r = self.next()
            if r >= soglia:
                return r % n


def stime(dati, stat, n_reps, seed):
    n = len(dati)
    out = []
    for r in range(n_reps):
        base = (seed + r * 0xD1B54A32D192ED03) & M
        rng = SplitMix64(SplitMix64(base).next())
        out.append(stat([dati[rng.index(n)] for _ in range(n)]))
    return out


def quantile7(ordinati, p):
    h = (len(ordinati) - 1) * p
    lo, hi = math.floor(h), math.ceil(h)
    return ordinati[lo] * (1 - (h - lo)) + ordinati[hi] * (h - lo)


def jackknife(dati, stat):
    return [stat(dati[:i] + dati[i + 1:]) for i in range(len(dati))]


def attesi(dati, stat, n_reps, alpha, seed, metodo):
    originale = stat(dati)
    ordinate = sorted(stime(dati, stat, n_reps, seed))
    if metodo == 'percentile':
        return quantile7(ordinate, alpha / 2), quantile7(ordinate, 1 - alpha / 2), None
    if metodo == 'basic':
        return (2 * originale - quantile7(ordinate, 1 - alpha / 2),
                2 * originale - quantile7(ordinate, alpha / 2), None)
    sotto = sum(v < originale for v in ordinate)
    uguali = sum(v == originale for v in ordinate)
    z0 = ND.inv_cdf((sotto + 0.5 * uguali) / n_reps)
    jack = jackknife(dati, stat)
    jm = statistics.fmean(jack)
    den = sum((jm - v) ** 2 for v in jack)
    a = sum((jm - v) ** 3 for v in jack) / (6 * den ** 1.5) if den > 0 else 0.0
    def livello(z):
        return ND.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
    p1, p2 = livello(ND.inv_cdf(alpha / 2)), livello(ND.inv_cdf(1 - alpha / 2))
    return quantile7(ordinate, p1), quantile7(ordinate, p2), (z0, a)


def sd(valori):
    return statistics.stdev(valori)


STATISTICHE = {'media': statistics.fmean, 'mediana': statistics.median,
               'dev_std': sd, 'varianza': statistics.variance}


def campione(n=30, seed=7):
    rng = random.Random(seed)
    return [round(rng.lognormvariate(0.5, 0.6), 4) for _ in range(n)]


class BootstrapCITests(unittest.TestCase):
    def test_metodi_e_statistiche_contro_implementazione_indipendente(self):
        dati = campione()
        for nome, stat in STATISTICHE.items():
            for metodo in ('percentile', 'basic', 'bca'):
                with self.subTest(statistica=nome, metodo=metodo):
                    r = rust.bootstrap_ci(dati, statistica=nome, n_reps=400, alpha=0.1,
                                          seed=2024, metodo=metodo, n_thread=1)
                    lo, hi, extra = attesi(dati, stat, 400, 0.1, 2024, metodo)
                    self.assertAlmostEqual(r['ci_lower'], lo, places=6)
                    self.assertAlmostEqual(r['ci_upper'], hi, places=6)
                    self.assertAlmostEqual(r['stima_originale'], stat(dati), places=9)
                    if extra:
                        self.assertAlmostEqual(r['z0'], extra[0], places=6)
                        self.assertAlmostEqual(r['accelerazione'], extra[1], places=9)

    def test_risultato_indipendente_dal_numero_di_thread(self):
        dati = campione(40)
        riferimento = rust.bootstrap_ci(dati, statistica='mediana', n_reps=1500, seed=5, n_thread=1)
        for thread in (2, 4, 7):
            r = rust.bootstrap_ci(dati, statistica='mediana', n_reps=1500, seed=5, n_thread=thread)
            for chiave in ('ci_lower', 'ci_upper', 'se_bootstrap', 'stima_bootstrap', 'z0', 'accelerazione'):
                self.assertEqual(r[chiave], riferimento[chiave], chiave)
            self.assertEqual(r['n_thread'], thread)

    def test_riproducibile_e_dipende_dal_seed(self):
        dati = campione()
        a = rust.bootstrap_ci(dati, seed=1, n_reps=500)
        self.assertEqual(a, rust.bootstrap_ci(dati, seed=1, n_reps=500))
        self.assertNotEqual(a['se_bootstrap'], rust.bootstrap_ci(dati, seed=2, n_reps=500)['se_bootstrap'])

    def test_media_normale_percentile_vicino_a_t(self):
        rng = random.Random(11)
        dati = [rng.gauss(10, 2) for _ in range(200)]
        r = rust.bootstrap_ci(dati, n_reps=4000, seed=3, metodo='percentile')
        t = rust.descrittive_complete(dati)
        self.assertAlmostEqual(r['ci_lower'], t['ci_95_lower'], delta=0.1)
        self.assertAlmostEqual(r['ci_upper'], t['ci_95_upper'], delta=0.1)

    def test_errori(self):
        dati = campione(10)
        casi = [dict(dati=[1.0, 2.0]), dict(dati=dati, statistica='moda'), dict(dati=dati, metodo='x'),
                dict(dati=dati, alpha=1.0), dict(dati=dati, n_reps=1), dict(dati=dati, n_thread=0),
                dict(dati=dati, n_thread=65), dict(dati=[1.0, float('nan'), 2.0, 3.0])]
        for argomenti in casi:
            with self.subTest(argomenti=str(argomenti)[:60]), self.assertRaises(ValueError):
                rust.bootstrap_ci(**argomenti)
        with self.assertRaises(ValueError):
            rust.bootstrap_ci(list(map(float, range(20001))), statistica='mediana', n_reps=2, metodo='bca')


if __name__ == '__main__':
    unittest.main()
