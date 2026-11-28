"""Helper Python puri (solo libreria standard) costruiti sulle funzioni native Rust.

Servono a Pj/Pjp per eliminare il codice ripetuto negli script: pulizia delle colonne,
eliminazione listwise, riepiloghi per gruppo, confronti a coppie con correzione dei
p-value ed etichette inglesi per le tabelle. Il calcolo numerico resta sempre in Rust.

Convenzioni: i valori mancanti sono None o NaN; le posizioni delle righe non vengono
mai spostate (le colonne restano allineate); nessuna funzione modifica gli input.
"""
import math
from collections import Counter

from . import pj_stats_rust as _rust

__all__ = [
    'numero', 'colonna_numerica', 'colonne_numeriche', 'colonne_categoriche',
    'casi_completi', 'riepilogo_variabili', 'descrittive_per_gruppo',
    'confronti_a_coppie', 'bootstrap_per_variabile', 'etichette_en', 'ETICHETTE_EN',
]


def numero(valore):
    """Converte in float finito; None, bool, testo non numerico e inf diventano NaN."""
    if valore is None or isinstance(valore, bool):
        return math.nan
    try:
        x = float(valore)
    except (ValueError, TypeError, OverflowError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def colonna_numerica(valori):
    """Lista di float della stessa lunghezza; i mancanti restano NaN nella stessa posizione."""
    return [numero(v) for v in valori]


def _mancante(valore):
    # A literal label "nan" is still a label; only numeric NaN is missing.
    return valore is None or (isinstance(valore, float) and math.isnan(valore))


def _categoria(valore):
    if _mancante(valore):
        return None
    return str(valore).strip() or None


def colonne_numeriche(data, min_validi=3, quota_numerica=0.9):
    """Colonne di `data` (dict nome -> lista) che sono numeriche.

    Una colonna è numerica se ha almeno `min_validi` numeri e almeno `quota_numerica`
    dei suoi valori non mancanti è convertibile in numero. Le posizioni sono preservate.
    """
    risultato = {}
    for nome, valori in data.items():
        non_mancanti = [v for v in valori if not _mancante(v)]
        numeri = [x for x in map(numero, non_mancanti) if not math.isnan(x)]
        if non_mancanti and len(numeri) >= min_validi and len(numeri) >= quota_numerica * len(non_mancanti):
            risultato[nome] = colonna_numerica(valori)
    return risultato


def colonne_categoriche(data, min_per_livello=2, min_livelli=2, escludi=()):
    """Colonne con almeno `min_livelli` livelli, ciascuno con almeno `min_per_livello` casi.

    Le etichette sono ripulite (strip); testo vuoto, None e NaN diventano None, in posizione.
    `escludi` permette di saltare i nomi già classificati come numerici.
    """
    risultato = {}
    for nome, valori in data.items():
        if nome in escludi:
            continue
        etichette = [_categoria(v) for v in valori]
        conteggi = Counter(e for e in etichette if e is not None)
        if len(conteggi) >= min_livelli and min(conteggi.values()) >= min_per_livello:
            risultato[nome] = etichette
    return risultato


def casi_completi(colonne, gruppi=None):
    """Eliminazione listwise su colonne numeriche (e, se dato, sul vettore dei gruppi).

    Restituisce (colonne_pulite, gruppi_puliti, indici_originali). Tutte le colonne devono
    avere la stessa lunghezza, altrimenti ValueError. `gruppi_puliti` è None se `gruppi` è None.
    """
    numeriche = {nome: colonna_numerica(v) for nome, v in colonne.items()}
    lunghezze = {len(v) for v in numeriche.values()}
    if gruppi is not None:
        lunghezze.add(len(gruppi))
    if len(lunghezze) > 1:
        raise ValueError('All columns must have the same number of rows.')
    n = lunghezze.pop() if lunghezze else 0
    indici = [
        i for i in range(n)
        if all(math.isfinite(v[i]) for v in numeriche.values())
        and (gruppi is None or _categoria(gruppi[i]) is not None)
    ]
    puliti = {nome: [v[i] for i in indici] for nome, v in numeriche.items()}
    g = None if gruppi is None else [_categoria(gruppi[i]) for i in indici]
    return puliti, g, indici


def riepilogo_variabili(colonne):
    """Una riga di descrittive complete (Rust) per ogni colonna numerica, con n e mancanti."""
    righe = []
    for nome, valori in colonne.items():
        numeri = colonna_numerica(valori)
        validi = [x for x in numeri if math.isfinite(x)]
        riga = {'Variabile': nome, 'n_mancanti': len(numeri) - len(validi)}
        if len(validi) >= 2:
            riga.update(_rust.descrittive_complete(validi))
        else:
            riga['n'] = len(validi)
        righe.append(riga)
    return righe


def descrittive_per_gruppo(y, gruppi, min_n=2):
    """Descrittive complete (Rust) di `y` per ciascun livello di `gruppi`, ordinate per livello."""
    pulite, g, _ = casi_completi({'y': y}, gruppi)
    righe = []
    for livello in sorted(set(g)):
        valori = [v for v, gg in zip(pulite['y'], g) if gg == livello]
        riga = {'Gruppo': livello}
        if len(valori) >= max(2, min_n):
            riga.update(_rust.descrittive_complete(valori))
        else:
            riga['n'] = len(valori)
        righe.append(riga)
    return righe


def confronti_a_coppie(y, gruppi, metodo_p='holm', var_uguali=False):
    """t-test indipendenti (Rust) per ogni coppia di gruppi, con p corretto per molteplicità.

    Aggiunge `p_corretto` e `metodo_p` a ogni riga. Errori di stima (gruppi troppo piccoli,
    varianza nulla) vengono sollevati da Rust come ValueError e non vengono nascosti.
    """
    pulite, g, _ = casi_completi({'y': y}, gruppi)
    livelli = sorted(set(g))
    if len(livelli) < 2:
        raise ValueError('At least two groups are required.')
    campioni = {lv: [v for v, gg in zip(pulite['y'], g) if gg == lv] for lv in livelli}
    righe = []
    for i, a in enumerate(livelli):
        for b in livelli[i + 1:]:
            esito = _rust.ttest_indipendente(campioni[a], campioni[b], var_uguali=var_uguali)
            righe.append({'Gruppo_1': a, 'Gruppo_2': b, **esito})
    corretti = _rust.correggi_p([r['p_value'] for r in righe], metodo=metodo_p)
    for riga, p in zip(righe, corretti):
        riga['p_corretto'] = p
        riga['metodo_p'] = metodo_p
    return righe


def bootstrap_per_variabile(colonne, statistica='media', metodo='bca', n_reps=10000,
                            alpha=0.05, seed=123456789, completo=False):
    """Bootstrap (Rust, parallelo e riproducibile) per ogni colonna numerica.

    I mancanti vengono eliminati colonna per colonna. Con `completo=False` restano solo le
    colonne principali (stima, bias, SE, intervallo); con `completo=True` tutto l'output Rust.
    """
    principali = ('statistica', 'metodo', 'stima_originale', 'bias', 'se_bootstrap',
                  'ci_lower', 'ci_upper', 'n', 'n_ricampionamenti')
    righe = []
    for nome, valori in colonne.items():
        validi = [x for x in colonna_numerica(valori) if math.isfinite(x)]
        esito = _rust.bootstrap_ci(validi, statistica=statistica, n_reps=n_reps, alpha=alpha,
                                   seed=seed, metodo=metodo)
        riga = {'Variabile': nome}
        riga.update(esito if completo else {k: esito[k] for k in principali})
        righe.append(riga)
    return righe


ETICHETTE_EN = {
    'Variabile': 'Variable', 'Media': 'Mean', 'Mediana': 'Median', 'Varianza': 'Variance',
    'Dev_Std': 'SD', 'Metodo': 'Method', 'Effetto': 'Effect', 'Gruppo': 'Group',
    'Stima': 'Estimate', 'Intercetta': 'Intercept', 'Covariata': 'Covariate',
    'Media_Aggiustata': 'Adjusted mean', 'Fattore': 'Factor', 'Fonte': 'Source',
    'Statistica': 'Statistic', 'Valore': 'Value',
    'media': 'Mean', 'mediana': 'Median', 'dev_std': 'SD', 'errore_std': 'SE',
    'varianza': 'Variance', 'Livello': 'Level', 'Frequenza': 'Frequency',
    'Percentuale': 'Percent', 'Perc_Cumulata': 'Cumulative percent',
    'Variabile_1': 'Variable 1', 'Variabile_2': 'Variable 2', 'Correlazione': 'Correlation',
    'intercetta': 'Intercept', 'pendenza': 'Slope', 'se_intercetta': 'Intercept SE',
    't_intercetta': 'Intercept t', 'p_intercetta': 'Intercept p', 'se_pendenza': 'Slope SE',
    't_pendenza': 'Slope t', 'p_pendenza': 'Slope p',
    'ci_95_pendenza_lower': 'Slope lower 95%', 'ci_95_pendenza_upper': 'Slope upper 95%',
    'df_residui': 'Residual df', 'media_g1': 'Group 1 mean', 'media_g2': 'Group 2 mean',
    'diff_medie': 'Mean difference', 'Media_Osservata': 'Observed mean',
    'SE_Aggiustata': 'Adjusted SE', 'Gruppo (Aggiustato)': 'Group (adjusted)',
    'Gruppo (Aggiustato per Covariata)': 'Group (adjusted for covariate)',
    'Errore Residuo': 'Residual error',
    'ANOVA Classica (Fisher)': 'Classical ANOVA (Fisher)',
    "Welch's ANOVA (Robusta Eteroschedastica)": "Welch's ANOVA (unequal variances)",
    'Kruskal-Wallis (Non Parametrico)': 'Kruskal-Wallis (nonparametric)',
    "Pillai's Trace (Robusta)": "Pillai's trace",
    'Gruppo_1': 'Group 1', 'Gruppo_2': 'Group 2', 'p_corretto': 'Adjusted p',
    'metodo_p': 'P adjustment', 'n_mancanti': 'Missing',
    't_stat': 't', 'p_value': 'p', 'cohen_d': "Cohen's d", 'se_diff': 'SE difference',
    'ci_95_lower': 'Lower 95% CI', 'ci_95_upper': 'Upper 95% CI',
    'Test': 'Test',
    'statistica': 'Statistic', 'metodo': 'Method', 'stima_originale': 'Estimate',
    'se_bootstrap': 'Bootstrap SE', 'ci_lower': 'Lower CI', 'ci_upper': 'Upper CI',
    'n_ricampionamenti': 'Resamples', 'accelerazione': 'Acceleration',
    'bca': 'BCa', 'percentile': 'Percentile', 'basic': 'Basic',
}


def etichette_en(righe):
    """Traduce chiavi e metodi/statistiche noti; nomi di variabili e gruppi restano invariati.

    Le etichette inglesi sono i testi sorgente: la traduzione nelle altre lingue avviene nel
    lato R di Pj (backend R6), non in Python.
    """
    return [
        {ETICHETTE_EN.get(k, k): ETICHETTE_EN.get(v, v)
         if k in ('Metodo', 'metodo', 'Test', 'statistica') and isinstance(v, str) else v
         for k, v in riga.items()}
        for riga in righe
    ]
