# API statistica 1.2.0 — uso e limiti

Importazione in Pj/Pjp: `import pj_stats_rust as rust`. I risultati sono numeri
non arrotondati: l'arrotondamento appartiene alle tabelle, non ai calcoli successivi.
Gli esempi completi sono in `examples/82_...`, `83_...`, `84_...` e nei sei demo.
Non serve uno script Service. Non vengono modificati `data` o `dataext`.

## Dati e valori mancanti

Le funzioni native su vettori richiedono valori finiti, salvo quando una funzione
documenta esplicitamente una politica dei mancanti. Filtrare congiuntamente gli
input appaiati, i predittori e l'esito; eliminare i mancanti separatamente rompe
l'allineamento. `rust.pj_helpers.casi_completi(colonne, gruppi)` restituisce
colonne pulite, gruppi e indici originali. Gli helper non modificano gli input.

NaN numerico e None sono mancanti; una categoria testuale `"nan"` resta una
categoria. `colonne_numeriche` applica quota/minimo di valori validi senza contare
i NaN nel denominatore. `etichette_en` preserva i nomi dati dall'utente.

## Distribuzioni

`normale_cdf/sf/quantile`, `t_cdf/sf/quantile(x, df)`,
`chi2_cdf/sf/quantile(x, df)`, `f_cdf/sf/quantile(x, df1, df2)` accettano
uno scalare o una lista come primo argomento. `sf` calcola direttamente la coda
destra: usarla anziché sottrarre da uno una CDF vicina a uno. I quantili accettano
probabilità tra zero e uno. `nct_cdf(x, df, ncp)` e `ncf_cdf(x, df1, df2, ncp)`
aggiungono le distribuzioni non centrali. Non sono un sostituto di ogni servizio
di scipy.stats, ma eliminano quella dipendenza per queste operazioni.

## Tabelle di contingenza

```python
fisher = rust.fisher_esatto([[10, 3], [2, 15]])
```

Le righe rappresentano i gruppi, le colonne esito/non-esito; l'ordine determina
verso e interpretazione dell'odds ratio. Fisher restituisce p, OR condizionale
MLE e CI esatto condizionale. Non confondere quest'OR con `a*d/(b*c)` e il CI
Wald di `associazione_tabella`. Supporto della distribuzione ipergeometrica e
conteggi sono controllati: margini molto grandi sono ammessi solo entro i limiti
espliciti di rappresentazione e di supporto del codice.

`mcnemar` riguarda dati binari appaiati; restituisce anche p esatto sui discordanti.
`chi2_yates` è Pearson 2x2 con correzione di continuità. `g_test` espone anche
la correzione di Williams. `contingenza` storico resta il chi-quadro di Pearson:
il metodo non diventa esatto automaticamente con frequenze attese piccole.

## Regressione multipla e presupposti

```python
fit = rust.regressione_multipla(y, [age, baseline],
    nomi=['Age', 'Baseline'], diagnostica=True)
```

La matrice `x` è una lista di **colonne**, allineate a `y`. Intercetta di default.
Coefficienti, SE/test/CI classici e HC3 sono distinti; il modello espone R²,
R² corretto, F e diagnostiche leverage/residui/Cook. HC3 non elimina la necessità
di specificare correttamente il modello o di considerare dipendenze fra soggetti.
Collinearità e disegno non stimabile producono errori, non coefficienti inventati.

`shapiro_wilk` supporta n=3..5000. `levene(gruppi, centro='median')` corrisponde
alla centratura Brown–Forsythe; non equivale a una prova generale di adeguatezza
del modello. I test sui residui stimati sono diagnostiche esplorative.

## Ranghi e dimensioni dell'effetto

Wilcoxon signed-rank supporta dati appaiati o differenze, alternative bilaterali/
unilaterali e trattamento degli zeri Wilcox/Pratt. Il calcolo esatto è limitato
ai casi previsti dal codice senza ties; leggere il campo `exact`, non presumere
che ogni piccolo campione riceva automaticamente inferenza esatta.

`kruskal_wallis(gruppi)` e `dunn_posthoc(gruppi, correzione_p='holm')` correggono
i ranghi per ties. Kendall supporta tau-b/tau-c. Le funzioni storiche Mann–Whitney
e Spearman mantengono i loro p asintotici; la revisione non ne cambia il default.

`effetto_hedges(g1,g2)` usa SD pooled e correzione J; il CI di g deriva dalla t
non centrale sotto il modello normale a varianza comune. `effetto_hedges_appaiato`
usa SD delle differenze: gz non è lo stesso standardizzatore di g indipendente.
Cliff delta è la differenza fra probabilità di dominanza, con CI Feng–Cliff.
Rank-biserial indipendente coincide nella stima con delta ma usa il proprio CI
asintotico Fisher; quello appaiato usa i ranghi con segno. Non sono CI esatti
distribution-free, soprattutto con campioni piccoli o effetti al limite ±1.

## Ricampionamento

```python
r = rust.bootstrap_confronto(a, b, statistica='diff_medie',
    n_reps=5000, metodo='bca', seed=83, n_thread=2)
p = rust.test_permutazione(a, b, n_perm=5000, seed=83, esatto=False)
```

`bootstrap_ci`: media/mediana/varianza/SD, metodi percentile/basic/BCa.
`bootstrap_confronto`: differenza medie/mediane o rapporto medie; le situazioni
di denominatore nullo o BCa non definito restituiscono errore. Per la correlazione
usare `bootstrap_correlazione`. Le repliche sono deterministiche per seed/indice.
Il jackknife BCa non ha costo costante: rispettare i limiti di lavoro/input.

Permutazioni indipendenti richiedono scambiabilità sotto H0; quelle appaiate
usano sign-flip delle differenze, con le relative assunzioni di simmetria.
L'enumerazione esatta avviene entro limiti espliciti; Monte Carlo usa `(b+1)/(B+1)`
e riporta `p_se`. Non confrontare direttamente p di campioni diversi.
I generatori storici `bootstrap_media` e `bootstrap_statistica` sono conservati.

## Molte colonne e descrittive robuste

```python
rows = rust.ttest_colonne({'Outcome': [1, 4, 3, 7, 2, None, 8, 9, 5, 10]},
    ['A']*5 + ['B']*5, 'A', 'B', metodo_p='holm', n_thread=2)
extra = rust.descrittive_extra([1, 2, 2, 4, 5, 8, 20], trim=.2)
```

`ttest_colonne` è per due gruppi indipendenti: Welch di default o Student pooled
con `var_uguali=True`. Le colonne sono in ordine di inserimento del dizionario;
None/NaN vengono omessi per colonna, senza spostare i gruppi. Altri gruppi non
entrano nei due campioni richiesti. Colonne non stimabili mantengono una riga
`error`, p e CI None; i p corretti contano solo i test validi. CI non corretti per
molteplicità. Infinito non è un mancante e produce errore.

La media troncata elimina `floor(n*trim)` osservazioni da ciascuna coda;
quella winsorizzata le sostituisce con i valori di confine rimasti. `mode` è una
lista: può avere più valori, o essere vuota quando tutti sono distinti.

Il CI per la mediana usa statistiche d'ordine e distribuzione Bin(n,.5), per la
mediana di popolazione continua. La copertura è discreta e almeno quella richiesta;
ties possono renderla conservativa. Se n è troppo piccolo per un CI limitato,
None/None, `ci_bounded=False`, `ci_rank=0`, `ci_coverage=1` indicano l'intervallo
non limitato. Non viene presentato come 95% un intervallo che copre meno del 95%.

## Confronti multipli e potenza

`tukey_hsd(gruppi, labels=None, alpha=.05)` implementa Tukey–Kramer anche con
numerosità diverse, usando MSE pooled. `games_howell` usa SE e df Welch per coppia.
Entrambi restituiscono tutte le coppie, differenza gruppo1–gruppo2, SE, df, q,
p già corretto per la famiglia e CI. Non applicare nuovamente Holm a questi p.
Non viene imposto un preliminare ANOVA significativo.

`range_studentizzato_cdf(q,k,df)` e `_quantile(p,k,df)` usano integrazione numerica
della definizione normale/chi-quadro, 2≤k≤100, df≥1 o +infinito. I quantili
richiedono più calcolo di una normale: non richiamarli inutilmente in grandi loop.

```python
power = rust.potenza_t(40, .5)
plan = rust.numerosita_t(.5, potenza=.8)
anova_plan = rust.numerosita_anova(4, .25, potenza=.8)
```

Potenza prospettica, non “potenza osservata” dal risultato del campione. Per t
indipendente `n` è per gruppo, dimensioni uguali e SD comune; `effetto` è delta/SD.
Per `tipo='appaiato'`, n indica coppie e l'effetto è delta/SD delle differenze;
`tipo='singolo'` è one-sample. `alternativa='two-sided'` include entrambe le code;
`greater/less` rispettano il segno dell'effetto. ANOVA assume k gruppi bilanciati,
effetti f di Cohen e modello one-way a effetti fissi.

Le funzioni numerosita restituiscono il minimo intero n che raggiunge il target
e la potenza dell'intero precedente, con limite di ricerca 10^7. Nessun aumento
automatico per abbandoni, clustering, confronti multipli o disegni longitudinali.
