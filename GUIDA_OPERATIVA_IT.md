# Progetto indipendente pj_stats_rust

La sorgente di riferimento è Y:/A_Lavoro/pj_stats_rust. Il repository GitHub
MAgojam/pj_stats_rust deve restare privato. Pj è un utilizzatore della libreria,
non il contenitore del progetto. La versione della libreria resta 1.1.0:
questa separazione non introduce nuove funzioni statistiche.

## Windows locale

In PowerShell, dalla cartella del progetto:

```powershell
$env:PATH='C:/Users/MAgo/.cargo/bin;'+$env:PATH
& C:/Python314/python.exe -B build_native.py
```

Servono Rust/Cargo e gli strumenti MSVC già usati su questo PC. I risultati
sono dist/win_amd64 e il pacchetto importabile dist/python. Il build non
modifica Python di sistema o Pj. La .venv spostata è conservata come cache
locale; gli ambienti virtuali contengono percorsi assoluti e vanno ricreati
se necessari. Non usarla come requisito del build.

## Ubuntu 26.04 WSL2 locale

Usare un clone di compilazione nella home Linux, evitando di riutilizzare i
prodotti Windows. Il clone legge la sorgente locale già firmata e versionata:

```bash
git clone --no-hardlinks /mnt/y/A_Lavoro/pj_stats_rust ~/pj_stats_rust-build
cd ~/pj_stats_rust-build
export PATH="$HOME/.cargo/bin:$PATH"
python3 -B build_native.py
```

Se il clone esiste già ed è pulito, aggiornarlo con git pull --ff-only. I
binari restano in dist/linux_x86_64 del clone Linux. Per lo staging copiarne
la directory dell'artefatto nel dist del progetto Windows, oppure usare lo
script stage_pj.py da WSL indicando il vero percorso del modulo Pj.

## Apple Intel e Silicon con GitHub Actions

La CI del repository privato parte su push a main, pull request o comando
manuale. Compila solo su macos-15-intel e macos-15, esegue entrambe le suite,
verifica architettura e SHA256 e conserva due artefatti privati per14giorni.
Ogni artefatto contiene binario e BUILD_NATIVE.json; nessun sorgente, sdist o
pubblicazione PyPI. Windows e Linux restano locali.

```powershell
gh workflow run CI.yml --repo MAgojam/pj_stats_rust
gh run list --repo MAgojam/pj_stats_rust
gh run download NUMERO_RUN --repo MAgojam/pj_stats_rust --dir artifacts/NUMERO_RUN
```

Per conservare un build oltre la scadenza, scaricare i due artefatti e i log.
La sorgente Git privata e Cargo.lock consentono di ricompilarli in futuro.
Non serve più trasferire sorgenti cifrati nel repository pubblico di Pj.

## Trasferimento controllato a Pj

Prima leggere BUILD_NATIVE.json, controllare versione, commit, architettura,
test e SHA256. Lo staging è esplicito e crea un backup del vecchio binario:

```powershell
python -B scripts/stage_pj.py --module ../Pj --artifact dist/win_amd64 --dry-run
python -B scripts/stage_pj.py --module ../Pj --artifact dist/win_amd64
```

Sostituire la directory dell'artefatto per Linux/macOS. Il catalogo Pj deve
corrispondere alla versione della libreria; non viene aggiornato implicitamente.
Poi ricompilare separatamente i quattro JMO e verificare Pj Embedded/System,
API e script71–73. Non sostituire gli asset di release già pubblicate.
prepare_jmo_source.py richiede ora --module esplicito, oltre a --platform e
--output oppure --in-place per i soli checkout temporanei.

## Ripresa e firma

Prima di commit controllare git status: target, dist, artifacts, .venv e binari
sono esclusi. Firmare con commit -S; GNUPGHOME va impostato a
C:/Users/MAgo/.gnupg. Risvegliare keyboxd e gpg-agent secondo il kit comune;
il PIN va nella finestra nativa e mai in chat o script. Verificare la firma
locale e su GitHub. Il repository deve restare PRIVATE anche dopo il push.
Il kit comune per i JMO resta in Y:/A_Lavoro/jamovi_build_kit.
