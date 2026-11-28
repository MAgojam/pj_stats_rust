# Compilazione pj_stats_rust 1.2.0

Sorgente canonica: Y:/A_Lavoro/pj_stats_rust. La copia pj_stats_rust_update resta
intatta. Questa guida Markdown sostituisce per il lavoro corrente il DOCX della
copia originale, non importato perché conserva percorsi e istruzioni superati.

## Windows

```powershell
Set-Location Y:/A_Lavoro/pj_stats_rust
$env:PATH='C:/Users/MAgo/.cargo/bin;'+$env:PATH
& C:/Python314/python.exe -B build_native.py --offline
```

Toolchain verificata: CPython 3.14.7, Rust/Cargo 1.99.1, MSVC x64. Omettere
--offline se le dipendenze Cargo non sono già nella cache. Cargo.lock è versionato.
Lo script esegue cargo test --lib --no-default-features --release --locked e cargo build --release
--locked, quindi tredici suite Python. I test eseguibili collegano libpython; il modulo
Python usa invece la feature extension-module per essere caricato dal suo host. Pubblica l'artefatto locale solo se passano.

## Ubuntu 26.04 WSL2

```bash
cd /home/magojam/A_Lavoro/pj_stats_rust
export PATH="$HOME/.cargo/bin:$PATH"
python3 -B build_native.py --offline
```

Toolchain rilevata: Python 3.14.4 e rustc 1.100.0. Usare prodotti Linux separati;
non copiare target/.venv Windows. Un clone pulito si aggiorna da commit con
 git pull --ff-only. Per sorgenti ancora non committati usare uno snapshot di
revisione con digest esplicito, senza attribuirli al solo commit HEAD.

## macOS

Workflow .github/workflows/CI.yml: macos-15-intel e macos-15, CPython 3.13 e Rust
stable; versioni effettive nei report. Comandi operativi:

```powershell
gh workflow run CI.yml --repo MAgojam/pj_stats_rust
gh run list --repo MAgojam/pj_stats_rust
gh run download NUMERO_RUN --repo MAgojam/pj_stats_rust --dir artifacts/NUMERO_RUN
```

Il build imposta LC_ID_DYLIB a @rpath/pj_stats_rust.abi3.so, firma ad-hoc e
verifica con codesign --verify --strict. Non è notarizzazione Apple. Il test
JMO scaricato da browser e in quarantena richiede ancora un Mac reale.

## Artefatti e Pj

Ogni dist/<tag>/ contiene binario, BUILD_NATIVE.json e python/ con loader/helper
provati. Il report registra commit/stato dirty, digest, strumenti, SHA256 e prove.
Non combinare il binario con helper modificati successivamente.

```powershell
python -B scripts/stage_pj.py --module ../Pj --artifact dist/win_amd64 --python-layer --dry-run
python -B scripts/stage_pj.py --module ../Pj --artifact dist/win_amd64 --python-layer
```

Tag: win_amd64, linux_x86_64, macosx_x86_64, macosx_arm64. Catalogo e binari di
Pj devono concordare sulla versione prima di distribuire i quattro JMO. Lo staging
crea backup ma non installa il modulo. Il compilatore locale Pj è compile.r,
usa jamovi-port-28.19.0-dev (28.19.0.1). Non installare con jamovi e file in uso.
Cache, build, dist, target, artifacts, local e .venv restano locali.

## Sorgenti e commit

Versione in Cargo.toml/Cargo.lock; consumer in Pj/inst/extdata/mzPj_native_libraries.json.
Non cambiare le fixture storiche per adeguarne artificialmente la versione.
Il 28/11/2026 il proprietario ha autorizzato commit -S e passaggio del repository
Rust a pubblico dopo revisione/test: sostituisce il precedente vincolo privato.
Conservare sorgenti corrispondenti e script dei binari distribuiti. Concordare
separatamente con Team Core la compilazione sul server della Libreria.
Il PIN GPG va nella finestra nativa, mai in chat o script. Non aggiungere cache,
credenziali o file della revisione locale al repository.
