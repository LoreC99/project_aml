# Recap delle correzioni — Parte 1

## In breve

- Mancavano `calibration/` e `models/`: ora si scaricano dal notebook e l'**oggetto attivo** viene calcolato davvero (prima era sempre "nessuno").
- L'augmentation ora non può più rendere sbagliate le annotazioni 3D.
- Il codice è passato dal notebook a un pacchetto Python (`dexycb/`) con test; il notebook è sceso da 11 MB a pochi KB.

**Per usarlo su Colab:** la prima cella del notebook scarica il codice da GitHub, o lo aggiorna se c'è già. Di norma usa `main`; per provare un altro branch basta cambiare `BRANCH` in quella cella, solo su Colab.

## Cosa è cambiato e perché

### 1. Download di `calibration` e `models`
**Prima:** non venivano scaricati. Il codice usava una `K` inventata e saltava le mesh senza avvisare.
**Ora:** `dexycb/download.py` scarica tutto da https://dex-ycb.github.io/. Di `models` (1,4 GB) estrae solo le 21 mesh usate. Se una cartella manca, il dataset dà errore.
**Perché:** la `K` inventata spostava le proiezioni di 11–16 pixel, e senza mesh l'oggetto attivo, richiesto dalla traccia, non si può calcolare.

### 2. Crash nella lettura delle calibrazioni
**Prima:** `yaml.safe_load`. Scaricando le calibrazioni il codice sarebbe **andato in errore**, perché quei file contengono un tag (`!!python/tuple`) che `safe_load` rifiuta.
**Ora:** un loader che accetta quel solo tag, restando sicuro.

### 3. Oggetto attivo
**All'inizio:** si controllava solo l'oggetto afferrato nella sequenza, con soglia 3 cm dai 21 joint; poi tutti gli oggetti, con soglia 1 cm dai joint.
**Ora:** si misura la distanza tra i **778 vertici** della mano annotata e la **superficie** di ogni oggetto, e si prende il più vicino, con soglia **5 mm** (`dexycb/contact.py`).
**Perché dai vertici:** i joint sono quasi tutti dentro la mano, quindi la loro distanza dall'oggetto cambia da presa a presa anche quando c'è contatto.

DexYCB non annota il contatto, quindi la soglia è una nostra scelta. Per controllarla si è guardato il frame in cui l'oggetto comincia a muoversi (spostamento oltre 5 mm), quando la mano lo sta toccando per forza. Su 22 sequenze (13 mani destre, 9 sinistre, 15 oggetti):

| Distanza in quel frame | minima | massima |
|---|---|---|
| dai joint (prima) | 1,2 mm | 8,0 mm |
| dai vertici (ora) | 0,1 mm | 0,6 mm |

| Criterio | Frame con contatto | Oggetto in movimento ma "senza contatto" | Anticipo mediano sul movimento |
|---|---|---|---|
| joint, 5 mm | 47,3% | 23,4% | 1 frame |
| joint, 10 mm (prima) | 66,9% | 0,3% | 5 frame |
| vertici, 2 mm | 66,2% | 0% | 4 frame |
| **vertici, 5 mm** | **68,8%** | **0%** | **6 frame** |
| vertici, 10 mm | 70,9% | 0% | 8 frame |

Le percentuali sono sui frame con la mano annotata. Con i vertici il risultato dipende poco dalla soglia: tra 2 e 5 mm cambia il 2,6% dei frame, quelli appena prima della presa. Si usa 5 mm perché è il valore che la traccia cita per le mappe di contatto. L'oggetto attivo è sempre risultato quello afferrato.

### 4. Frame senza contatto
**Prima:** venivano solo contati.
**Ora:** due modi per gestirli, come chiede la traccia:
- `frames="contact"` li esclude (`frames="hand"` esclude solo quelli senza mano);
- `has_contact`, in ogni campione, permette di tenerli e mascherare la loss dell'oggetto.

### 5. Data augmentation
**Prima:** anche flip, rotazione, crop e depth dropout.
**Ora:** solo color jitter, blur e rumore, applicati solo al train.
**Perché:**
- *flip* e *rotazione* cambiavano immagine e joint 2D ma non joint 3D, posa MANO e pose degli oggetti: il modello avrebbe imparato da annotazioni sbagliate;
- il *crop* era corretto, ma HaMeR usa già ritagli centrati sulla mano: va fatto nel preprocessing della Parte 2;
- il *depth dropout* non serve a un modello che usa solo RGB.

### 6. Altri interventi
- **Depth:** valori oltre 10 m (fino a 65,5 m, rumore del sensore) ora valgono 0 = mancante.
- **`mano_betas`:** aggiunta la forma della mano del soggetto. Serve per ricavare la mesh MANO di riferimento e quindi MPVPE, RRV e PAV.
- **Notebook:** celle di prova sostituite da una descrizione delle annotazioni.

Lo **split non è cambiato** (80/10/10 per sequenza, stesso seed).

## Struttura

| File | Contenuto |
|---|---|
| `Progetto_AML.ipynb` | esecuzione e grafici |
| `dexycb/download.py` | download |
| `dexycb/dataset.py` | dataset, oggetto attivo, split |
| `dexycb/contact.py` | distanze mano-oggetto |
| `dexycb/augment.py` | augmentation |
| `dexycb/viz.py` | grafici e statistiche |
| `tests/` | test su dati finti (`python -m pytest`) |

## Cosa è stato verificato

- 19 test automatici superati.
- Codice del notebook eseguito su dati DexYCB veri, ma solo **3 sequenze su 100**, in locale e non su Colab.
- Con le calibrazioni vere, i joint 3D proiettati coincidono con i joint 2D annotati.
- Download di `calibration` e `models` provato; quello del soggetto 01 (12 GB) no.

## Limiti e cose da sapere per la Parte 2

- **La soglia di 5 mm** è stata controllata su 22 sequenze su 100. Resta una stima: un dito a meno di 5 mm risulta a contatto anche se non tocca ancora.
- **`mano_pose` non è in axis-angle:** dopo i primi 3 valori ci sono 45 coefficienti PCA, da convertire prima di confrontarli con HaMeR.
- **Mani sinistre:** nel dataset ci sono. HaMeR lavora su mani destre e per le sinistre specchia l'immagine; il lato è in `meta["mano_side"]`.
- **Mesh della mano:** non ancora visualizzata, perché i file MANO richiedono la registrazione su https://mano.is.tue.mpg.de. Serviranno comunque per HaMeR.
- **Un solo soggetto:** i dati sono tutti del soggetto 01, quindi il test non misura la generalizzazione ad altre persone. Da dire nel report.

## Correzione alla mia analisi precedente

Avevo scritto che le mesh hanno pochi vertici e che servivano punti campionati sulla superficie. **Era sbagliato:** ne hanno circa 7.800 e la differenza è di circa 1 mm, quindi il calcolo sui vertici è rimasto.
