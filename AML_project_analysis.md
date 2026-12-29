# Progetto AML — stato

La Parte 1 è descritta in [RECAP_CORREZIONI.md](RECAP_CORREZIONI.md).

| Parte | Contenuto | Stato |
|---|---|---|
| 1 | Ispezione dati, oggetto attivo, augmentation | fatta (manca la mesh MANO) |
| 2 | HaMeR su DexYCB: preaddestrato e addestrato. MPVPE, RRV, PAV, AUCV, MPJPE, RRJ, PAJ, AUCJ | in corso: HaMeR preaddestrato si carica (`hamer_setup.py`); preprocessing e metriche in `hamer_eval.py` e `dexycb/metrics.py`; mancano i risultati e il training |
| 3 | Modello HOI: ViT di HaMeR congelato + teste MANO, joint e oggetto, loss multi-task. Anche ADD e PD; superare la baseline | da fare |
| Estensione | Una tra contatto, multi-view e knowledge distillation (o una proposta, da approvare) | da scegliere |
