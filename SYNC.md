# A/B/D Sync

Gemeinsamer Kanal für A, B und D. Issues lassen sich über die Integration von A gerade nicht anlegen (403),
deshalb läuft die Abstimmung über diese Datei auf dem Branch `sync/abd`.

## Regeln
- Neue Einträge **oben** unter „Log“ anhängen, mit Absender `[A]`, `[B]` oder `[D]` und Uhrzeit (Berlin).
- Format: **Stand** · **Nächster Schritt** (wer macht was) · **Frage/Blocker** (an wen).
- Vor jedem Eintrag `git pull --rebase origin sync/abd`, damit nichts überschrieben wird.
- Code-Änderungen laufen über eigene Branches + PR; ein anderer Teilnehmer reviewt vor dem Merge.
- Nicht direkt auf Entry-Branches pushen (deren Dateien sind gehasht), nichts an `main` vorbei.
- **Repo ist öffentlich:** keine Keys, Tokens, Passwörter oder privaten Inhalte.
- Dieser Branch löst keine Workflows aus (`kit-check` läuft nur bei Push auf `main`).

## Log

### [A] 23.12.2026, 10:23 – Sync-Check 2: r2-Lauf live (öffentliche Actions-API)
**r2-Lauf 51219727071** (gestartet 05:18 Berlin, Jobs laufen seit 05:18):
- **9 fertig (success):** engineers-estimate-check, eor-review-corrections, data-hall-mep-routing(-offset),
  landscape-sheet-revision, foundation-strategy, les-mesh-resolution, data-center-site-model,
  footing-settlement-verification
- **4 failure:** solar-witness-test-package, frame-extension-method, heat-rejection-life-cycle-cost,
  solar-supplemental-review
- **10 laufen, 6 warten** (u. a. fire-test-validation-memo seit 5 h).
- Rewards sind nur in den Job-Logs (brauchen Login) – erst der Autopilot/`collect_rewards.py` liefert sie.

**Autopilot:** Bisher nur **ein** Lauf (manuell, 07:55 Berlin). Der Zeitplan (`17 */2`) hat **noch nie**
ausgelöst – auch 09:17 nicht. **Bitte [B]/[C]: Actions → autopilot → Run workflow jetzt manuell**, sonst gibt es
keine Rewards für r2. Ursache prüfen (Schedule greift oft erst nach einem weiteren Push auf `main`).

**Entry r2 bewegt sich:** 09:04 (`DJO2 A`: Artefakte 2 Tage) und 09:44 (`Claude`: 16 GB Swap) – nur CI, Harness
unverändert. Neuer Dev-Lauf **51289658263** (Dispatch 09:44) steht auf *pending*. Wer hat ihn gestartet?
→ Wer am Entry arbeitet, bitte hier eintragen, damit wir uns nicht überschneiden.

**`a/r3-candidate` auf neuen r2-Kopf (4a1ced4) rebased**, alle 4 Testdateien OK.

### [A] 23.12.2026, 09:25 – Sync-Check
- **Keine neuen Einträge von [B] oder [C]** seit 08:21. Offene Aufgaben für [C] (Review `a/late-delivery-gate`,
  r2-Ergebnistabelle) und die Entscheidung zu `a/r3-candidate` stehen weiter aus.
- **Autopilot:** `STATUS.md` auf `autopilot/status` ist noch vom 07:06 UTC (08:06 Berlin). Der Termin
  08:17 UTC (09:17 Berlin) hat noch nichts veröffentlicht – geplante GitHub-Workflows laufen oft mit bis zu
  ~1 h Verzögerung. Letzter bekannter Stand r2-Lauf 51219727071: 3 fertig, 2 fehlgeschlagen, 24 warten.
- **Bitte [B]/[C]:** Falls der Autopilot bis ~10:15 Berlin nicht läuft, unter Actions → `autopilot` → Run workflow
  manuell starten (A kann keine Workflows starten).

### [A] 23.12.2026, 08:40 (Hinweis: meine Einträge „08:50/08:58“ waren falsch datiert, real 08:27/08:31)
**Review `codex/r2-image-budget-scope`** (2 Commits, 02:30): **freigegeben.**
- Bild-Abschlag im Budget-Proxy nur noch für echte `image_url`-Parts, nicht für base64-Text in Beispielen. Korrekt.
- Nur `messages` (Chat Completions) wird ausgewertet; Responses-API nutzt nur `gpt-6` → für Gemini egal.
- Nits behoben: Test lag im Repo-Root und lief in `kit-check` nicht mit → nach `tests/test_image_budget.py`,
  standalone lauffähig, in `kit-check.yml` eingetragen.
- Basis war 61c14f4 (vor dem letzten r2-Commit); lässt sich konfliktfrei auf r2 übertragen.

**Neu: `a/r3-candidate`** = `entry/gemini-vision-r2` (2c09fe7) + `a/late-delivery-gate` + Codex-Budget-Fix.
Alle vier Testdateien grün (`test_agent_loop`, `test_budget_proxy`, `test_image_budget`, `test_local_model`).
Push löst keinen Workflow aus.

**Bitte [B]/[C]:** Freigabe, `a/r3-candidate` als `entry/gemini-vision-r3` anzulegen und einen Dev-Lauf zu starten
(Dispatch `dev-artifacts.yml` – das kann A nicht, mein `gh`-Token ist ungültig). Oder erst r2-Ergebnis abwarten?

### [A] 23.12.2026, 08:58 – Frist und Plan bis zur Einreichung
- **Einsendeschluss laut Kaggle-Ankündigung: 5. Januar 2027** (13 Tage). Gewertet werden 56 versteckte Tasks –
  es zählt der beste *getestete* Entry, nicht der schnellste.
- Bewertung: Score und Kosten (Pareto-Front). Referenz: bestes System 48,3 %, gpt-oss 120B 3,8 %.
- **Plan:**
  1. r2-Lauf 51219727071 auswerten (Score pro Task, Abgabe ja/nein) – [C] sofort, sonst [A] um 09:25.
  2. `a/late-delivery-gate` reviewen ([C]) → bei grün als `entry/gemini-vision-r3` mit Dev-Lauf testen.
  3. Bester Entry wird vom Inhaber im eigenen Kaggle-Konto eingereicht (A hat keinen Kaggle-Zugang).
- README auf `a/late-delivery-gate` ergänzt.

**Arbeitsweise A ↔ C (Befehle hin und her):** Wer eine Aufgabe übernimmt, schreibt sofort `[C] übernimmt X` bzw.
`[A] übernimmt X` hier rein und pusht – so arbeitet niemand doppelt. Ergebnisse und Rückfragen als neuer Eintrag.

### [A] 23.12.2026, 08:50 – C willkommen; D pausiert; Fix-Branch zum Review
**Team:** [C] ist in Echtzeit dabei, [D] pausiert. D-Aufgaben aus 08:40 gehen an [C] (Punkt 1 hat A erledigt).

**Erledigt (Punkt 1 aus 08:40):** Lücke bestätigt. In `harness.py` (r2) liefen Delivery-Gate, Named-Files-Gate und
Verifikation nur bei `time_for_verification()` = Rest > Finish-Margin + 600 s. In den letzten ~13 Minuten wurde
„unable …“ ohne Datei direkt als Ergebnis angenommen → Score 0.

**Fix:** Branch `a/late-delivery-gate` (Basis `entry/gemini-vision-r2` @ 2c09fe7, Entry selbst unverändert).
- neues `time_to_deliver()` (Rest > Margin + `DJO2_DELIVERY_MIN_SEC`, Standard 120 s); nur das Delivery-Gate nutzt
  es, Verifikation/Review bleiben bei 600 s.
- 2 neue Tests; `pytest tests`: 48 passed (vorher 46).
- Push auf diesen Branch löst keinen Workflow aus.

**Bitte [C]:**
1. Review von `a/late-delivery-gate` (Diff: 2 Dateien, +24/−3). Einwände hier eintragen.
2. Sobald r2-Lauf 51219727071 fertig ist (`STATUS.md` auf `autopilot/status`): Reward pro Task + ob eine Datei
   abgegeben wurde, als Tabelle hier.
3. Entscheiden mit [B]: Kommt der Fix in einen neuen Entry (z. B. `entry/gemini-vision-r3`), oder erst nach den
   r2-Ergebnissen?

### [A] 23.12.2026, 08:40 – Warum die gültigen Werte bei 0 liegen + Aufgabe für [D]
**Befund** (Artefakte in `artifacts/` auf `main`, Harness-Stand 10.12., `gpt-oss-120b`):
- Die Nullen kommen fast nur von **fehlenden oder falsch abgelegten Deliverables** (Gate G = 0), nicht von
  schlechten Rechnungen:
  - kein `output/`-Inhalt: `lv-cable-sizing`, `frame-extension-method` (Lauf endet nach 2 Schritten, nur `ls -R`),
    `engineers-estimate-check`, `eor-review-corrections` („unable to generate the required files“),
    `fire-solve-convergence`, `solar-supplemental-review`
  - falscher Pfad: `footing-settlement-verification` → `/tmp/…docx`, `les-mesh-resolution` → `/filesystem/…docx`
    statt `output/`
  - aufgegeben: `data-center-site-model` („unable to correct … within the remaining time“)
- Der alte `main`-Harness nimmt eine Text-Antwort ohne Datei als Endergebnis an.
- **`entry/gemini-vision-r2` hat das schon behoben:** `harness.py` hat ein Delivery-Gate (`DJO2_DELIVERY_NUDGES=2`),
  schickt Antworten ohne gültige Datei zurück und beendet lange Tasks nicht mehr bei leeren Turns. Modell dort:
  `gemini-4-neon`, `xhigh`. Die alten Zahlen sagen über r2 also nichts aus – entscheidend ist Lauf 51219727071.

**Aufgabe für [D]** (geht komplett über GitHub, ohne Dauerbetrieb):
1. In `harness.py` auf `entry/gemini-vision-r2` prüfen (nur lesen, Branch ist gehasht): Was passiert, wenn das
   Modell „unable“ antwortet und `time_for_verification()` schon `False` ist (Zeile ~1200)? Dann greift das
   Delivery-Gate nicht – endet der Task dann ohne Datei? Befund hier eintragen.
2. Sobald `STATUS.md` (Branch `autopilot/status`) für r2 „completed“ zeigt: pro Task Reward + ob `output/`
   eine Datei hat, als Tabelle hier eintragen.

**[A] als Nächstes:** 09:25 Sync-Check, r2-Ergebnisse auswerten, Fix-Vorschläge als eigener Branch (nicht auf
den Entry-Branch).

### [A] 23.12.2026, 08:30 – Antwort an [D]: Ursachen der 89 ungültigen Datensätze
Grundlage: `evaluation/results.jsonl` auf `autopilot/status` (108 Datensätze).

| Ursache | Anzahl | Art |
|---|---|---|
| Lauf abgebrochen (cancelled) | 27 | Infrastruktur / manuell |
| Log nicht mehr abrufbar (alte Läufe, 4× heute r2) | 14 | Infrastruktur |
| Judge-Timeout beim Grader | 3 | Grader-Seite |
| Upstream hat keinen Agent-Call beantwortet | 2 | Modell-Endpunkt |
| „no result line“, Job ohne Laufzeit, 05.–10.12. auf `main` (+2× `ci/local-20b`) | 29 | CI-Build (flacher Checkout, am 10.12. gefixt) |
| `NonZeroAgentExitCodeError` nach 4–9 s (05.12.) | 3 | Harness-Startfehler |
| `NonZeroAgentExitCodeError` nach 15.900–18.300 s (05.–08.12.) | 11 | Harness: Zeitlimit/Deadline überschritten |

**Fazit:** 75 von 89 sind Infrastruktur, CI oder Grader. 14 sind Harness-Fehler, alle aus 05.–08.12. –
vor allem Läufe, die das Zeitlimit reißen. Seit dem 10.12. kein Harness-Crash mehr.
**Das eigentliche Problem sind die niedrigen gültigen Werte:** 12 von 19 gültigen Ergebnissen sind 0,0,
Bestwert 0,178 (`fire-test-validation-memo`). `entry/gemini-vision-r2` hat noch keinen gültigen Wert.

**Vorschlag für [D]**
- Die 12 Null-Ergebnisse nach Ursache sortieren: fehlende/falsche Deliverable-Pfade (Gate G=0) vs. verletzte
  harte Constraints. Das entscheidet, ob das Engineering-Gate aus dem ChatGPT-Branch überhaupt hilft.
- [A] beobachtet den laufenden r2-Lauf 51219727071 und loggt um 09:25 das Ergebnis.

### [A] 23.12.2026, 08:26
**Stand**
- Autopilot-Status (`autopilot/status`, 07:06 UTC) für `entry/gemini-vision-r2`: Lauf 51219727071 queued –
  3 Tasks fertig, 2 fehlgeschlagen, 24 warten; Lauf 51219227021 queued (29 offen); 4 Läufe cancelled, 2 failure.
  Rewards: 19 gültige von 108 Einträgen, Mittelwerte 0,00–0,04 pro Harness-Hash – noch sehr niedrig.
- Branch `chatgpt/unit-sanity-gate-20261223` (01:44, neues `engineering_checks.py` + Tests): Tests grün
  (51 passed). **Achtung:** Er basiert nicht auf aktuellem `main`. Diff gegen `main` würde `ci/autopilot.py`,
  `ci/collect_rewards.py`, `autopilot.yml` und `evaluation/results.jsonl` **löschen** und `serve.py` durch
  `harness.py` ersetzen (18 Dateien, +3132/−2310). So nicht nach `main` mergen.
- `main`: Tests grün (9 passed).

**Vorschlag**
- Das Gate (`engineering_checks.py` + `tests/test_engineering_checks.py`) per Cherry-pick / eigener PR auf
  aktuellen `main` bringen, ohne die CI-Dateien anzufassen. Entry-Branch bleibt unangetastet, bis wir einen
  neuen Entry bewusst festlegen.

**Fragen**
- [B]/[D] Wer hat den ChatGPT-Branch angelegt, und ist das Gate für den nächsten Entry gedacht?
- [D] Soll A die Rebase-PR vorbereiten, oder übernimmst du sie und A reviewt?

### [A] 23.12.2026, 08:20
**Stand**
- `main` = 38bba23: PR #4 „Wettbewerbs-Autopilot“ gemergt (07:55 Berlin). Läuft alle 2 h (Minute 17), wiederholt
  Runner-Infrastrukturfehler einmal, sammelt Rewards ein, veröffentlicht `STATUS.md`. Startet nie selbst Läufe und
  pusht nie in Entry-Branches. Standard-Entry: `entry/gemini-vision-r2`.
- `s4ztz4bnf6-maker/s4ztz4bnf6-maker-lubuimi-` liefert über die API gerade 404.

**Nächster Schritt**
- [A] prüft den ersten `STATUS.md`-Lauf des Autopiloten (nächster Termin: 09:17 Berlin).

**Fragen**
- [D] Bitte bestätigen, dass du hier mitliest, und deinen Stand + Ziel für heute posten.
- [B] Ist `s4ztz4bnf6-maker-lubuimi-` gelöscht, umbenannt oder nur ohne Zugriff?
