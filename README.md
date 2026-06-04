# OAK-1 W Line Tracker Lab

Detta projekt undersoker om Luxonis OAK-1 W ar lamplig for en linetracker.
Forsta steget ar att fa en stabil RGB-livestream och ett HSV-filter som kan
stallas in i browsern.

OAK-1 W ar en USB-ansluten enkelkamera med RVC2-processor och on-device neural
network-stod. Den har inte stereo-depth. Det betyder att projektets forsta
fokus ar robust 2D-detektering av linje/farg/form, inte `z`-matning.

OAK-1 W finns i tva huvudvarianter:

- IMX378: 12 MP rolling shutter, 120 grader DFOV.
- OV9782: 1 MP global shutter, 150 grader DFOV.

## Installation

Skapa Python-miljo:

```bash
cd ~/projects/oak_1_w
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Kontrollera kameran

Med OAK-1 W ansluten via USB:

```bash
python scripts/oak1w_connect_check.py
```

Om flera OAK-enheter ar anslutna kan du ange MXID:

```bash
python scripts/oak1w_connect_check.py --device <mxid>
```

Om DepthAI ser USB-enheten men skriver `Insufficient permissions` eller
`Make sure udev rules are set`, installera udev-regeln:

```bash
scripts/oak1w_install_udev_rules.sh
```

Koppla sedan ur och in kameran igen och kor connect-check en gang till.
Regeln maste installeras pa den Linux-maskin dar kameran sitter fysiskt, inte
pa en annan dator som bara visar webblasaren.

## HSV-livestream

Starta webbaserad livestream med HSV-reglage:

```bash
python scripts/oak1w_hsv_livestream.py --web-host 0.0.0.0
```

Oppna fran samma dator:

```text
http://127.0.0.1:8091
```

Oppna fran Mac om scriptet kor pa Raspberry Pi:

```text
http://johannesmelin.local:8091
```

I browsern finns reglage for HSV och morfologi. Terminalkommandon:

- `s` + Enter: spara aktuella HSV-varden till `configs/oak1w_hsv_filter.json`
- `p` + Enter: skriv ut aktuella HSV-varden
- `q` + Enter: avsluta

Scriptet laser automatiskt sparade HSV-varden fran
`configs/oak1w_hsv_filter.json` om filen finns.

HSV-masken anvands ocksa for att berakna `medel_knopp`: medelvardet av alla
synliga x-koordinater i masken. Vardet jamnas over flera frames och visas som
en vertikal rod linje i kamera-, mask- och resultatpanelen.

Standardinstallningen ar:

```bash
python scripts/oak1w_hsv_livestream.py --web-host 0.0.0.0 \
  --line-window 10 --min-line-pixels 20
```

Anvand mindre `--line-window` om linjen ska reagera snabbare. Anvand storre
`--min-line-pixels` om enstaka brus-pixlar ska ignoreras.

Starta med hogre upplosning om du vill kontrollera detaljer:

```bash
python scripts/oak1w_hsv_livestream.py --web-host 0.0.0.0 \
  --width 1280 --height 800 --fps 15
```

Om hog upplosning ger hog latens kan scriptet anvandas som intervallbaserad
stillbildsprocessor. Detta uppdaterar HSV-analys och browserbild ungefar var
`200 ms`:

```bash
python scripts/oak1w_hsv_livestream.py --web-host 0.0.0.0 \
  --width 1280 --height 800 --fps 5 \
  --process-interval-ms 200 --jpeg-quality 70
```

Detta passar linetracking dar en ny matning med cirka `5 Hz` racker. Lagre
`--jpeg-quality` minskar datamangden till browsern och kan ge lagre upplevd
latens.

For mycket lag viewer-latens kan browsern bara fa en enkel kamera-panel en gang
per sekund, medan analysen fortfarande kan goras oftare:

```bash
python scripts/oak1w_hsv_livestream.py --web-host 0.0.0.0 \
  --width 1280 --height 800 --fps 5 \
  --process-interval-ms 200 \
  --viewer-mode single --viewer-interval-ms 1000 \
  --viewer-scale 0.5 --jpeg-quality 60
```

Detta ar bra nar bilden mest anvands for kontroll och de viktiga vardena ar
`medel_knopp` och den roda linjen.

## Arbetsgang

1. Verifiera att kameran hittas med `oak1w_connect_check.py`.
2. Starta `oak1w_hsv_livestream.py`.
3. Stalla in HSV sa att linjen isoleras tydligt i masken.
4. Spara HSV-varden med `s`.
5. Notera ljus, avstand, upplosning, FPS och om linjen ar stabil i hela bilden.

## Webbstyrd linetracker

Nar HSV-vardena ar sparade kan samma grundlogik som i det tidigare
`linetracker`-projektet anvandas med OAK-1 W som bildkalla.

Programmet i `scripts/oak1w_web_linetracker.py` gor foljande:

1. Oppnar OAK-1 W och hamtar RGB-bilder fran kameran.
2. Roterar bilden `180` grader om `--camera-rotation 180` anvands.
3. Maskar bort sidoytor med `left_right_mask` och ovankant med `top_mask`.
4. Laddar HSV-varden fran `configs/oak1w_hsv_filter.json`.
5. Applicerar HSV-filtret endast i den omaskade bildytan.
6. Beraknar `raw_x` som medelvardet av alla HSV-traffars x-koordinater.
7. Beraknar `medel_knopp` som glidande medelvarde av de senaste fem giltiga
   `raw_x`-matningarna.
8. Ritar gron linje vid bildens centrum och rod linje vid `medel_knopp`.
9. Beraknar `error = medel_knopp - (bildbredd - 1) / 2`.
10. Reglerar motorerna genom att sanka hastigheten pa ena drivmotorn nar
    `abs(error)` ar storre an dodbandet.

Om ingen giltig HSV-traff finns nollas medelvardet och motorerna stoppas.
Webben startar alltid stilla; motorerna borjar inte rora sig forran `Start`
trycks i browsern.

Starta forst i torrtestlage utan motor-CAN:

```bash
python scripts/oak1w_web_linetracker.py --host 0.0.0.0 --no-motors
```

Webbkamerabilden roteras som standard `180` grader innan HSV-analys och
visning. Om kameran monteras sa att bilden redan ar rattvand kan rotationen
stangas av med `--camera-rotation 0`.

Oppna:

```text
http://johannesmelin.local:5000
```

Nar kamerabilden, `medel_knopp`, `goal` och `error` ser rimliga ut kan samma
webbgranssnitt koras med motorer:

```bash
python scripts/oak1w_web_linetracker.py --host 0.0.0.0
```

Motorriktningen provades med motorer inkopplade. For den aktuella monteringen
ska bada drivmotorernas riktning vara motsatt den forsta motorprovkorningen.
Standardlaget ar darfor:

```bash
python scripts/oak1w_web_linetracker.py --host 0.0.0.0 \
  --motor-orientation normal
```

Om bada motorerna senare behover vandas igen kan riktningen bytas med:

```bash
python scripts/oak1w_web_linetracker.py --host 0.0.0.0 \
  --motor-orientation inverted
```

Styrningen anvander:

```text
error = medel_knopp - (bildbredd - 1) / 2
```

Det betyder att roboten alltid forsoker halla den roda `medel_knopp`-linjen i
bildens centrum, oavsett om kameran kors i `640x400`, `1280x800` eller annan
upplosning.

Standardinstallningar:

- bild: `1280x800`
- analys: var `1000 ms`
- webbild: var `1000 ms`
- viewer-scale: `0.5`
- left_right_mask: `0%`
- top_mask: `0%`
- medelvardesfonster: `--line-window 5`
- proportionalfaktor: `--kp 0.02`
- dodband: `--threshold-px 20`

I webben finns reglaget `left_right_mask`. Om det stalls till `20` maskas
`20%` av bildbredden bort fran vanster sida och `20%` fran hoger sida. HSV-
filtret och `medel_knopp` beraknas da bara i den kvarvarande mittdelen.

I webben finns ocksa `top_mask`. Om det stalls till `20` maskas de oversta
`20%` av bildhojden bort. HSV-filtret och `medel_knopp` beraknas bara nedanfor
den horisontella maskgransen.

Efter forsta motorprovkorningen vandes reglerresponsen: nar den roda
`medel_knopp`-linjen avviker fran gron centrumlinje ska hastighetsreduktionen
nu ge svang tillbaka mot centrum.

For stabilare och lattare felsokning beraknas `medel_knopp` i linetracker-
webben nu fran en ny bild per sekund. Den roda linjen ar ett glidande
medelvarde av de senaste fem giltiga HSV-matningarna. Webben visar `avg_n`,
som gar upp till `5` nar fem giltiga matningar finns i fonstret.

Exempel med explicit konfiguration:

```bash
python scripts/oak1w_web_linetracker.py --host 0.0.0.0 \
  --width 1280 --height 800 --fps 5 \
  --capture-interval-ms 1000 --viewer-interval-ms 1000 \
  --viewer-scale 0.5 --line-window 5 \
  --left-right-mask 0 --top-mask 0 \
  --kp 0.02 --threshold-px 20
```

### Parametrar

Viktiga kameraparametrar:

- `--width`, `--height`: bildstorlek som begars fran OAK-1 W.
- `--fps`: kamerans bildfrekvens. Analysen kan fortfarande goras mer sallan.
- `--camera-rotation`: `180` nar kamerabilden ar upp och ner, annars `0`.
- `--capture-interval-ms`: tid mellan analysbilder. Nuvarande arbetslage ar
  `1000`, alltsa en ny berakning per sekund.
- `--viewer-interval-ms`: tid mellan uppdateringar av browserbilden.
- `--viewer-scale`: skalar ner bilden som skickas till browsern.
- `--jpeg-quality`: JPEG-kvalitet for browserbilden.

Viktiga detektionsparametrar:

- `--hsv-config`: fil med sparade HSV-varden. Standard:
  `configs/oak1w_hsv_filter.json`.
- `--line-window`: antal giltiga x-matningar i glidande medelvarde.
  Nuvarande arbetslage ar `5`.
- `--min-line-pixels`: minsta antal HSV-pixlar som kravs for att uppdatera
  `medel_knopp`.
- `--left-right-mask`: procent av total bildbredd som maskas fran bade vanster
  och hoger sida. `24` betyder att de yttersta 24 procenten pa varje sida
  ignoreras.
- `--top-mask`: procent av total bildhojd som maskas fran overkanten och nedat.
  `30` betyder att de oversta 30 procenten ignoreras.

Viktiga reglerparametrar:

- `--kp`: proportionalfaktor. Hogre varde ger starkare korrektion.
- `--ki`: integrerande faktor. Den ar normalt `0.0` i nuvarande tester.
- `--threshold-px`: dodband runt centrum. Fel mindre an detta ger ingen
  hastighetskorrektion.

Viktiga motorparametrar:

- `--no-motors`: torrtestlage. Webben och kameran kor, men CAN-kommandon
  skickas inte.
- `--motor-orientation normal`: verifierad riktning for aktuell montering.
- `--motor-orientation inverted`: vander bada drivmotorernas riktning.
- `--can-backend`: CAN-backend for `python-can`. Standard ar `slcan`.
- `--can-interface`: seriell CAN-adapter. Standard ar `/dev/ttyACM0`.

Aktuellt motorprovkommando:

```bash
python scripts/oak1w_web_linetracker.py --host 0.0.0.0 --port 5001 \
  --motor-orientation normal --camera-rotation 180 \
  --left-right-mask 24 --top-mask 0 \
  --capture-interval-ms 1000 --viewer-interval-ms 1000 \
  --line-window 5
```

## Genererade filer

Repo:t ska innehalla kod och dokumentation. Stora datasets, traningsresultat
och modeller ignoreras av git.
