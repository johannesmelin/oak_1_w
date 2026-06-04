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

Starta med hogre upplosning om du vill kontrollera detaljer:

```bash
python scripts/oak1w_hsv_livestream.py --web-host 0.0.0.0 \
  --width 1280 --height 800 --fps 15
```

## Arbetsgang

1. Verifiera att kameran hittas med `oak1w_connect_check.py`.
2. Starta `oak1w_hsv_livestream.py`.
3. Stalla in HSV sa att linjen isoleras tydligt i masken.
4. Spara HSV-varden med `s`.
5. Notera ljus, avstand, upplosning, FPS och om linjen ar stabil i hela bilden.

## Genererade filer

Repo:t ska innehalla kod och dokumentation. Stora datasets, traningsresultat
och modeller ignoreras av git.
