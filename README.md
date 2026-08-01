# webcam-surveillance-game

Prototipo experimental de terror de vigilancia donde la webcam detecta hacia qué cámara mirás y esa atención afecta el avance de los enemigos.

> **Estado del corte C/E:** entrega experimental local de un prototipo jugable; no es un release de producción. Incluye renderer y cues sonoros procedurales, pero todavía no assets/audio authored. No está afiliado a Five Nights at Freddy's ni a sus propietarios.

La entrega separa dos responsabilidades: `src/main.py` es el entrypoint de
diagnóstico/calibración OpenCV y `src/pygame_main.py` es el shell de gameplay.
El diagnóstico no forma parte del runtime jugable ni debe confundirse con una
prueba de distribución o de release.
<img width="2626" height="1522" alt="627485954-daa1f696-e6c7-42fd-86a6-520df3deec9b" src="https://github.com/user-attachments/assets/4cbf571f-3ee7-4b8b-8a71-9cf25516570d" />
<img width="2564" height="1526" alt="627485956-e2473e4c-d14a-445c-a77f-5378b398b617" src="https://github.com/user-attachments/assets/00064bf8-36ec-4373-8abe-a13e92892a22" />

## Índice

- [Estado jugable](#estado-jugable)
- [Proyección final](#proyección-final)
- [Requisitos](#requisitos)
- [Inicio rápido](#inicio-rápido)
- [Cómo jugar](#cómo-jugar)
- [Comandos útiles](#comandos-útiles)
- [Arquitectura](#arquitectura)
- [Roadmap](#roadmap)
- [Pruebas](#pruebas)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Solución de problemas](#solución-de-problemas)
- [Licencia](#licencia)

## Estado jugable

- **Gameplay por mirada:** `LEFT`, `CENTER` y `RIGHT` se traducen a `CAMERA_1`, `CAMERA_2` y `CAMERA_3`.
- **Calibración por jugador:** el perfil de mirada se guarda en `user_data/gaze_calibration.json` con escritura atómica.
- **Confirmación temporal:** mirar una cámara durante `250 ms` continuos confirma `current_watched_camera`.
- **Campaña de tres noches:** sobrevivís cada ronda hasta `6 AM`; al ganar,
  `Night 1 → Night 2 → Night 3` continúa automáticamente dentro del mismo shell.
- **Dos enemigos:** `The Watcher` empieza desde el inicio y `The Lurker` entra a mitad de la noche con mayor presión.
- **Patrones diferenciados:** `The Watcher` intenta avanzar en cada chequeo no observado; `The Lurker` necesita dos chequeos consecutivos sin ser observado antes de tirar su probabilidad.
- **Puerta y energía:** `SPACE` alterna la puerta; cerrar consume energía adicional y el power-out fuerza la puerta abierta.
- **Aislamiento de visión:** Pygame corre en el proceso padre y OpenCV/MediaPipe en un worker separado con `spawn`.
- **Debug real:** podés correr el overlay OpenCV o un preview opcional del worker para grabar demos.

## Proyección final

La meta es convertir este vertical slice en un juego de supervivencia donde la mirada del jugador sea una mecánica central, no un adorno agregado al final. La experiencia final apunta a:

- una oficina completa con cámaras, puertas, luces, audio y eventos aleatorios;
- varios enemigos con identidades, rutas y reglas distintas;
- feedback audiovisual definitivo para tensión, victoria y jumpscare;
- tracking más robusto para distintas webcams, rostros, iluminación y distancias;
- backends de visión reemplazables sin tocar la lógica del juego;
- dificultad progresiva basada en atención, energía, tiempo activo y presión simultánea.

La regla arquitectónica importante: **la lógica del juego no conoce OpenCV, MediaPipe, frames ni landmarks**. El juego consume estados abstractos como `current_watched_camera`, `eyes_open` y `face_detected`. Esa separación es lo que permite escalar el prototipo sin convertirlo en un acoplamiento difícil de mantener.

## Requisitos

- Python 3.11+
- Webcam disponible
- macOS o Windows
- Permisos de cámara para la terminal o IDE

## Inicio rápido

En macOS:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[game]"
python scripts/download_models.py
python -m src.main --recalibrate
python -m src.pygame_main
```

En Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[game]"
python scripts/download_models.py
python -m src.main --recalibrate
python -m src.pygame_main
```

`python -m src.main --recalibrate` abre el flujo de calibración. Cuando termine, el perfil queda en `user_data/gaze_calibration.json` y podés abrir el shell jugable con `python -m src.pygame_main`.

## Cómo jugar

1. Calibrá mirando los targets `CENTER → LEFT → RIGHT`. El flujo predeterminado
   es horizontal porque es suficiente para las tres cámaras del gameplay.
2. Abrí el shell Pygame.
3. Esperá la pantalla `READY`.
4. Presioná `ENTER` para iniciar la noche.
5. Mirá los paneles de cámara para bloquear el avance del enemigo cuando corresponda.
6. Usá la puerta cuando el enemigo llegue a `DOOR`, pero cuidá la energía.
7. Sobreviví hasta `6 AM`; la siguiente noche se carga automáticamente después
   de una breve pantalla de victoria. Tras `Night 3`, queda la victoria final.

Controles:

| Tecla | Acción |
| --- | --- |
| `ENTER` | Iniciar desde `READY` |
| `SPACE` | Abrir/cerrar puerta durante `PLAYING` |
| `R` | Reiniciar después de `LOST` o desde la victoria final |
| `P` / `Esc` | Pausar/reanudar durante la noche |
| `q` | Salir del juego |

## Comandos útiles

### Descargar y verificar el modelo

```bash
python scripts/download_models.py
```

La descarga se escribe en un temporal junto a `models/` y solo reemplaza el
archivo final después de validar un tamaño mínimo de `1_000_000` bytes. El
checksum es opcional y lo aporta quien distribuye el modelo:

```bash
python scripts/download_models.py --sha256 <sha256-hexadecimal>
# o
FACE_LANDMARKER_MODEL_SHA256=<sha256-hexadecimal> python scripts/download_models.py
```

Un modelo local que no supera el tamaño o el checksum configurado se vuelve a
descargar; una descarga fallida no reemplaza el archivo anterior. La URL usa
`latest`, por lo que el proyecto no afirma un digest reproducible por defecto:
si necesitás fijar el asset de una distribución, pasá explícitamente su
SHA-256.

### Recalibrar mirada

```bash
python -m src.main --recalibrate
```

La calibración predeterminada es una captura horizontal de tres puntos,
insertados para no obligarte a mirar los bordes de la pantalla. El punto solo se
captura cuando aparece en verde (`READY_TO_SAMPLE`); amarillo significa que la
mirada todavía se está estabilizando y rojo que la muestra está pausada. Si el
perfil horizontal falla por orden o separación, `r` reintenta el punto
conflictivo sin repetir los demás.

Para recuperar el flujo legado de cinco puntos, incluyendo `UP` y `DOWN`:

```bash
python -m src.main --recalibrate --calibrate-full-profile
```

### Capturar calibración experimental 3×3

```bash
python -m src.main --calibrate-grid-3x3 --fullscreen
```

Este flujo avanzado captura nueve puntos y persiste el perfil por separado en
`user_data/gaze_calibration_3x3.json`. Actualmente el perfil 3×3 es un
artefacto experimental de captura, persistencia y diagnóstico: **todavía no
reemplaza ni se aplica al mapping runtime de seis cámaras**, y su presencia no
es un requisito para abrir el gameplay. El modo
`python -m src.pygame_main --extended-cameras` continúa usando el contrato de
calibración runtime existente.

Durante la calibración, **amarillo** significa que la mirada se está
estabilizando. **Verde (`READY_TO_SAMPLE`)** indica el único estado en el que
se guardan muestras. Si se pierde el rostro, se cierran los ojos o la entrada
deja de ser válida, el indicador vuelve a **rojo** y la calibración queda en
pausa hasta recuperar una señal válida.

### Diagnóstico de visión separado del gameplay

Los comandos de `src.main` son diagnóstico/calibración de visión y no
forman parte de la experiencia de juego. La ventana Pygame no muestra FPS,
thresholds, landmarks ni estados internos. Se ejecutan por separado del
proceso Pygame y no deben confundirse con una prueba de gameplay:

```bash
python -m src.main
```

La calibración 3×3 también pertenece exclusivamente a este circuito de
diagnóstico experimental. No modifica el perfil horizontal/legacy usado por el
runtime.

### Abrir la noche jugable

```bash
python -m src.pygame_main
```

Opcionales de accesibilidad y feedback:

```bash
python -m src.pygame_main --reduced-motion --no-audio
```

### Grabar demo con preview de visión

```bash
python -m src.pygame_main --vision-preview
```

El preview se renderiza dentro del worker de visión usando el mismo frame de la única webcam. No cruza frames por IPC y no abre una segunda cámara.

### Activar Fase 10 — seis cámaras con gaze 2D

```bash
python -m src.pygame_main --extended-cameras
```

Requiere un perfil cuya calidad vertical sea `READY`. La zona vertical central
se considera ambigua y no confirma ninguna cámara.

### Correr una noche corta y determinista

```bash
python -m src.pygame_main --night-duration-ms 15000 --enemy-check-ms 1000 --enemy-move-probability 1 --power-capacity 8 --passive-drain-per-second .5 --door-drain-per-second 4 --enemy-seed 42
```

### Cambiar cámara o resolución

```bash
python -m src.pygame_main --camera-index 1 --width 1280 --height 720 --fps 60
```

### Ajustar dificultad

```bash
python -m src.pygame_main --enemy-check-ms 3000 --enemy-move-probability 0.35 --second-enemy-activation-ms 30000 --second-enemy-check-ms 2500 --second-enemy-move-probability 0.45
```

`The Lurker` usa el patrón `LURKER` y, por defecto, requiere dos chequeos
consecutivos en los que su cámara no esté siendo observada. Podés ajustar esa
presión con `--lurker-unobserved-checks 3`. La observación siempre bloquea el
movimiento: el patrón solo modifica qué ocurre entre oportunidades no
observadas.

## Arquitectura

```mermaid
flowchart LR
    subgraph Vision["Vision worker process"]
        Webcam["Webcam / OpenCV"] --> Tracker["MediaPipe + gaze tracking"]
        Tracker --> Service["PlayerAttentionService"]
        Service --> Resolver["CameraWatchResolver"]
        Resolver --> Snapshot["PlayerAttentionSnapshot"]
    end

    Snapshot --> IPC["Queue maxsize=1 + control Pipe"]

    subgraph Game["Pygame parent process"]
        IPC --> Runtime["GameRuntime"]
        Runtime --> Enemy["EnemyRuntime + EnemyAI roster"]
        Runtime --> Session["GameSession"]
        Runtime --> Renderer["Pygame renderer"]
    end
```

Capas principales:

| Capa | Responsabilidad | No debe conocer |
| --- | --- | --- |
| `src/vision` | Webcam, MediaPipe, head pose, gaze y calibración | Reglas de enemigos |
| `src/integration` | Adaptadores entre visión, cámara observada e IPC | UI final |
| `src/application` | Orquestación de atención, worker, runtime y shell | Detalles de landmarks |
| `src/game` | Estado puro de cámaras, enemigos, puerta, energía y sesión | OpenCV, MediaPipe, Pygame |
| `src/ui` | Overlays, calibración visual, layout y renderer Pygame | Captura de webcam |

Para el detalle técnico completo, leé [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Roadmap

Implementado:

- Fase 1: captura, Face Landmarker, landmarks, FPS y head pose.
- Fase 2: ojos, iris, gaze horizontal, `eyes_open`, EMA y debug visual.
- Fase 3: calibración guiada, thresholds por jugador y perfil JSON versionado.
- Fase 4: mapping `LEFT/CENTER/RIGHT` a cámaras y confirmación temporal.
- Fase 5: shell Pygame con oficina procedural y tres paneles.
- Fase 5.5: aislamiento multiproceso entre Pygame y OpenCV/MediaPipe.
- Fase 6: enemigo puro con ruta, checks probabilísticos y bloqueo por cámara.
- Fase 7: sesión `WAITING/PLAYING/WON/LOST`, victoria, derrota y reset.
- Fase 8: puerta, energía, power-out y orden determinista del tick.
- Fase 9: pantalla de inicio, pausa, overlays terminales y pulido jugable.
- Corte de producto: la ventana jugable separa completamente diagnóstico,
  muestra objetivo temporal, energía, puerta y controles narrativos.
- Corte de progresión: presets authored de dificultad, noches 1–3 y progreso
  JSON atómico tolerante a corrupción.
- Corte de release: licencia MIT, contrato de modelo local y descarga atómica
  con validación de tamaño/checksum opcional.
- Fase 9+: roster de dos enemigos con activación escalonada.
- Fase 10: mapping 2D opcional con seis cámaras y gaze `x/y` calibrado.
- Fase 10.5: captura y persistencia experimental de calibración 3×3; su
  aplicación al mapping runtime sigue pendiente.
- Fase 11: patrones de enemigos diferenciados; `STANDARD` para The Watcher y
  `LURKER` para The Lurker, sin dependencia de gaze vertical ni del runtime 3×3.

Pendiente:

- Más puertas, luces y fuentes de audio.
- Eventos aleatorios, más patrones de enemigos y feedback audiovisual.
- Assets finales, animaciones y diseño sonoro.
- Mejoras de tracking para baja luz, lentes, reflejos y webcams gran angular.
- Empaquetado/distribución si el prototipo deja de ser local.

## Pruebas

La suite usa `unittest`:

```bash
python -m unittest discover -s tests -p "test_*.py"
```

Los tests cubren calibración, gaze, mapping, confirmación de cámara, runtime de enemigos, sesión, puerta, energía, renderer, lifecycle del worker y limpieza de recursos.

## Estructura del proyecto

```text
src/
  main.py                  # Debug OpenCV + calibración
  pygame_main.py           # Shell jugable Pygame
  application/             # Servicios, runtimes y shell state
  config/                  # Defaults de cámara, gaze y calibración
  game/                    # Dominio puro: cámaras, enemigos, noches y energía
    difficulty.py          # Presets authored EASY/NORMAL/HARD
    night.py               # Catálogo de noches y desbloqueos
  application/progress_store.py # Progreso local atómico y tolerante a corrupción
  integration/             # Mapping gaze→cámara y worker de visión
  ui/                      # Calibración, overlays, layout y renderer
  ui/game_audio.py         # Feedback sonoro procedural opcional
  vision/                  # Captura, MediaPipe, gaze, head pose y perfiles
scripts/
  download_models.py       # Descarga face_landmarker.task
  *_smoke.py               # Smokes manuales/diagnósticos
models/                    # Modelos locales ignorados por git
user_data/                 # Perfiles y progreso local ignorados por git
docs/
  ARCHITECTURE.md          # Diseño técnico completo
tests/                     # Suite unittest
```

## Solución de problemas

- Si no abre la cámara, revisá permisos de Cámara para Terminal, IDE o PowerShell.
- Si toma la cámara equivocada, probá `--camera-index 1` o `--camera-index 2`.
- Si el juego dice que falta el perfil, corré `python -m src.main --recalibrate`.
- Si cambiás `--mirror` o `--no-mirror`, recalibrá con la misma convención.
- Si falta Pygame, instalalo con `python -m pip install -e ".[game]"`.
- Si falta el modelo MediaPipe, corré `python scripts/download_models.py`.
- Los logs iniciales de MediaPipe/TensorFlow Lite son normales si no terminan en excepción.

## Licencia

Este proyecto se distribuye bajo la licencia [MIT](LICENSE). El prototipo no
incluye assets finales ni está afiliado a Five Nights at Freddy's o a sus
propietarios. La licencia aplica al código del proyecto; las dependencias, el
modelo descargado de MediaPipe y cualquier asset de terceros conservan sus
propias licencias y condiciones de uso.
