# webcam-surveillance-game

Prototipo experimental de terror de vigilancia donde la webcam detecta hacia qué cámara mirás y esa atención afecta el avance de los enemigos.

> **Estado:** prototipo jugable experimental. No usa assets finales, no incluye audio definitivo y no está afiliado a Five Nights at Freddy's ni a sus propietarios.
> <img width="2564" height="1526" alt="WhatsApp Image 2026-07-27 at 17 56 14" src="https://github.com/user-attachments/assets/e2473e4c-d14a-445c-a77f-5378b398b617" />
<img width="2626" height="1522" alt="WhatsApp Image 2026-07-27 at 17 56 53" src="https://github.com/user-attachments/assets/daa1f696-e6c7-42fd-86a6-520df3deec9b" />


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
- **Noche jugable:** sobrevivís `60_000 ms` activos o perdés si un enemigo llega a `ATTACK`.
- **Dos enemigos:** `The Watcher` empieza desde el inicio y `The Lurker` entra a mitad de la noche con mayor presión.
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

1. Calibrá mirando los targets `CENTER → LEFT → RIGHT → UP → DOWN`.
2. Abrí el shell Pygame.
3. Esperá la pantalla `READY`.
4. Presioná `ENTER` para iniciar la noche.
5. Mirá los paneles de cámara para bloquear el avance del enemigo cuando corresponda.
6. Usá la puerta cuando el enemigo llegue a `DOOR`, pero cuidá la energía.
7. Sobreviví hasta `6 AM`.

Controles:

| Tecla | Acción |
| --- | --- |
| `ENTER` | Iniciar desde `READY` |
| `SPACE` | Abrir/cerrar puerta durante `PLAYING` |
| `D` | Mostrar/ocultar debug en Pygame |
| `R` | Reiniciar después de `WON` o `LOST` |
| `q` / `Esc` | Salir del juego |

## Comandos útiles

### Recalibrar mirada

```bash
python -m src.main --recalibrate
```

### Abrir debug OpenCV sin usar Pygame

```bash
python -m src.main
```

### Abrir la noche jugable

```bash
python -m src.pygame_main
```

### Grabar demo con preview de visión

```bash
python -m src.pygame_main --vision-preview
```

El preview se renderiza dentro del worker de visión usando el mismo frame de la única webcam. No cruza frames por IPC y no abre una segunda cámara.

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
- Fase 9: pantalla `READY`, overlays terminales y pulido jugable.
- Fase 9+: roster de dos enemigos con activación escalonada.

Pendiente:

- Clasificación vertical real para `UP` y `DOWN`.
- Más cámaras, puertas, luces y fuentes de audio.
- Eventos aleatorios y patrones de enemigos más diferenciados.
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
  game/                    # Dominio puro: cámaras, enemigos, puerta, energía
  integration/             # Mapping gaze→cámara y worker de visión
  ui/                      # Calibración, overlays, layout y renderer
  vision/                  # Captura, MediaPipe, gaze, head pose y perfiles
scripts/
  download_models.py       # Descarga face_landmarker.task
  *_smoke.py               # Smokes manuales/diagnósticos
models/                    # Modelos locales ignorados por git
user_data/                 # Perfil local de calibración ignorado por git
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

No hay una licencia declarada todavía. Agregá un archivo `LICENSE` antes de distribuir el proyecto o aceptar contribuciones externas.
