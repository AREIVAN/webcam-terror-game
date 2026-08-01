# Webcam-driven surveillance game architecture

> **Estado del corte C/E:** entrega experimental local. El diagnóstico y la
> calibración OpenCV (`src/main.py`) están separados del gameplay
> (`src/pygame_main.py`); la calibración 3×3 es experimental y no es un
> requisito ni un contrato del runtime.

## 1. Arquitectura del corte C/E

El proyecto se divide en tres capas principales:

```text
Vision worker: Webcam/OpenCV → Vision → Application Service → IPC snapshot
Pygame parent: IPC snapshot → Pure Game State/UI
```

La regla importante es esta: **la lógica del juego nunca importa OpenCV ni MediaPipe**. El juego recibe estados abstractos como `current_watched_camera`, `face_detected` o `eyes_open`. Eso permite reemplazar el tracking por MediaPipe Face Landmarker, Face Mesh clásico, YOLO, un modelo propio o eye trackers externos sin reescribir enemigos, cámaras ni reglas.

### Vision Layer
Responsable de transformar frames de webcam en información semántica:

- captura de cámara;
- detección de rostro;
- landmarks faciales;
- orientación de cabeza;
- ojos/iris y mirada aproximada;
- suavizado temporal;
- calibración del jugador.

### Game Layer
Responsable de reglas puras de juego:

- cámaras de seguridad;
- enemigo(s);
- máquina de estados;
- probabilidades de movimiento;
- victoria/derrota;
- dificultad.

No conoce frames, píxeles, modelos ni landmarks.

### Application Layer
Orquesta infraestructura y traduce el pipeline a `PlayerAttentionSnapshot`.
El DTO vive en un módulo neutral y cruza IPC sin frames, landmarks, callbacks
ni objetos nativos. El debug OpenCV usa el servicio in-process; el shell Pygame
lo ejecuta dentro de un worker separado. `EnemyRuntime`, en el padre, convierte
el estado técnico del worker en un reloj activo. `GameRuntime` comparte ese
mismo reloj con `GameSession`, evitando duplicar freshness o cobrar dos
nociones distintas de tiempo jugable.

Para grabaciones o diagnóstico, el worker puede abrir un preview local opcional
del mismo frame que ya obtuvo de su única `CameraCapture`. Esa imagen nunca
cruza IPC y no se crea una segunda captura; el padre continúa recibiendo
solamente `PlayerAttentionSnapshot`.

### UI Layer
Responsable de representación:

- diagnóstico OpenCV exclusivamente en la ventana técnica separada;
- pantalla de calibración;
- interfaz Pygame;
- estado visual de cámara observada;
- silueta y alertas diegéticas de amenaza;
- overlays terminales de victoria/derrota;
- cues sonoros procedurales opcionales y política `reduced_motion`.

Los assets y audio authored definitivos todavía quedan fuera del corte C/E;
el juego no depende de ellos para funcionar porque dispone de fallback procedural.

## 2. Árbol de archivos objetivo

```text
src/
  main.py
  pygame_main.py
  application/
    attention_state.py
    enemy_runtime.py
    game_runtime.py
    player_attention.py
    pygame_shell.py
    progress_store.py
  config/
    settings.py
  vision/
    camera_capture.py
    face_tracker.py
    gaze_tracker.py
    calibration.py
    calibration_store.py
    vision_state.py
  integration/
    gaze_camera_mapper.py
    vision_worker.py
  game/
    camera_observation.py
    door.py
    enemy.py
    enemy_ai.py
    game_session.py
    power.py
    difficulty.py
    night.py
  ui/
    game_audio.py
    debug_overlay.py
    calibration_screen.py
    pygame_layout.py
    pygame_renderer.py
assets/
models/
user_data/
  gaze_calibration.json
scripts/
  download_models.py
  pygame_renderer_smoke.py
  pygame_restart_lifecycle_smoke.py
  spawn_sdl_isolation_smoke.py
docs/
  ARCHITECTURE.md
```

La Fase 3 agrega calibración personalizada sin duplicar la inferencia:
`GazeTracker` consume el `FaceTrackingState` abstracto producido por
`MediaPipeFaceTracker`, y `CalibrationSession` consume los estados abstractos
`FaceTrackingState` + `GazeState`.

## 3. Flujo del sistema final

```mermaid
flowchart LR
    subgraph V["Vision worker process (spawn)"]
        A["Webcam / OpenCV"] --> B["MediaPipe + GazeTracker"]
        B --> C["PlayerAttentionService"]
        C --> D["CameraWatchResolver"]
        C --> PV["Optional worker-local computer-view preview"]
        D --> E["PlayerAttentionSnapshot"]
        D --> W["Worker lifecycle"]
    end
    E -->|"snapshot queue (maxsize=1, latest wins)"| F
    W -->|"reliable one-way control Pipe"| F
    subgraph P["Pygame parent process"]
        F["VisionWorkerClient.poll_latest()"] --> GR["GameRuntime"]
        GR --> R["EnemyRuntime active clock"]
        R --> AI["EnemyAI"]
        GR --> S["GameSession"]
        F --> G["Pygame renderer"]
        GR --> G
        G --> H["Office, cameras and enemy debug"]
    end
```

## 4. Dependencias

### Fase 1

- Python 3.11+
- OpenCV (`opencv-contrib-python`, para evitar instalar dos proveedores de `cv2` junto con MediaPipe)
- MediaPipe (`mediapipe`)
- NumPy

### Fases posteriores

- Pygame `>=2.6` como dependencia opcional instalada directamente para el
  shell visual; el proyecto no necesita reinstalarse ni construirse.
- YOLO u otros modelos solo como extensiones opcionales, nunca como dependencia central del gaze tracking inicial.

## 5.1 Hardening de release y frontera de diagnóstico

El asset `models/face_landmarker.task` se trata como una descarga de release,
no como un archivo que se pueda completar directamente en destino. Cada
backend escribe en un temporal dentro del mismo directorio, valida un tamaño
mínimo de `1_000_000` bytes y, si se configura, compara un SHA-256; recién
después se promociona con `os.replace`. Si fallan la descarga o las
validaciones, el modelo anterior queda intacto y se limpian los temporales.
Esto mantiene la sustitución atómica incluso cuando una red devuelve una
respuesta truncada o un error HTML.

El checksum es deliberadamente opcional porque el proyecto no fija en el
repositorio un digest para una URL cuyo modelo usa `latest`. Cuando una
distribución necesite reproducibilidad, debe pasar `--sha256` a
`scripts/download_models.py` o configurar `FACE_LANDMARKER_MODEL_SHA256`.

La frontera de release queda separada de los circuitos interactivos:

| Circuito | Propósito | ¿Es contrato de release? |
| --- | --- | --- |
| `scripts/download_models.py` + `model_assets.py` | Obtener y validar el asset local | Sí |
| `src/main.py` | Diagnóstico y calibración OpenCV | No |
| `--calibrate-grid-3x3` | Captura experimental de nueve puntos | No |
| `src/pygame_main.py` | Shell/runtime jugable | Sí, con el perfil runtime existente |

La calibración 3×3 (`gaze_calibration_3x3.json`) es un perfil independiente y
experimental de captura, persistencia y diagnóstico. No reemplaza el perfil
runtime existente, no habilita por sí sola el mapping de seis cámaras y no es
un criterio de aceptación del gameplay. `src.main` y sus previews pertenecen
al circuito de diagnóstico de visión; `src.pygame_main` consume el contrato
runtime por separado. Ningún diagnóstico debe presentarse como prueba de
integración del juego.

## 5. Decisiones técnicas

1. **MediaPipe Face Landmarker como backend inicial**  
   Da landmarks 3D, tracking en video y matriz facial opcional. Es más alineado con el roadmap que usar solo Haar cascades o detección clásica.

2. **Head pose por `solvePnP` usando landmarks faciales clave**  
   Para Fase 1 calculamos yaw/pitch/roll desde puntos 2D estimados y un modelo 3D aproximado de rostro. No es medición clínica; es señal jugable.

3. **Estados abstractos desde el principio**  
   `FaceTrackingState` y luego `GazeState` evitan acoplar el juego a MediaPipe.

4. **Calibración obligatoria antes de gameplay real**  
   No se debe “hardcodear” una mirada universal. La geometría cambia por rostro, monitor, cámara, distancia e iluminación.

5. **Fase 1 separada de Pygame**  
   Primero estabilizamos visión. Meter Pygame antes sería construir la casa arriba de arena: divertido, sí, pero técnicamente flojo.

6. **Gaze geométrico en coordenadas de interfaz/jugador**  
   Los centros de iris 468/473 se proyectan sobre el eje entre las esquinas de
   cada ojo. El contrato público mantiene `0..1` como izquierda/derecha de la
   interfaz aunque el frame no esté espejado: `GazeTrackerSettings` recibe
   `input_mirrored` y, cuando es falso, aplica `1 - x` a cada ratio horizontal
   antes de EMA y clasificación. El flip horizontal no altera `gaze_y`.

7. **Estado ocular y gaze con filtros separados**  
   El gaze usa EMA, mientras `eyes_open` usa confirmación por frames. Un frame
   cerrado aislado conserva el último gaze confiable; un cierre sostenido
   produce `UNKNOWN`.

8. **Calibración sin dependencias visuales**  
   `CalibrationSession` es una state machine guiada por timestamps inyectados.
   No importa OpenCV, MediaPipe ni webcam. El tiempo solo avanza entre muestras
   válidas consecutivas.

9. **Persistencia fuera de assets**  
   `calibration_store.py` valida versión y semántica del perfil, y escribe JSON
   mediante temporal + `os.replace`. Un perfil inválido nunca llega al tracker:
   se informa y se inicia recalibración.

10. **Aplicación por configuración**  
    El `GazeTracker` no conoce archivos ni perfiles. Recibe un
    `GazeTrackerSettings` nuevo con thresholds derivados.

11. **Aislamiento temporal entre targets**  
    `GazeTracker.reset()` limpia EMA, debounce ocular y último estado confiable
    sin modificar su configuración. La orquestación lo invoca al cambiar de
    target y al repetir; `CalibrationSession` no depende del tracker.

12. **Calidad vertical derivada y no bloqueante**  
    `gaze_y` sigue las coordenadas del preview (`0=arriba`, `1=abajo`), por lo
    que se espera `UP < CENTER < DOWN`. El perfil conserva esas estadísticas,
    pero una señal sin orden o separación suficiente solo se marca
    `NOT_READY`: no invalida los thresholds horizontales ni agrega
    clasificación vertical.

13. **Boundary adapter para cámara candidata**  
    `integration/gaze_camera_mapper.py` es la única frontera que conoce
    simultáneamente `GazeState` y `CameraId`. Convierte LEFT/CENTER/RIGHT y
    rechaza rostro ausente, ojos cerrados, UNKNOWN, baja confianza o métricas
    inválidas. La capa `game` no importa `vision`, OpenCV ni MediaPipe.

14. **Confirmación temporal dentro del dominio puro**  
    `CameraWatchResolver` recibe solo `CameraId | None`, un booleano
    `observable` y un timestamp inyectado. Confirma tras `250 ms` continuos,
    reinicia al cambiar candidato e invalida inmediatamente ante una muestra
    no observable. Un timestamp regresivo limpia el estado y se rechaza.
    `current_watched_camera` será la única salida consumida por `EnemyAI`.

15. **Servicio de aplicación compartido**  
    `PlayerAttentionService` ejecuta captura → face → gaze → mapping →
    confirmación y devuelve `PlayerAttentionSnapshot`. El debug OpenCV lo usa
    in-process; para Pygame vive exclusivamente en el proceso hijo.

16. **Renderer Pygame sin infraestructura de visión**  
    `pygame_renderer.py` importa Pygame, application DTOs y game enums, pero no
    OpenCV, MediaPipe ni `src.vision`. El layout y los estados visuales viven en
    lógica pura testeable incluso cuando Pygame no está instalado. Los
    placeholders, scanlines y ruido son procedurales y deterministas.

17. **Perfil obligatorio fuera de Pygame**  
    `pygame_main.py` carga el perfil existente en modo read-only. Ante ausencia
    o corrupción aborta con la instrucción de ejecutar
    `python -m src.main --recalibrate`; la calibración sigue perteneciendo al
    entrypoint OpenCV.

18. **Convención mirror versionada**  
    El schema actual de calibración es v2 e incluye `mirror`. Un perfil legacy
    v1 se normaliza en memoria como `mirror=true`, porque esa era la única
    convención implícita soportada al generarlo, pero nunca se reescribe durante
    la carga. `pygame_main` hereda el valor del perfil y rechaza overrides
    incompatibles para no intercambiar CAMERA_1/CAMERA_3.

19. **Cleanup en los composition roots**  
    Una captura que no abre libera inmediatamente `VideoCapture`; Pygame llama
    `quit()` incluso si `init()` falla parcialmente; OpenCV destruye ventanas
    desde un `finally`. Un import de Pygame roto se transforma en un error
    operativo con el comando de reinstalación directa.

20. **Aislamiento nativo con spawn**  
    El padre Pygame no importa OpenCV, MediaPipe ni dependencias transitivas que
    los carguen. `VisionWorkerClient` usa siempre
    `multiprocessing.get_context("spawn")`, una cola bounded de un elemento solo
    para snapshots descartables y un `Pipe` unidireccional confiable para
    `READY/ERROR/STOPPED`. Un error sale con código no cero, de modo que el
    padre puede reconstruir `ERROR` aunque el control se pierda abruptamente.
    `start()` es transaccional; el shutdown escala
    `Event → join → terminate → join → kill → join`. Esto evita cargar las dos
    copias de SDL en un mismo proceso y usa mecanismos soportados por macOS y
    Windows.

    El padre identifica evidencia nueva por `PlayerAttentionSnapshot.timestamp_ms`;
    repetir el mismo timestamp no renueva freshness. Un reloj monotónico local,
    sin comparar epochs entre procesos, publica `STALE` tras `250 ms` sin un
    snapshot diferente. `STALE` elimina snapshot/cámara visibles y una
    recuperación reinicia la confirmación de observación.

21. **EnemyAI puro con reloj activo en el padre**  
    `game/enemy_ai.py` recibe solo `CameraId | None`, timestamps monotónicos y
    un RNG inyectable o seeded. Su ruta es fija y procesa como máximo un check
    por update, reprogramando desde `now` para evitar catch-up bursts.
    `application/enemy_runtime.py` adapta el estado técnico del worker a un
    reloj virtual: comienza con el primer snapshot `READY` fresco, ignora polls
    con el mismo timestamp y corta continuidad ante regresión, gap o
    `STALE/LOADING/ERROR/STOPPED`. Solo cobra deltas de productor y recepción
    dentro del timeout. `NO_FACE`, ojos cerrados y cámara `NONE` en evidencia
    nueva siguen siendo condiciones jugables.

22. **Mapeo provisional del enemigo a cámaras**  
    `CAMERA_1` y `CAMERA_2` se congelan desde sus cámaras homónimas;
    `HALLWAY` usa provisionalmente `CAMERA_3` para ejercitar las tres vistas.
    `SPAWN`, `DOOR` y `ATTACK` no son vigilables. `DOOR` no puede bloquearse
    hasta que una fase posterior agregue puertas o luces reales.

23. **Sesión pura sobre el mismo reloj activo**  
    `game/game_session.py` modela `WAITING/PLAYING/WON/LOST` sin Pygame,
    visión ni IPC. `application/game_runtime.py` compone sesión y enemigo usando
    el `active_elapsed_ms` ya calculado por `EnemyRuntime`: no reimplementa
    freshness. La sesión empieza con el primer snapshot fresco, gana al alcanzar
    la duración configurada y pierde ante `ATTACK`; la derrota tiene precedencia
    si ambas condiciones coinciden.

24. **Reinicio con frontera de evidencia**  
    `R` solo actúa en estados terminales. Resetea sesión, enemigo y reloj activo,
    pero no reinicia el worker. El último timestamp productor observado se usa
    como boundary: el runtime queda `WAITING` hasta recibir un snapshot productor
    diferente, por lo que no hereda tiempo previo al reset. El protocolo neutral
    `AttentionSource` expone `request_observation_reacquisition()`; el cliente
    reutiliza la misma gate local usada después de `STALE`, limpia confirmación
    y hold, y exige `250 ms` frescos continuos antes de volver a publicar
    `current_watched_camera`. El proceso, la webcam y el PID permanecen intactos.

25. **Un tick activo compartido para Fase 8**  
    `EnemyRuntime.advance_clock()` produce un `EnemyRuntimeTick` neutral con
    delta activo, timestamp productor y atención. `GameRuntime` aplica ese único
    tick en orden: `PowerSystem.consume` → puerta forzada abierta si se agota →
    `EnemyAI` → `GameSession`. No existe un segundo reloj para energía.

26. **Puerta y energía como dominios independientes**  
`game/door.py` modela solamente `OPEN/CLOSED`; power-out no es un tercer
estado contradictorio, sino una condición de `PowerSystem` que fuerza
`OPEN`. `EnemyAI` recibe sólo `door_closed: bool` y emite
`BLOCKED_BY_DOOR` únicamente en `EnemyState.DOOR`, sin importar Power.

27. **Asset de visión con promoción atómica**  
`vision/model_assets.py` conserva la API existente de `ensure_face_landmarker_model`
pero agrega validación configurable de tamaño y checksum. El destino no se
modifica hasta que un backend termina y pasa ambas validaciones.

28. **Diagnóstico explícitamente fuera del contrato runtime**  
La captura 3×3 y el preview de visión sirven para inspección experimental; no
se usan como atajo para declarar listo el mapping de gameplay ni para afirmar
que el runtime soporta una calibración que todavía no consume.

29. **Patrones de enemigo como política de dominio**
    `EnemyPattern` y `EnemyAIConfig` describen el comportamiento sin agregar
    dependencias de UI o visión. `STANDARD` intenta una tirada en cada chequeo
    no observado; `LURKER` requiere una cantidad configurable de chequeos
    consecutivos no observados antes de tirar. Observar la cámara siempre
    bloquea y reinicia la racha: el patrón cambia la presión entre
    oportunidades, nunca la regla central de vigilancia. `EnemySnapshot`
    publica `pattern`, `unobserved_streak` y `PATTERN_WAITING` para que el
    renderer pueda explicar por qué un enemigo todavía no avanzó.

30. **Roster sobre un único reloj activo**
    `EnemyRuntime` conserva una sola autoridad de freshness y aplica el mismo
    `EnemyRuntimeTick` a un roster de `EnemyAI`. Cada miembro posee identidad y
    `activation_delay_ms`; la IA sigue siendo una máquina de estados reusable y
    no conoce al resto. `GameRuntime` consume energía una vez por tick y pierde
    si cualquier miembro llega a `ATTACK`.

31. **Onboarding fuera del dominio**
    `ShellState.READY` detiene la actualización de `GameRuntime` hasta `ENTER`,
    pero mantiene vivo al worker y el polling de visión. La pantalla inicial y
    las animaciones terminales son responsabilidades puras de UI; reiniciar una
    terminal no vuelve al onboarding.

32. **Preview de demo local al worker**
    `--vision-preview` habilita una ventana OpenCV dentro del proceso hijo y
    `--vision-preview-window-name` configura su título con una cadena no vacía.
    El worker reutiliza el frame de la cámara que ya posee: no abre otra webcam
    y no serializa píxeles por la cola IPC. `q`/`Esc` en esa ventana sólo
    desactiva el preview; esos mismos controles con foco en Pygame terminan el
    juego desde el event loop del padre.

## 6. Riesgos técnicos

### Gaze tracking

- El iris puede moverse poco en píxeles, especialmente con webcam gran angular o baja resolución.
- Lentes, reflejos, sombras, pestañas y baja luz degradan la señal.
- Head pose y gaze se mezclan: mirar de reojo y girar la cabeza pueden producir señales parecidas.
- Cada webcam tiene FOV, posición y distorsión diferente.
- Sin calibración, los thresholds van a fallar en usuarios reales.
- Una lectura apenas fuera de un threshold puede oscilar entre dos zonas.
- La señal vertical geométrica puede no separar UP/CENTER/DOWN aunque la
  calibración horizontal sea válida.
- La dirección `LEFT/RIGHT/UP/DOWN/CENTER` será suficiente para gameplay inicial, pero no para coordenadas precisas de pantalla.

### Mitigaciones

- Calibración por jugador.
- Suavizado temporal.
- `watch_confirmation_time` e histéresis antes de considerar una cámara
  observada. Por ejemplo, con threshold real `0.50926`, un RIGHT de `0.51` es
  fronterizo y no debería activar una cámara por un solo frame.
- Separar `head_yaw/pitch` de features de iris.
- Modo debug siempre visible durante desarrollo.
- Fallback seguro: `NO_FACE` o `EYES_CLOSED` implica ninguna cámara observada.

## 7. Roadmap por fases

### Fase 1 — Visión base/debug

- Webcam.
- Face Landmarker.
- Landmarks faciales.
- FPS.
- Head pose aproximada: yaw/pitch/roll.
- Estado del rostro.
- Overlay debug en OpenCV.

### Fase 2 — Ojos + gaze horizontal

- Eye aspect ratio o señal equivalente.
- `eyes_open`.
- `EYES_CLOSED` estable.
- Debug por ojo.
- `GazeState`.
- Dirección `LEFT/RIGHT/CENTER/UNKNOWN`.
- Suavizado temporal.
- Confianza aproximada.

### Fase 3 — Calibración

- Pantalla CENTER/LEFT/RIGHT/UP/DOWN.
- Preparación y muestreo pausables ante datos inválidos.
- Medias, dispersión, conteo y head pose medio por target.
- Thresholds horizontales por puntos medios y separación mínima.
- Gaze vertical persistido para fases futuras.
- Diagnósticos del intento fallido con medias y separaciones.
- Reset temporal del tracker entre targets y retries.
- Calidad vertical `READY`/`NOT_READY` sin clasificación vertical.
- Perfil JSON versionado y atómico.

### Fase 4 — Mapping y confirmación de cámara

- Adapter LEFT/CENTER/RIGHT → CAMERA_1/2/3.
- Resolver temporal puro con confirmación configurable.
- Invalidación inmediata ante muestra no observable.
- `current_watched_camera` abstracto.
- Debug OpenCV de candidato, hold y cámara confirmada.

### Fase 5 — Shell Pygame de oficina

- Tres cámaras.
- Layout resizable izquierda/centro/derecha.
- Candidate, hold y currently watching.
- DEBUG abstracto.
- Controles de teclado y placeholders procedurales.
- Sin gameplay ni enemigos.

### Fase 5.5 — Aislamiento multiproceso de visión

- Padre Pygame libre de imports nativos de visión.
- Worker OpenCV/MediaPipe creado con `spawn`.
- Snapshot IPC neutral e inmutable.
- Cola bounded `latest wins` para snapshots + Pipe confiable de control.
- Lifecycle `CREATED/STARTED/CLOSED` y start transaccional.
- Shutdown cooperativo con terminate y kill fallback.

### Fase 6 — Un enemigo y máquina de estados

- Un enemigo.
- Estados `SPAWN/CAMERA_1/CAMERA_2/HALLWAY/DOOR/ATTACK`.
- Checks probabilísticos bloqueables por cámara confirmada.
- Reloj de enemigo pausado ante fallos técnicos del worker.
- Silueta procedural y debug.
- Sin jumpscare, derrota ni victoria.

### Fase 7 — Sesión básica de supervivencia

- `GameSession` puro `WAITING/PLAYING/WON/LOST`.
- Victoria por duración activa y derrota por `ATTACK`.
- Precedencia determinista de derrota.
- Freeze terminal y reinicio sin reiniciar visión.
- Overlays placeholder `GAME OVER` y `6 AM`.

### Fase 8 — Puerta y energía

- Una puerta defensiva `OPEN/CLOSED`.
- Energía finita con consumo pasivo y costo por puerta.
- Power-out fuerza apertura antes del check enemigo.
- `SPACE` durante `PLAYING`.
- HUD permanente de power/door.

### Fase 9 — Pulido jugable

- Pantalla `READY` y controles antes de iniciar.
- Runtime congelado hasta `ENTER`, sin detener visión.
- Jumpscare y victoria animados proceduralmente.
- Feedback visual preparado para múltiples amenazas.
- Pausa/reanudación, ventana sin diagnóstico técnico y reduced-motion.
- Cues sonoros procedurales opcionales para puerta, amenaza y estados terminales.

### Fase 9+ — Extensión jugable

Implementado en esta primera iteración:

- Roster de dos enemigos sobre un reloj compartido.
- Identidad y activación escalonada por enemigo.
- Dificultad progresiva mediante una segunda amenaza más agresiva.
- Derrota si cualquiera llega a `ATTACK`.

Pendiente para iteraciones posteriores:

- Más puertas, luces, audio y eventos aleatorios.
- Mejor tracking y/o modelos adicionales.

### Fase 10 — Gaze 2D y cámaras extendidas

- `gaze_y` transportado por el snapshot IPC.
- Umbrales verticales derivados de `UP/CENTER/DOWN` sólo si la calidad es
  `READY`.
- Mapping opcional 2×3 a `CAMERA_1`…`CAMERA_6`.
- Layout Pygame estándar de tres cámaras preservado por defecto.
- Layout extendido en grilla 2×3 habilitado explícitamente.
- La franja vertical central queda ambigua y no confirma cámara.

### Fase 11 — Patrones de enemigos diferenciados

- `The Watcher` conserva el patrón `STANDARD`.
- `The Lurker` usa `LURKER` y requiere dos oportunidades no observadas por
  defecto antes de intentar avanzar.
- El estado de patrón permanece en el circuito técnico separado; el jugador ve
  únicamente alertas diegéticas.
- La fase no modifica la calibración horizontal ni activa gaze vertical/3×3 en
  runtime.

Pendiente para iteraciones posteriores:

- Más puertas, luces, audio authored y eventos aleatorios.
- Mejor tracking y/o modelos adicionales.
