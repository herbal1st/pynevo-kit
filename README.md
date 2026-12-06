```
 ____           __  __                                  __  __      __
/\  _`\        /\ \/\ \                                /\ \/\ \  __/\ \__
\ \ \L\ \__  __\ \ `\\ \     __   __  __    ___        \ \ \/'/'/\_\ \ ,_\
 \ \ ,__/\ \/\ \\ \ , ` \  /'__`\/\ \/\ \  / __`\  _____\ \ , < \/\ \ \ \/
  \ \ \/\ \ \_\ \\ \ \`\ \/\  __/\ \ \_/ |/\ \L\ \/\____\\ \ \\`\\ \ \ \ \_
   \ \_\ \/`____ \\ \_\ \_\ \____\\ \___/ \ \____/\/____/ \ \_\ \_\ \_\ \__\
    \/_/  `/___/> \\/_/\/_/\/____/ \/__/   \/___/          \/_/\/_/\/_/\/__/
             /\___/
             \/__/
===============================================================================
           STANDALONE MLP ENGINE & ACTIVATION VISUALIZER GUIDE
===============================================================================

[!] CROSS-REFERENCE NOTICE:
    - For all global display settings, layout toggles, studio knobs, color
      palette keys (config.py), and benchmark sweep settings
      (benchmark/bench_config.py), refer to MANUAL.txt.


[1.0] SYSTEM OVERVIEW & ARCHITECTURE
-------------------------------------------------------------------------------
Core Philosophy: Minimal, Zero-Bloat, Decoupled Compute & Visualization.
Architecture   : PyNevo Kit is a self-contained Multi-Layer Perceptron (MLP)
                 neural network toolkit paired with a drop-in Pygame activation
                 visualizer and an interactive studio launcher. The math engine
                 runs purely on NumPy with zero heavyweight ML frameworks (no
                 PyTorch or TensorFlow), while both the visualization and menu
                 packages stay cleanly decoupled from the models they host.

Key Architectural Pillars:
- Strict Math / UI Separation: The neural_network/ engine has zero Pygame
  imports and runs headlessly anywhere. The visualization/ package never
  imports neural_network/; instead, it reads plain lists of numbers or any
  object providing export_activations(). Likewise, launcher/ routes between
  modes through a minimal Screen interface.
- Dict-Driven Assembly & Pure-NumPy Persistence: Networks can be built from
  plain Python dictionaries (from_config() / to_config()) without extra YAML
  or TOML dependencies, and saved or restored via self-contained .npz files.
- Interactive Topology Workbench: Both the 2D Image and Spatiotemporal GIF
  workbenches act as live visual labs. They pair 10 structural wiring presets
  with switchable coordinate encodings (Raw vs. Fourier) and per-layer
  activation toggling across a 6-function mathematical palette (including SIREN).
- Infinite-Resolution Spatial Zoom: Scrolling over either media panel zooms
  into the cursor—showing blocky pixels on the original raster image/GIF while
  re-evaluating the neural network continuously at 256px resolution on the
  right to reveal smooth, vector-like curves.
- Dual-Scale Diagnostic Telemetry: Tracks both representation capacity (total
  neuron count) and computational size (trainable weights and biases) live,
  making structural tradeoffs immediately visible.
- Signed / Diverging Color Mapping: Instead of clamping negative values to
  black, node colors blend smoothly across three stops: cool blue for negative
  activations (-1.0), dark neutral for zero/inactive (0.0), and warm orange
  for positive (+1.0). This makes Tanh, ReLU, LeakyReLU, Sine, and Linear
  layers easy to read at a glance.
- Dynamic Geometry & Typography: Font sizes, column widths, and bar heights
  scale automatically to layer counts and bottlenecks. Rendered text surfaces
  are cached in RAM, and side labels are capped so low-channel inputs and
  outputs stay well proportioned.
- Oscilloscope Telemetry Chart: The match monitor plots training progress on a
  scrolling 1:1 pixel-per-frame curve anchored at 100% with smooth logarithmic
  zooming and zero aliasing jitter.


[2.0] NEURAL NETWORK ENGINE (neural_network/)
-------------------------------------------------------------------------------
Container      : Managed in neural_network/network.py (NeuralNetwork).
                 Builds an ordered stack of dense layers, composite lateral
                 blocks, activation functions, and optional dropout layers.
                 - Generalized Lateral Topology: Attach parallel side-stream
                   branches to any hidden layer (or multiple layers at once,
                   such as front/back lateral sandwiches) via lateral_spec.
                 - Dict Config Interface: NeuralNetwork.from_config(cfg) builds
                   a network from a plain dictionary, and to_config() exports
                   its complete specification.
                 - Self-Contained .npz Persistence: save(path) stores weights,
                   biases, and embedded JSON topology metadata using pure NumPy
                   (allow_pickle=False). load(path) checks layer counts and
                   shapes before loading weights, and NeuralNetwork.from_file
                   rebuilds architecture and parameters in a single call.
                 - Multi-Branch Activation Export: forward() caches the latest
                   batch, and export_activations(sample_idx=0) returns standard
                   hidden layers alongside parallel side-array outputs as plain
                   float lists for the visualizer.

Core Layers    : Managed in neural_network/layers.py.
                 - NeuralDenseLayer: Computes the linear step (X @ W + b) using
                   float32 by default for speed and low memory usage. Supports
                   "normal", "he", "xavier"/"glorot", and "siren" uniform
                   weight initialization, optional L1/L2 penalties, pre-
                   allocated output buffers, and gradient accumulation.
                 - LayerDropout: Inverted dropout regularization. Randomly
                   silences a fraction of neurons during training=True and
                   scales active ones so inference needs no extra adjustment.

Composite      : Managed in neural_network/blocks.py.
Blocks           - LateralDenseBlock: Composite parallel layer running two
                   dense streams side by side (a primary Trunk and a lateral
                   Side-Array) and combining them via addition (Z = H + S).
                   During learning, error signals flow unattenuated into both
                   branches simultaneously, creating a clean gradient highway.

Activations    : Managed in neural_network/activations.py.
                 Includes a unified create_activation() factory shared across
                 standard layers and lateral blocks:
                 * ActivationLinear    : Identity pass-through (unbounded).
                 * ActivationReLU      : Clamps negatives to 0 (max(0, x)).
                 * ActivationLeakyReLU : Gentle negative slope (0.01x) so
                                         neurons never permanently "die".
                 * ActivationTanh      : Smooth S-curve squashing into [-1, 1].
                 * ActivationSigmoid   : Smooth squashing into (0, 1) with
                                         dtype-aware overflow clamping.
                 * SoftmaxLayer        : Converts raw scores into probabilities
                                         summing to 1.0 (with temperature).
                 * ActivationSine      : SIREN sinusoidal wave (sin(omega * x))
                                         paired with uniform sqrt(6/n) weights.

Plain English  : Think of NeuralDenseLayer as the adjustable wiring between
                 neuron banks, and the activation right after it as the filter
                 deciding how strongly each neuron fires. LateralDenseBlock
                 places a parallel "helper stream" beside a layer: one branch
                 can paint broad, smooth color washes while the other catches
                 crisp edges and thresholds, then both answers are summed.


[3.0] LOSS FUNCTIONS & OPTIMIZERS (BACKPROPAGATION)
-------------------------------------------------------------------------------
Loss Functions : Managed in neural_network/losses.py.
                 Measures how far predictions are from the target and computes
                 the starting error gradient for backward():
                 - LossMeanSquaredError (MSE): Penalizes squared errors; ideal
                   for continuous targets like RGB pixel colors.
                 - LossMeanAbsoluteError (MAE): Penalizes linear errors; less
                   sensitive to sharp outlier spikes.
                 - LossBinaryCrossentropy: For independent 0/1 outputs.
                 - LossCategoricalCrossentropy: For multi-class classification
                   (supports both 1D class IDs and 2D one-hot vectors).
                 - SoftmaxCategoricalCrossentropy: Fuses Softmax and Cross-
                   Entropy into one fast backward step ((probs - 1_hot) / N).

Optimizers     : Managed in neural_network/optimizers.py.
                 Adjusts layer weights and biases using computed gradients. All
                 inherit BaseOptimizer with optional inverse-time learning-rate
                 decay:
                 - OptimizerSGD     : Gradient descent with optional momentum
                                      to smooth out noisy updates.
                 - OptimizerAdagrad : Shrinks step sizes per weight based on
                                      past gradient magnitudes.
                 - OptimizerRMSprop : Uses a moving average of squared
                                      gradients for steady convergence.
                 - OptimizerAdam    : Combines momentum and adaptive scaling
                                      with bias correction; the default choice
                                      for coordinate fitting (with gentle LR
                                      decay via STUDIO_LR_DECAY).


[4.0] ACTIVATION VISUALIZER (visualization/)
-------------------------------------------------------------------------------
Facade         : Managed in visualization/network_graph.py (NetworkGraph).
                 Draws live activation columns inside an explicit bounding rect:
                 - draw_network(surface, network, sample_idx=0): Works with any
                   object matching SupportsActivations (export_activations()).
                 - draw_activations(surface, activations): Accepts raw nested
                   sequences ([inputs, ..., outputs]) directly, usable even
                   without NeuralNetwork.
                 - Dynamic Header Routing: Matches headers (I, H1, S1, H2, ...,
                   O) to the active topology.

Layout Engine  : Managed in visualization/graph_layout.py (GraphLayoutEngine).
                 - GraphTheme: Immutable dataclass holding spacing, text scale,
                   max_label_font_size, row gap ratio, visibility toggles, and
                   RGB colors (defaulting from config.py).
                 - Adaptive Node Geometry: Columns with fewer neurons (such as
                   a 22-neuron bottleneck) automatically render as taller blocks,
                   making hourglass and lateral shapes visually unmistakable.
                 - Collapsible Hidden Layers: Setting show_hidden_layers=False
                   collapses the graph cleanly down to Input -> Output.

Column Renderer: Managed in visualization/graph_renderer.py
                 (GraphColumnRenderer & resolve_node_color).
                 - 3-Stop Diverging Heatmap: Negative values blend from neutral
                   toward COLOR_NODE_NEG (blue); positive values blend toward
                   COLOR_NODE_ACTIVE (orange).
                 - Proportional Row Gaps: Vertical gaps between neuron bars
                   scale cleanly with row height via row_gap_ratio.


[5.0] LAUNCHER MENU & STUDIO WORKBENCH (launcher/, studio/ & main.py)
-------------------------------------------------------------------------------
Launcher Menu  : Managed in launcher/ (contracts.py, menu_screen.py,
                 app_runner.py) and bootstrapped from main.py.
                 - Modes Registered:
                   * Image Approximation [2D] : 2D still picture fitting.
                   * GIF Approximation [GIF]  : Spatiotemporal looping GIFs
                     (requires pygame-ce >= 2.5.2; automatically disables with
                     a clear notice if legacy pygame is detected).
                 - Navigation: Use [Up]/[Down] + [Enter] (or hover + click a
                   card) to open a workbench. Pressing [Esc] inside a mode pops
                   back to the main menu and frees its state; pressing [Esc] on
                   the menu exits cleanly.

Workbench Idea : - Image Mode (studio/core.py, studio/screen.py):
                   Trains an MLP to memorize a 2D picture purely inside its
                   weights by learning (x, y) -> (R, G, B) via live mini-batch
                   backpropagation (MSE loss + Adam).
                 - GIF Mode (studio/gif_session.py, studio/gif_screen.py):
                   Extends the same idea to time: (x, y, t) -> (R, G, B). Each
                   training step samples random (x, y, t) points across all
                   frames at once, while display playback advances continuous
                   loop time t so the network smoothly interpolates even
                   between discrete frames in slow motion.

The 10 Hidden Archetypes ([1-9] and [0]):
Managed in studio/archetypes.py. Organized into 5 balanced pairs (parameter
counts shown for default Image Fourier-4 mode with 18 inputs at 64 neurons;
GIF mode defaults to 96 neurons and 26 inputs):

- Pair A: Sequential Baselines
  * [1] Uniform Stack        : 64 -> 64 -> 64          (192 N | 9.7k Weights)
  * [2] Hourglass Bottleneck : 64 -> 22 -> 64          (150 N | 4.3k Weights)

- Pair B: 2-Layer Dual-Streams
  * [3] Front Dual-Stream    : [64+64] -> 64           (192 N | 6.8k Weights)
  * [4] Back Dual-Stream     : 64 -> [64+64]           (192 N | 9.7k Weights)

- Pair C: 3-Layer Uniform Laterals
  * [5] Front Lateral        : [64+64] -> 64 -> 64     (256 N | 10.9k Weights)
  * [6] Back Lateral         : 64 -> 64 -> [64+64]     (256 N | 13.9k Weights)

- Pair D: 3-Layer Bottleneck Laterals
  * [7] Front Lat-Bottleneck : [64+64] -> 22 -> 64     (214 N | 5.5k Weights)
  * [8] Back Lat-Bottleneck  : 64 -> 22 -> [64+64]     (214 N | 5.8k Weights)

- Pair E: Dual-Lateral Sandwiches
  * [9] Dual-Lat Sandwich    : [64+64] -> 64 -> [64+64] (320 N | 15.1k Weights)
  * [0] Dual-Lat Bottleneck  : [64+64] -> 22 -> [64+64] (278 N | 7.0k Weights)

Coordinate Encoding (studio/encoding.py):
- Raw coordinates alone struggle to draw crisp boundaries ("spectral bias"),
  so press [Tab] at any time to compare both modes:
  * [FOURIER] : Expands (x, y) into multi-frequency sine and cosine waves
                (18 inputs at 4 spatial bands) so networks resolve sharp edges.
                In GIF mode, time t also maps onto periodic unit-circle waves
                (ST1..CT4, 26 total inputs) so loops wrap seamlessly at t=0/1.
  * [RAW]     : Passes plain normalized coordinates (2 inputs X, Y for images;
                3 inputs X, Y, T for GIFs), exposing how standard MLPs fit
                smooth low-frequency shapes first.

The 6-Function Activation Palette:
- Every layer and lateral side-array can be switched live across:
  * TANH : Smooth S-curve in [-1, 1] (paired with Xavier weight init).
  * RELU : Zeroes negatives [0, inf) for sparse edge cuts (He weight init).
  * LEAK : Leaky ReLU with 0.01x negative slope to prevent dead neurons.
  * SIG  : Logistic curve in (0, 1) with overflow clamping.
  * LIN  : Identity pass-through (pure linear / affine combination).
  * SIN  : SIREN sinusoidal wave (sin(omega * x)) for smooth continuous detail.

3-Panel UI Layout (studio/workbench_ui.py, screen.py & gif_screen.py):
- Left Top Card  : Active preset title, [FOURIER]/[RAW] tag, clickable layer
                   badges ([H1:TANH 64N]) with blue focus ring, and macro
                   telemetry (TOTAL: N NEURONS | W WEIGHTS).
- Left Panel     : Target image or GIF scaled to native aspect ratio inside a
                   square frame (crops raster pixels when zoomed), with live
                   mouse inspection crosshairs.
- Center Panel   : Live NetworkGraph animating pixel (0, 0) or hovered pixel.
- Right Top Card : Telemetry monitor showing smoothed MATCH %, STEP count, and
                   ZOOM depth, plus a trailing 1:1 pixel accuracy curve.
- Right Panel    : Live generated neural approximation (re-evaluates zoomed
                   crops continuously at 256px density; cached when idle).
- Footer Area    : Centered gold media status (plus GIF frame/time/speed/zoom)
                   above the keyboard and mouse shortcut hints.

Launcher Controls:
- [Up] / [Down]     : Move focus across menu entries.
- [Enter] / [Click] : Launch selected workbench mode.
- [Esc]             : Quit application from the menu.

Shared Studio Controls:
- [1-0]             : Select Hidden Archetype (1 through 9, and 0).
- [Tab]             : Toggle Coordinate Encoding ([FOURIER] <-> [RAW]).
- [Left] / [Right]  : Move selection frame across layer badges.
- [Up] / [Down]     : Cycle active layer's activation across the 6-item palette.
- [I] / [Shift + I] : Cycle target images or GIFs forward / backward.
- [Z] / [Shift + Z] : Zoom accuracy curve viewport in / out.
- [Mouse Scroll]    : Hover over either media panel to zoom spatially into the
                      cursor; hover over the top-right chart to zoom the curve.
- [Mouse Click]     : Click any layer badge to focus and step its activation
                      (Left: +1, Right: -1). Click either media panel (Left or
                      Right) to cycle target images or GIFs.
- [R]               : Reset network weights and restart training.
- [Space]           : Pause / resume training (GIF playback keeps running).
- [Esc]             : Return to the PyNevo Kit launcher menu.

Additional GIF Controls:
- [P]               : Freeze / resume GIF playback independently of training.
- [W] / [S]         : Increase / decrease playback speed (0.0625x to 2.0x).
- [A] / [D]         : Freeze playback and scrub backward / forward in time by
                      the active playback speed (great for 0.0625x inspection).


[6.0] BENCHMARK SUITE (benchmark/)
-------------------------------------------------------------------------------
Purpose        : Headless, zero-UI ablation runner for systematically testing
                 how fast and accurately different models, layer widths,
                 encodings, and activation combinations learn across images
                 and GIFs.

Modules        : - benchmark/bench_config.py : Standalone benchmark settings
                   (target filters, model keys, encodings, hidden widths, step
                   budget, early-stopping patience, checkpoints, and seed).
                 - benchmark/tasks.py        : Loads targets via media_loader
                   and expands requested model/activation combinations.
                 - benchmark/runner.py       : Runs seeded pure-NumPy training
                   with noiseless validation (full-grid for images; strided
                   validation + optional chunked full-grid final check for
                   GIFs) and patience-based early stopping when accuracy stalls.
                 - benchmark/storage.py      : Flushes fixed-width aligned rows
                   to benchmark_results/results.csv after every run, skips
                   completed keys on resume, and writes a ranked summary to
                   benchmark_results/leaderboard.txt.
                 - benchmark/run.py          : Double-click-ready launcher (or
                   run via `python -m benchmark.run` from the project root).

Workflow Tips  : - Every completed run is saved immediately, so Ctrl+C safely
                   preserves progress and re-running skips finished keys.
                 - Keep benchmark_results/ ignored in .gitignore so local logs
                   stay out of source control while benchmark/ stays tracked.


[7.0] COMPLETE PROJECT STRUCTURE
-------------------------------------------------------------------------------

ProjectRoot/
│
├── config.py                       # Global window, studio & RGB theme config
├── main.py                         # Minimal entry point starting LauncherApp
├── requirements.txt                # Minimal dependencies (numpy, pygame-ce)
├── icon.png                        # Optional window titlebar/taskbar icon
├── README.md                       # System architecture & workbench guide
├── MANUAL.txt                      # Detailed config.py & bench_config guide
│
├── media/                          # User target media folders
│   ├── images/                     # Optional user pictures (.png/.jpg/.bmp)
│   └── gifs/                       # Optional animated loops (.gif)
│
├── benchmark/                      # Headless Ablation & Leaderboard Suite
│   ├── bench_config.py             # Sweep scope, budget & patience settings
│   ├── tasks.py                    # Media target loading & task expansion
│   ├── runner.py                   # Seeded training, validation & early stop
│   ├── storage.py                  # Aligned CSV persistence & leaderboard.txt
│   └── run.py                      # Double-click & CLI benchmark entry point
│
├── launcher/                       # Reusable Pygame Menu & Screen Framework
│   ├── contracts.py                # Screen protocol, MenuItem & MenuTheme
│   ├── menu_screen.py              # Centered card launcher UI & input logic
│   └── app_runner.py               # Shared window loop, icon & back/quit
│
├── neural_network/                 # Pure-NumPy MLP & Backpropagation Engine
│   ├── layers.py                   # NeuralDenseLayer, LayerDropout & inits
│   ├── activations.py              # 6+1 activations (incl. SIREN) & factory
│   ├── blocks.py                   # Composite LateralDenseBlock dual-stream
│   ├── network.py                  # Multi-lateral MLP, dict specs & .npz I/O
│   ├── losses.py                   # MSE, MAE, BCE, CCE & fused Softmax-CCE
│   └── optimizers.py               # SGD, Adagrad, RMSprop & Adam optimizers
│
├── studio/                         # Coordinate Media Workbench & Session Core
│   ├── archetypes.py               # 10 topology presets & config builders
│   ├── encoding.py                 # Raw, Fourier & periodic time encoder
│   ├── media_loader.py             # Image/GIF loaders & procedural fallbacks
│   ├── workbench_ui.py             # Reusable 3-panel layout, viewport & chart
│   ├── core.py                     # ImageApproxSession training & zoom cache
│   ├── gif_session.py              # GifApproxSession (x,y,t) & loop playback
│   ├── screen.py                   # ImageApproxScreen controller (Screen API)
│   └── gif_screen.py               # GifApproxScreen controller (Screen API)
│
└── visualization/                  # Agnostic Pygame Activation Visualizer
    ├── graph_layout.py             # GraphTheme, font cache & layout geometry
    ├── graph_renderer.py           # Diverging RGB color map & column drawing
    └── network_graph.py            # NetworkGraph facade & SupportsActivations

===============================================================================