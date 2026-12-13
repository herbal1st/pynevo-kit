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
- Interactive Topology Workbenches: The 2D Image, Spatiotemporal GIF, and 4D
  Hypershapes workbenches act as live visual labs. They pair 8 structural
  wiring presets and a live [B] bottleneck compression toggle with switchable
  coordinate encodings (Raw vs. Fourier) and per-layer activation toggling
  across a 6-function mathematical palette (including RAW and Fourier SIREN).
- Infinite-Resolution Spatial Zoom: Scrolling over either media panel in Image
  or GIF mode zooms into the cursor—showing blocky pixels on the target while
  re-evaluating the neural network continuously at 256px resolution on the
  right. In 4D Hypershapes, scrolling zooms the 4D point cloud into the cursor.
- Dual-Scale Diagnostic Telemetry: Tracks both representation capacity (total
  neuron count) and computational size (trainable weights and biases) live,
  making structural tradeoffs immediately visible.
- Signed / Diverging Color Mapping: Instead of clamping negative values to
  black, node colors blend smoothly across three stops: cool blue for negative
  activations (-1.0), dark neutral for zero/inactive (0.0), and warm orange
  for positive (+1.0). This makes Tanh, ReLU, LeakyReLU, Sine, and Linear
  layers easy to read at a glance.
- Dynamic Geometry & Responsive Typography: Graph column widths and bar heights
  scale automatically to layer counts and bottlenecks, while workbench cards
  and two-row footer hints pre-fit their fonts to window dimensions (falling
  back to two-line layer badges on smaller screens) with a live FPS readout.
- Oscilloscope Telemetry Chart: The match monitor plots training progress on a
  scrolling 1:1 pixel-per-frame curve anchored at 100% with smooth logarithmic
  zooming and zero aliasing jitter.


[2.0] NEURAL NETWORK ENGINE (neural_network/)
-------------------------------------------------------------------------------
Container      : Managed in neural_network/network.py (NeuralNetwork).
                 Builds an ordered stack of dense layers, composite lateral
                 blocks, activation functions, and optional dropout layers.
                 - Per-Layer Init & Scoped Kwargs: Supports per-layer lists for
                   weight_init and activation_kwargs (plus output_weight_init),
                   letting each layer pick its ideal initializer (He, Xavier,
                   SIREN) and letting Layer 1 RAW SIREN use a high-frequency
                   omega_0 without affecting deeper layers.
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
                   "normal", "he", "xavier"/"glorot", "siren", and
                   "siren_first" (1 / n_in bounds for Layer 1 RAW SIREN) weight
                   initialization, optional L1/L2 penalties, pre-allocated
                   output buffers, and gradient accumulation.
                 - LayerDropout: Inverted dropout regularization. Randomly
                   silences a fraction of neurons during training=True and
                   scales active ones so inference needs no extra adjustment.

Composite      : Managed in neural_network/blocks.py.
Blocks           - LateralDenseBlock: Composite parallel layer running two
                   dense streams side by side (a primary Trunk and a lateral
                   Side-Array) and combining them via addition (Z = H + S).
                   Supports independent trunk_kwargs and side_kwargs, and
                   splits backward error signals into both branches equally.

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
                                         for smooth continuous detail.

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


[5.0] LAUNCHER MENU & STUDIO WORKBENCH (launcher/, studio/, hypershapes/)
-------------------------------------------------------------------------------
Launcher Menu  : Managed in launcher/ (contracts.py, menu_screen.py,
                 app_runner.py) and bootstrapped from main.py.
                 - Modes Registered:
                   * Image Approximation [2D] : 2D still picture fitting.
                   * GIF Approximation [GIF]  : Spatiotemporal looping GIFs
                     (requires pygame-ce >= 2.5.2; automatically disables with
                     a clear notice if legacy pygame is detected).
                   * 4D Hypershapes [4D]      : 4D Signed Distance Field (SDF)
                     wireframe sculpting on (x, y, z, w) coordinates.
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
                 - 4D Hypershapes (hypershapes/):
                   Trains an MLP to learn a 4D Signed Distance Field
                   (x, y, z, w) -> distance across 6 selectable 4D shapes
                   (Tesseract, 16-Cell, 5-Cell, Clifford Torus, Duocylinder
                   Cage, and Hypersphere Cage). Both ground-truth and
                   predicted 4D fields are rotated in 4D (XW/YW) and projected
                   4D -> 3D -> 2D as a depth-shaded point cloud—using a pruned
                   eval grid, 2-frame prediction refresh, capped early-stage
                   point swarming (HYPER_MIN_POINTS), and optional highlight
                   dots on polytope corners (COLOR_HYPER_VERTEX).

The 8 Hidden Archetypes ([1-8]) & [B] Bottleneck Toggle:
Managed in studio/archetypes.py. Counts below show default Image Fourier-4 mode
(18 inputs, 64 neurons; GIF mode defaults to 96 neurons and 26 inputs; 4D mode
uses 64 neurons and 4 raw or 36 Fourier inputs):

- Sequential Baselines:
  * [1] 2-Layer Stack      : 64 -> 64                  (128 N | 5.6k Weights)
  * [2] 3-Layer Stack      : 64 -> 64 -> 64            (192 N | 9.7k Weights)
                             with [B]: 64 -> 22 -> 64  (150 N | 4.3k Weights)

- 2-Layer Dual-Streams:
  * [3] Front Dual-Stream  : [64+64] -> 64             (192 N | 6.8k Weights)
  * [4] Back Dual-Stream   : 64 -> [64+64]             (192 N | 9.7k Weights)

- 3-Layer Lateral Topologies:
  * [5] Front Lateral      : [64+64] -> 64 -> 64       (256 N | 10.9k Weights)
                             with [B]: [64+64]->22->64 (214 N | 5.5k Weights)
  * [6] Mid Lateral        : 64 -> [64+64] -> 64       (256 N | 13.9k Weights)
  * [7] Back Lateral       : 64 -> 64 -> [64+64]       (256 N | 13.9k Weights)
                             with [B]: 64->22->[64+64] (214 N | 5.8k Weights)
  * [8] Dual-Lat Sandwich  : [64+64] -> 64 -> [64+64]  (320 N | 15.1k Weights)
                             with [B]: [64+64]->22->.. (278 N | 7.0k Weights)

- Bottleneck Toggle ([B]): Compresses the middle non-lateral layer (H2) of
  presets [2], [5], [7], and [8] to STUDIO_BOTTLENECK_RATIO (35% width) to
  test hourglass compression. Resets cleanly to off when switching presets.

Coordinate Encoding (studio/encoding.py & hypershapes/encoding4d.py):
- Raw coordinates alone struggle to draw crisp boundaries ("spectral bias"),
  so press [Tab] at any time to compare both modes:
  * [FOURIER] : Expands spatial/time coordinates into multi-frequency sine and
                cosine waves (18 inputs for images, 26 for GIFs with periodic
                time ST1..CT4, 36 for 4D shapes) so networks learn sharp edges.
  * [RAW]     : Passes plain normalized coordinates (2 inputs X, Y for images;
                3 inputs X, Y, T for GIFs; 4 inputs X, Y, Z, W for 4D), showing
                spectral bias—or how RAW SIREN fits detail via omega_0.

The 6-Function Activation Palette:
- Every layer and lateral side-array can be switched live across:
  * TANH : Smooth S-curve in [-1, 1] (Xavier init).
  * RELU : Zeroes negatives [0, inf) for sparse edge cuts (He init).
  * LEAK : Leaky ReLU with 0.01x negative slope to prevent dead neurons (He).
  * SIG  : Logistic curve in (0, 1) with overflow clamping (Xavier init).
  * LIN  : Identity pass-through (pure linear / affine combination).
  * SIN  : SIREN sinusoidal wave (sin(omega * x)); automatically uses omega_0
           (STUDIO_RAW_SIREN_OMEGA0) + siren_first weights on Layer 1 in [RAW]
           mode, and omega = 1.0 elsewhere.

3-Panel UI Layout (studio/ui_layout.py, viewport.py & workbench_ui.py):
- Left Top Card  : Active preset title, [FOURIER]/[RAW] and [BN] tags,
                   clickable layer badges ([H1:TANH 64N], auto-stacking onto
                   two lines on compact windows), and neuron/weight telemetry.
- Left Panel     : Target image, GIF frame, or ground-truth 4D SDF cloud.
- Center Panel   : Live NetworkGraph animating the probed pixel or 4D corner.
- Right Top Card : Telemetry monitor showing smoothed MATCH %, STEP count, and
                   ZOOM depth, plus a trailing 1:1 pixel accuracy curve.
- Right Panel    : Live generated neural approximation.
- Footer Area    : Centered gold status label above a responsive two-row
                   grouped shortcut guide and a bottom-right FPS readout.

Launcher Controls:
- [Up] / [Down]     : Move focus across menu entries.
- [Enter] / [Click] : Launch selected workbench mode.
- [Esc]             : Quit application from the menu.

Shared Studio Controls:
- [1-8]             : Select Hidden Archetype (1 through 8).
- [Tab]             : Toggle Coordinate Encoding ([FOURIER] <-> [RAW]).
- [B]               : Toggle Bottleneck compression on models [2], [5], [7], [8].
- [Left] / [Right]  : Move selection frame across layer badges.
- [Up] / [Down]     : Cycle active layer's activation across the 6-item palette.
- [Z] / [Shift + Z] : Zoom accuracy curve viewport in / out.
- [Mouse Scroll]    : Hover over either media/4D panel to zoom toward the
                      cursor; hover over the top-right chart to zoom the curve.
- [Mouse Click]     : Click any layer badge to focus and step its activation
                      (Left: +1, Right: -1). In Image/GIF modes, click either
                      media panel to cycle targets.
- [R]               : Reset network weights and restart training.
- [Space]           : Pause / resume training.
- [Esc]             : Return to the PyNevo Kit launcher menu.

Image / GIF Additional Controls:
- [I] / [Shift + I] : Cycle target images or GIFs forward / backward.
- [P]               : (GIF) Freeze / resume GIF playback independently.
- [W] / [S]         : (GIF) Increase / decrease playback speed (0.0625x-2.0x).
- [A] / [D]         : (GIF) Freeze playback and scrub backward / forward.

4D Hypershapes Additional Controls:
- [I] / [Shift + I] : Cycle target 4D hypershape forward / backward.
- [O]               : Freeze / resume automatic 3D camera yaw rotation
                      (automatically pauses while dragging with the mouse).
- [P]               : Freeze / resume automatic 4D XW hyperplane rotation.
- [Q] / [E]         : Hold to rotate 3D camera yaw continuously.
- [A] / [D]         : Hold to rotate continuously in the 4D XW hyperplane.
- [W] / [S]         : Hold to rotate continuously in the 4D YW hyperplane.
- [Left Drag]       : Drag across either 4D panel to orbit the 3D camera.


[6.0] BENCHMARK SUITE (benchmark/)
-------------------------------------------------------------------------------
Purpose        : Headless, zero-UI ablation runner for systematically testing
                 how fast and accurately different models, resolutions, layer
                 widths, encodings, and activation combinations learn across
                 images and GIFs.

Modules        : - benchmark/bench_config.py : Standalone benchmark settings
                   (target filters, model keys, encodings, BENCH_RESOLUTIONS,
                   hidden widths, step budget, early-stopping patience,
                   checkpoints, leaderboard cap, and seed).
                 - benchmark/tasks.py        : Loads targets across configured
                   BENCH_RESOLUTIONS, sweeps uniform + bottlenecked variants
                   (skipping non-bottleneck presets automatically), and
                   deduplicates symmetric lateral pairs ([trunk+side]).
                 - benchmark/runner.py       : Runs seeded pure-NumPy training
                   matching studio RAW SIREN / per-layer init rules, with
                   noiseless validation and patience-based early stopping.
                 - benchmark/storage.py      : Flushes fixed-width aligned rows
                   (including grid, pixels, bn, and params_p_px) to
                   benchmark_results/results.csv after every run, skips
                   completed keys via header-driven lookup on resume, and
                   writes a top-N ranked benchmark_results/leaderboard.txt.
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
├── LICENSE                         # PyNevo-Kit source-available EULA
├── THIRD_PARTY_LICENSES.md         # Third-party MIT license notices
├── README.md                       # System architecture & workbench guide
├── MANUAL.txt                      # Detailed config.py & bench_config guide
│
├── media/                          # User target media folders
│   ├── ATTRIBUTION.md              # Media credits & Creative Commons notices
│   ├── images/                     # Optional user pictures (.png/.jpg/.bmp)
│   └── gifs/                       # Optional animated loops (.gif)
│
├── benchmark/                      # Headless Ablation & Leaderboard Suite
│   ├── bench_config.py             # Sweep scope, budget & patience settings
│   ├── tasks.py                    # Multi-res loading & canonical task build
│   ├── runner.py                   # Seeded training, validation & early stop
│   ├── storage.py                  # Aligned CSV persistence & leaderboard.txt
│   └── run.py                      # Double-click & CLI benchmark entry point
│
├── hypershapes/                    # 4D Signed Distance Field Shape Workbench
│   ├── sdf_shapes.py               # Pruned 4D grids, rotations & 6-shape SDFs
│   ├── encoding4d.py               # Raw (x,y,z,w) & 4D Fourier encoder
│   ├── renderer3d.py               # Vectorized 4D->3D->2D point-cloud render
│   ├── session.py                  # HyperShapeSession 4D SDF training loop
│   └── screen.py                   # HyperShapeScreen controller (Screen API)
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
│   ├── archetypes.py               # 8 topology presets & config builders
│   ├── encoding.py                 # Raw, Fourier & periodic time encoder
│   ├── media_loader.py             # Image/GIF loaders & procedural fallbacks
│   ├── viewport.py                 # Cursor-anchored pan/zoom & raster crop
│   ├── ui_layout.py                # 3-panel layout bounds & worst-case fonts
│   ├── workbench_ui.py             # Telemetry card, match chart & footer UI
│   ├── core.py                   # ImageApproxSession training & zoom cache
│   ├── gif_session.py              # GifApproxSession (x,y,t) & loop playback
│   ├── screen.py                   # ImageApproxScreen controller (Screen API)
│   └── gif_screen.py               # GifApproxScreen controller (Screen API)
│
└── visualization/                  # Agnostic Pygame Activation Visualizer
    ├── graph_layout.py             # GraphTheme, font cache & layout geometry
    ├── graph_renderer.py           # Diverging RGB color map & column drawing
    └── network_graph.py            # NetworkGraph facade & SupportsActivations


[8.0] CREDITS & THIRD-PARTY LICENSES
-------------------------------------------------------------------------------
- Neural Network Core : The foundational MLP, loss, and optimizer patterns in
                        neural_network/ are derived from Harrison Kinsley's
                        (Sentdex) "Neural Networks from Scratch in Python"
                        (https://github.com/Sentdex/nnfs_book), used under the
                        MIT License. See THIRD_PARTY_LICENSES.md for the full
                        copyright notice and license text.
- Media Assets        : Bundled sample images and GIFs are credited with their
                        respective licenses in media/ATTRIBUTION.md.
- Project License     : All original PyNevo-Kit code, workbenches, lateral
                        blocks, visualization, and documentation are governed
                        by the source-available EULA in LICENSE.

===============================================================================