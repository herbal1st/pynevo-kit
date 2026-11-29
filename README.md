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
    - For all global display settings, layout toggles, image demo knobs, and
      color palette keys in config.py, refer to MANUAL.txt.


[1.0] SYSTEM OVERVIEW & ARCHITECTURE
-------------------------------------------------------------------------------
Core Philosophy: Minimal, Zero-Bloat, Decoupled Compute & Visualization.
Architecture   : This project is a self-contained Multi-Layer Perceptron (MLP)
                 neural network toolkit paired with a drop-in Pygame activation
                 visualizer. The math engine runs purely on NumPy with zero
                 heavyweight ML frameworks (no PyTorch or TensorFlow), while
                 the visualization package is completely agnostic to the model
                 it renders.

Key Architectural Pillars:
- Strict Math/UI Separation: The neural_network/ package has zero Pygame
  imports and can be used headlessly anywhere. The visualization/ package
  never imports neural_network/ directly; instead, it reads either raw lists
  of numbers or any object implementing export_activations().
- Dict-Driven Assembly & Pure-NumPy Persistence: Networks can be built from
  plain Python dictionaries (from_config() / to_config()) without forcing a
  YAML dependency, and saved or restored via self-contained .npz archives.
- Interactive Topology Workbench: The showcase is not a static demo, but an
  interactive visual laboratory. It pairs 10 structural hidden archetypes
  with orthogonal coordinate embedding (Raw vs. Fourier) and live per-layer
  activation toggling across a 5-function mathematical palette.
- Dual-Scale Diagnostic Telemetry: Real-time tracking of both representation
  bandwidth (Neuron Count) and computational workload (Trainable Parameters
  and Weights), giving immediate insight into structural efficiency.
- Signed / Diverging Color Mapping: Unlike simple [0, 1] heatmaps, node colors
  smoothly blend across three stops: cool blue for negative values (-1.0),
  dark neutral for inactive/zero (0.0), and warm orange for positive (+1.0).
  This makes Tanh, ReLU, LeakyReLU, and Linear layers immediately readable.
- Dynamic Geometry & Typography: Font sizes, column widths, and bar heights
  adapt dynamically to layer counts and bottlenecks. Pre-rendered text
  surfaces are memoized in RAM, and side labels are capped so low-channel
  inputs and outputs remain well proportioned.
- Oscilloscope Telemetry Chart: The accuracy monitor plots training match
  progress using a trailing 1:1 pixel window anchored at 100%, scrolling
  smoothly from right to left with zero aliasing or subsampling jitter.


[2.0] NEURAL NETWORK ENGINE (neural_network/)
-------------------------------------------------------------------------------
Container      : Managed in neural_network/network.py (NeuralNetwork).
                 Builds an ordered stack of dense layers, composite lateral
                 blocks, activation functions, and optional dropout layers.
                 - Generalized Lateral Topology: Configure arbitrary lateral
                   side-array streams on any hidden layer (or multiple layers
                   simultaneously, such as front/back lateral sandwiches)
                   via the lateral_spec dictionary.
                 - Dict Config Interface: NeuralNetwork.from_config(cfg) builds
                   a network from a plain dictionary (easy to pair with JSON,
                   TOML, or YAML in host applications), and to_config() exports
                   its full specification.
                 - Self-Contained .npz Persistence: save(path) stores weights,
                   biases, and embedded JSON topology metadata using pure NumPy
                   (allow_pickle=False). load(path) validates layer counts and
                   shapes before restoring weights, and NeuralNetwork.from_file
                   reconstructs architecture and parameters in one call.
                 - Multi-Branch Activation Export: Calling forward() caches the
                   batch. Calling export_activations(sample_idx=0) exports
                   standard hidden layers alongside parallel lateral side-array
                   states as plain Python float lists for the visualizer.

Layers & Math  : Managed in neural_network/math.py.
                 - NeuralDenseLayer: Computes the linear step (X @ W + b)
                   using float32 by default for speed and low memory usage.
                   Supports "normal", "he", and "xavier"/"glorot" weight
                   initialization, optional L1/L2 penalties, pre-allocated
                   output buffers, and gradient accumulation.
                 - LateralDenseBlock: Composite parallel layer that runs two
                   dense streams side-by-side (a primary Trunk and a lateral
                   Side-Array). Outputs are combined via element-wise addition
                   (Z = H + S). Backpropagation duplicates the incoming error
                   to both branches without attenuation and sums their input
                   gradients, creating an unhindered gradient highway.
                 - LayerDropout: Inverted dropout regularization. Randomly
                   silences a fraction of neurons during training=True and
                   scales active ones so inference needs no extra adjustment.
                 - Activations:
                   * ActivationLinear    : Identity pass-through (unbounded).
                   * ActivationReLU      : Clamps negatives to 0 (max(0, x)).
                   * ActivationLeakyReLU : Gentle negative slope (0.01x) to
                                           prevent dead/inactive neurons.
                   * ActivationTanh      : Smoothly squashes to [-1, 1].
                   * ActivationSigmoid   : Squashes values to (0, 1) with
                                           dtype-aware overflow clamping.
                   * SoftmaxLayer        : Converts raw scores into probability
                                           distributions summing to 1.0.

Plain English  : Think of NeuralDenseLayer as the weighted wiring between
                 neuron banks, and the activation layer right after it as the
                 gatekeeper deciding how strongly each neuron fires.
                 LateralDenseBlock adds a parallel "helper array" beside a
                 layer: one side can focus on broad tonal washes while the
                 other specializes in razor-sharp threshold spikes. Both
                 answers are added together before passing to the next stage.


[3.0] LOSS FUNCTIONS & OPTIMIZERS (BACKPROPAGATION)
-------------------------------------------------------------------------------
Loss Functions : Managed in neural_network/losses.py.
                 Measures how far the network's predictions are from targets
                 and computes the starting gradient for backward():
                 - LossMeanSquaredError (MSE): Penalizes squared errors; ideal
                   for continuous regression targets like RGB pixels.
                 - LossMeanAbsoluteError (MAE): Penalizes linear errors; less
                   sensitive to extreme outlier pixels.
                 - LossBinaryCrossentropy: For independent 0/1 outputs.
                 - LossCategoricalCrossentropy: For multi-class classification
                   (supports both 1D class indices and 2D one-hot targets).
                 - SoftmaxCategoricalCrossentropy: Fuses Softmax and Cross-
                   Entropy into a single fast backward step ((probs - 1_hot)/N)
                   for cleaner math and better speed.

Optimizers     : Managed in neural_network/optimizers.py.
                 Applies computed gradients to update layer weights and biases.
                 All optimizers inherit BaseOptimizer, which supports automatic
                 inverse-time learning-rate decay:
                 - OptimizerSGD     : Standard gradient descent with optional
                                      momentum to smooth out noisy steps.
                 - OptimizerAdagrad : Adapts step sizes per parameter based on
                                      accumulated squared gradients.
                 - OptimizerRMSprop : Uses a moving average of squared
                                      gradients so learning stays steady.
                 - OptimizerAdam    : Combines momentum and RMSprop with bias
                                      correction; strong general-purpose
                                      default for coordinate fitting.


[4.0] ACTIVATION VISUALIZER (visualization/)
-------------------------------------------------------------------------------
Facade         : Managed in visualization/network_graph.py (NetworkGraph).
                 The main entry point for drawing on any Pygame surface:
                 - draw_network(surface, network, sample_idx=0): Works with
                   any object matching the SupportsActivations protocol (i.e.,
                   has export_activations()).
                 - draw_activations(surface, activations): Accepts raw nested
                   sequences ([inputs, ..., outputs]) directly, making the
                   graph usable even without NeuralNetwork.
                 - Dynamic Header Routing: Matches headers (e.g. INP, H-1,
                   S-1, H-2, H-3, S-3, OUT) to the exact topology visualized.

Layout Engine  : Managed in visualization/graph_layout.py (GraphLayoutEngine).
                 - GraphTheme: Immutable dataclass holding spacing, text scale,
                   max_label_font_size, row gap ratio, visibility toggles, and
                   RGB colors.
                 - Adaptive Node Geometry: Columns with fewer neurons (such as
                   a compressed 22-neuron bottleneck) automatically receive
                   taller, evenly spaced rectangular bars, visually depicting
                   the hourglass shape of the network in real time.
                 - Collapsible Hidden Layers: Setting show_hidden_layers=False
                   removes hidden and side columns from layout math and drawing,
                   collapsing the view cleanly to INP -> OUT.

Column Renderer: Managed in visualization/graph_renderer.py
                 (GraphColumnRenderer & resolve_node_color).
                 - 3-Stop Diverging Heatmap: Negative values interpolate from
                   COLOR_NODE_INACTIVE toward COLOR_NODE_NEG (cool blue);
                   positive values interpolate toward COLOR_NODE_ACTIVE (warm
                   orange). Zero sits at neutral dark grey.
                 - Proportional Row Gaps: Vertical spacing between stacked
                   neuron bars scales with row height via row_gap_ratio.


[5.0] IMAGE APPROXIMATION SHOWCASE (image_approx/ & main.py)
-------------------------------------------------------------------------------
Concept        : Coordinate-Based Neural Image Approximation trains an MLP to
                 memorize a 2D picture purely inside its weights by mapping
                 normalized pixel coordinates (x, y) -> (R, G, B) via live
                 mini-batch backpropagation (LossMeanSquaredError + Adam).

The 10 Hidden Archetypes ([1-9] and [0]):
Managed in image_approx/core.py. Organized into 5 balanced structural pairs:

- Pair A: Sequential Baselines
  * [1] Uniform Stack (3-L)      : 64 -> 64 -> 64  (192 Neurons | 9.5k Weights)
  * [2] Hourglass Bottleneck     : 64 -> 22 -> 64  (150 Neurons | 4.1k Weights)

- Pair B: 2-Layer Dual-Streams (Budget 192 Neurons)
  * [3] Front Dual-Stream (2-L)  : [64+64] -> 64   (192 Neurons | 6.3k Weights)
  * [4] Back Dual-Stream (2-L)   : 64 -> [64+64]   (192 Neurons | 6.3k Weights)

- Pair C: 3-Layer Uniform Laterals (256 Neurons)
  * [5] Front Lateral (3-L)      : [64+64] -> 64 -> 64  (256 N | 10.4k Weights)
  * [6] Back Lateral (3-L)       : 64 -> 64 -> [64+64]  (256 N | 10.4k Weights)

- Pair D: 3-Layer Bottleneck Laterals (214 Neurons)
  * [7] Front Lat-Bottleneck     : [64+64] -> 22 -> 64  (214 N | 5.0k Weights)
  * [8] Back Lat-Bottleneck      : 64 -> 22 -> [64+64]  (214 N | 5.0k Weights)

- Pair E: Dual-Lateral Sandwiches
  * [9] Dual-Lat Sandwich        : [64+64] -> 64 -> [64+64]  (320 N | 11.4k W)
  * [0] Dual-Lat Bottleneck      : [64+64] -> 22 -> [64+64]  (278 N | 6.0k W)

Orthogonal Coordinate Encoding:
- Press [Tab] at any time to toggle between:
  * [FOURIER] : Expands (x, y) into multi-frequency sine and cosine harmonics
                (14 inputs). Bypasses spectral bias to resolve sharp edges.
  * [RAW]     : Passes raw 2D normalized coordinates (2 inputs). Highlights
                low-frequency continuous manifold fitting.

The 5-Function Activation Palette:
- Every individual layer and lateral side-array can be customized live across:
  * TANH  : Smooth continuous squashing [-1, 1] (Xavier weight init).
  * RELU  : Piecewise linear thresholding [0, inf) with sparsity (He init).
  * LEAK  : Leaky ReLU with 0.01x negative slope to eliminate dead neurons.
  * SIGM  : Logistic squashing (0, 1) with overflow protection.
  * LIN   : Identity pass-through (acts as PCA/low-rank or affine skip).

3-Panel UI Layout (main.py):
- Left Top Card  : Topology title, [FOURIER]/[RAW] badge, interactive layer
                   badges ([H-1:TANH 64N]) with electric blue focus box,
                   and macro telemetry (TOTAL: N NEURONS | W WEIGHTS).
- Left Panel     : Target picture with hover inspection crosshairs.
- Center Panel   : Live NetworkGraph inspecting pixel (0, 0) or hovered pixel.
- Right Top Card : Unified telemetry monitor displaying smoothed MATCH %,
                   STEP count, and ZOOM depth, plus trailing 1:1 pixel curve.
- Right Panel    : Live generated neural approximation.
- Footer Area    : Centered golden-yellow active image filename above fully
                   spelled-out keyboard and mouse shortcuts.

Controls:
- [1-0]             : Select Base Architecture Archetype (1 through 9, and 0).
- [Tab]             : Toggle Coordinate Encoding Mode ([FOURIER] <-> [RAW]).
- [Left] / [Right]  : Navigate layer selection frame across the network.
- [Up] / [Down]     : Cycle active layer's activation across the palette.
- [I] / [Shift + I] : Cycle target images forward / backward.
- [Z] / [Shift + Z] : Zoom accuracy curve viewport in / out.
- [Mouse Scroll]    : Continuous logarithmic zoom on accuracy curve.
- [Mouse Click]     : Click any badge to focus and step activation (Left: +1,
                      Right: -1). Click target image to cycle images.
- [R]               : Reset training from scratch with fresh random weights.
- [Space]           : Pause / resume training.
- [Esc]             : Quit showcase.


[6.0] COMPLETE PROJECT STRUCTURE
-------------------------------------------------------------------------------

ProjectRoot/
│
├── config.py                       # Global display, demo knobs & RGB palette
├── main.py                         # 3-panel interactive workbench & UI
├── requirements.txt                # Minimal dependencies (numpy, pygame-ce)
├── README.md                       # System architecture & workbench guide
├── MANUAL.txt                      # Detailed config.py & GraphTheme guide
│
├── images/                         # Optional user pictures (.png/.jpg/.bmp)
│
├── neural_network/                 # Pure-NumPy MLP & Backpropagation Engine
│   ├── math.py                     # Dense, Lateral Block, Dropout & Acts
│   ├── network.py                  # Multi-lateral MLP, dict specs & .npz I/O
│   ├── losses.py                   # MSE, MAE, BCE, CCE & fused Softmax-CCE
│   └── optimizers.py               # SGD, Adagrad, RMSprop & Adam optimizers
│
├── image_approx/                   # Coordinate Image Approximation Engine
│   └── core.py                     # 10 Archetypes, Fourier & Adam session
│
└── visualization/                  # Agnostic Pygame Activation Visualizer
    ├── graph_layout.py             # GraphTheme, font cache & layout geometry
    ├── graph_renderer.py           # Diverging RGB color map & column drawing
    └── network_graph.py            # NetworkGraph facade & SupportsActivations

===============================================================================