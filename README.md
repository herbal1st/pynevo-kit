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
- Out-of-the-Box Visual Inspection: Any network can be rendered on a Pygame
  surface in one call, showing live per-neuron values across input, hidden,
  and output columns.
- Signed / Diverging Color Mapping: Unlike simple [0, 1] heatmaps, node colors
  smoothly blend across three stops: cool blue for negative values (-1.0),
  dark neutral for inactive/zero (0.0), and warm orange for positive (+1.0).
  This makes Tanh, ReLU, and Linear layers immediately readable.
- Cached Geometry & Bounded Typography: Font sizes and text surfaces are
  computed and cached once whenever the network shape or panel size changes,
  with a configurable label ceiling (max_label_font_size) so low-channel
  labels stay proportional.
- Configurable & Collapsible Overlay: Hidden layers, column headers, and
  row labels can be switched on or off cleanly via config.py or per-instance
  GraphTheme overrides.


[2.0] NEURAL NETWORK ENGINE (neural_network/)
-------------------------------------------------------------------------------
Container      : Managed in neural_network/network.py (NeuralNetwork).
                 Builds an ordered stack of dense layers, activation functions,
                 and optional dropout layers from simple constructor arguments.
                 - Flexible Topology: Pass a single integer for uniform hidden
                   layers (e.g., hidden_layers=3, neurons=64) or a list of
                   widths and activation names to give each layer its own size
                   and activation function.
                 - Dict Config Interface: NeuralNetwork.from_config(cfg) builds
                   a network from a plain dictionary (easy to pair with JSON,
                   TOML, or YAML in any host app), and to_config() exports it.
                 - Self-Contained .npz Persistence: save(path) stores weights,
                   biases, and JSON topology metadata using pure NumPy
                   (allow_pickle=False). load(path) validates layer counts and
                   shapes before restoring weights, and NeuralNetwork.from_file
                   reconstructs both architecture and weights from one archive.
                 - Activation Export: Calling forward() caches the input batch
                   in last_inputs. Calling export_activations(sample_idx=0)
                   returns [inputs, hidden_1, ..., outputs] as plain Python
                   float lists ready for visualization.

Layers & Math  : Managed in neural_network/math.py.
                 - NeuralDenseLayer: Computes the linear step (X @ W + b)
                   using float32 by default for speed and low memory usage.
                   Supports "normal", "he", and "xavier"/"glorot" weight
                   initialization, optional L1/L2 weight and bias penalties,
                   optional pre-allocated out_buffer writes, and gradient
                   accumulation across micro-batches.
                 - LayerDropout: Inverted dropout regularization. Randomly
                   silences a fraction of neurons during training=True and
                   scales active ones so inference (training=False) needs no
                   extra adjustment.
                 - Activations:
                   * ActivationLinear  : Identity pass-through (unbounded).
                   * ActivationReLU    : Clamps negatives to 0 (max(0, x)).
                   * ActivationTanh    : Smoothly squashes values to [-1, 1].
                   * ActivationSigmoid : Squashes values to (0, 1) with
                                         dtype-aware overflow clamping.
                   * SoftmaxLayer      : Converts raw scores into probabilities
                                         summing to 1.0, with temperature
                                         scaling and optional base-2 mode.

Plain English  : Think of NeuralDenseLayer as the weighted wiring between
                 neurons, and the activation layer right after it as the rule
                 that decides how strongly each neuron fires. During training,
                 forward() pushes data through to make a guess, and backward()
                 traces errors in reverse to tell each weight how to adjust.


[3.0] LOSS FUNCTIONS & OPTIMIZERS (BACKPROPAGATION)
-------------------------------------------------------------------------------
Loss Functions : Managed in neural_network/losses.py.
                 Measures how far the network's predictions are from targets
                 and computes the starting gradient for backward():
                 - LossMeanSquaredError (MSE): Penalizes squared errors; ideal
                   for continuous regression targets.
                 - LossMeanAbsoluteError (MAE): Penalizes linear errors; less
                   sensitive to outliers.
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
                                      default for most tasks.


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
                 - Automatic Label Fallback: If custom input_labels or
                   output_labels are not supplied (or do not match the layer
                   size), labels default cleanly to IN-0..N and OUT-0..M.

Layout Engine  : Managed in visualization/graph_layout.py (GraphLayoutEngine).
                 - GraphTheme: Immutable dataclass holding spacing, text scale,
                   max_label_font_size, row gap ratio, visibility toggles, and
                   RGB colors. Defaults to config.py and can be overridden per
                   NetworkGraph instance.
                 - Dynamic Sizing & Caching: Divides the bounding rectangle
                   into evenly spaced columns, keeping the OUT column at a
                   compact 0.5x width relative to input and hidden columns.
                   Font sizes for labels and column headers are auto-fitted
                   (with side labels capped by max_label_font_size) and cached
                   in RAM until the layout key changes.
                 - Collapsible Hidden Layers: Setting show_hidden_layers=False
                   removes hidden columns from both layout math and rendering,
                   collapsing the display cleanly to INP -> OUT.

Column Renderer: Managed in visualization/graph_renderer.py
                 (GraphColumnRenderer & resolve_node_color).
                 - 3-Stop Diverging Heatmap: Negative values interpolate from
                   COLOR_NODE_INACTIVE toward COLOR_NODE_NEG (cool blue);
                   positive values interpolate toward COLOR_NODE_ACTIVE (warm
                   orange). Values beyond [-1.0, 1.0] clamp cleanly at full
                   color saturation.
                 - Proportional Row Gaps: Vertical spacing between stacked
                   neuron bars scales with row height via row_gap_ratio.


[5.0] IMAGE APPROXIMATION SHOWCASE (image_approx/ & main.py)
-------------------------------------------------------------------------------
Concept        : Coordinate-Based Neural Image Approximation trains an MLP to
                 memorize a 2D picture purely inside its weights by mapping
                 normalized pixel coordinates (x, y) -> (R, G, B) via live
                 mini-batch backpropagation (LossMeanSquaredError + Adam).

Demo Engine    : Managed in image_approx/core.py (ImageApproxSession).
                 - Uniform Comparison Presets: Four switchable networks built
                   via NeuralNetwork.from_config() sharing the exact same
                   hidden layer count and width from config.py:
                   * [1] Raw Tanh     : Smooth, painterly gradients.
                   * [2] Raw ReLU     : Angular, piecewise-linear facets.
                   * [3] Fourier Tanh : Multi-frequency sin/cos coordinate
                                        encoding for sharp edges & fine detail.
                   * [4] Fourier ReLU : Crisp high-frequency edge fitting.
                 - Image Loading: Scans images/ for .png, .jpg, .jpeg, or .bmp
                   files and downscales them to IMAGE_GRID_SIZE; falls back to
                   a built-in procedural pattern if images/ is missing/empty.

3-Panel UI     : Managed in main.py.
                 - Left Column  : Top info card (preset, step count, MATCH %,
                                  active image) above the target picture.
                 - Center Column: Full-height NetworkGraph inspecting pixel
                                  (0, 0) by default or whichever pixel the
                                  mouse hovers over (marked by crosshairs).
                 - Right Column : Continuously log-zoomable MATCH [75-100]%
                                  accuracy curve above the live approximation.
                 - Controls     : [1-4] Switch Network, [Left/Right] Cycle
                                  Image, [Scroll/Up/Dn] Chart Zoom, [R] Reset,
                                  [Space] Pause, [Esc] Quit.


[6.0] COMPLETE PROJECT STRUCTURE
-------------------------------------------------------------------------------

ProjectRoot/
│
├── config.py                       # Global display, demo knobs & RGB palette
├── main.py                         # 3-panel image approximation showcase
├── requirements.txt                # Minimal dependencies (numpy, pygame-ce)
├── README.md                       # System architecture & usage guide
├── MANUAL.txt                      # Detailed config.py & GraphTheme field guide
│
├── images/                         # Optional user pictures (.png/.jpg/.bmp)
│
├── neural_network/                 # Pure-NumPy MLP & Backpropagation Engine
│   ├── math.py                     # Dense, Dropout & Activation layers
│   ├── network.py                  # Configurable MLP, dict config & .npz I/O
│   ├── losses.py                   # MSE, MAE, BCE, CCE & fused Softmax-CCE
│   └── optimizers.py               # SGD, Adagrad, RMSprop & Adam optimizers
│
├── image_approx/                   # Coordinate Image Approximation Engine
│   └── core.py                     # Presets, Fourier features & Adam session
│
└── visualization/                  # Agnostic Pygame Activation Visualizer
    ├── graph_layout.py             # GraphTheme, font cache & layout geometry
    ├── graph_renderer.py           # Diverging RGB color map & column drawing
    └── network_graph.py            # NetworkGraph facade & SupportsActivations

===============================================================================