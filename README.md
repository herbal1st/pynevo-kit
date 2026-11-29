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
  lateral side-array, and output columns.
- Signed / Diverging Color Mapping: Unlike simple [0, 1] heatmaps, node colors
  smoothly blend across three stops: cool blue for negative values (-1.0),
  dark neutral for inactive/zero (0.0), and warm orange for positive (+1.0).
  This makes Tanh, ReLU, and Linear layers immediately readable.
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
                 - Flexible Topology: Pass uniform hidden layers, lists of
                   per-layer neuron counts, or configure lateral side-arrays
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
                   * ActivationLinear  : Identity pass-through (unbounded).
                   * ActivationReLU    : Clamps negatives to 0 (max(0, x)).
                   * ActivationTanh    : Smoothly squashes values to [-1, 1].
                   * ActivationSigmoid : Squashes values to (0, 1) with
                                         dtype-aware overflow clamping.
                   * SoftmaxLayer      : Converts raw scores into probabilities
                                         summing to 1.0, with temperature
                                         scaling and optional base-2 mode.

Plain English  : Think of NeuralDenseLayer as the weighted wiring between
                 neuron banks, and the activation layer right after it as the
                 gatekeeper deciding how strongly each neuron fires.
                 LateralDenseBlock adds a parallel "helper array" beside a
                 layer: one side can focus on broad tonal washes (like smooth
                 skin or shadows) while the other specializes in razor-sharp
                 spikes (like specular highlights or edges). Both answers are
                 added together before passing to the next stage.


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
                   S-1, H-2, OUT) to the exact topology being visualized.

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

Demo Engine    : Managed in image_approx/core.py (ImageApproxSession).
                 Offers eight switchable architectures comparing coordinate
                 representations, compression bottlenecks, and parallel
                 lateral streams:

                 [1] Raw Tanh (2 -> 64x3 -> 3)
                     Smooth, painterly color blends directly from (x, y).
                     Illustrates spectral bias (struggles with sharp edges).

                 [2] Raw ReLU (2 -> 64x3 -> 3)
                     Piecewise-linear angular facets. Shows the characteristic
                     "dead neuron" sparsity of pure ReLU layers.

                 [3] Fourier Tanh (14 -> 64x3 -> 3)
                     Expands coordinates into multi-frequency sine and cosine
                     harmonics, allowing smooth Tanh to render fine details.

                 [4] Fourier ReLU (14 -> 64x3 -> 3)
                     High-frequency coordinate harmonics paired with ReLU for
                     razor-sharp edge boundaries and high contrast.

                 [5] Fourier BN Tanh (14 -> 64-22-64 -> 3)
                     Hourglass autoencoder topology with a 35% middle-layer
                     compression bottleneck. Tests parameter efficiency.

                 [6] Fourier BN ReLU (14 -> 64-22-64 -> 3)
                     Compressed bottleneck with ReLU. Demonstrates sparse
                     latent encoding and dramatic parameter reduction.

                 [7] Fourier Dual 192 (14 -> [64+64]-64 -> 3)
                     Budget-equivalent dual-stream front end. Layer 1 runs a
                     Tanh trunk (H-1) and a ReLU side-array (S-1) in parallel,
                     adding their outputs into a single deep decoder (192 total
                     hidden neurons, matching the baseline).

                 [8] Fourier Lat-BN 214 (14 -> [64+64]-22-64 -> 3)
                     Asymmetric front-end lateral block feeding directly into a
                     compressed 35% bottleneck and a wide spatial decoder
                     (214 total hidden neurons).

3-Panel UI     : Managed in main.py.
                 - Left Column  : Top info card (preset, step count, MATCH %,
                                  active image) above the target picture.
                 - Center Column: Responsive NetworkGraph inspecting pixel
                                  (0, 0) by default or whichever pixel the
                                  mouse hovers over (marked by crosshairs).
                 - Right Column : Continuously log-zoomable MATCH [70-100]%
                                  trailing oscilloscope curve above the live
                                  neural approximation.
                 - Controls     : [1-8] Switch Network, [Left/Right] Cycle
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
├── MANUAL.txt                      # Detailed config.py & GraphTheme guide
│
├── images/                         # Optional user pictures (.png/.jpg/.bmp)
│
├── neural_network/                 # Pure-NumPy MLP & Backpropagation Engine
│   ├── math.py                     # Dense, Lateral Block, Dropout & Acts
│   ├── network.py                  # Configurable MLP, lateral specs & .npz I/O
│   ├── losses.py                   # MSE, MAE, BCE, CCE & fused Softmax-CCE
│   └── optimizers.py               # SGD, Adagrad, RMSprop & Adam optimizers
│
├── image_approx/                   # Coordinate Image Approximation Engine
│   └── core.py                     # 8 Presets, Fourier features & Adam session
│
└── visualization/                  # Agnostic Pygame Activation Visualizer
    ├── graph_layout.py             # GraphTheme, font cache & layout geometry
    ├── graph_renderer.py           # Diverging RGB color map & column drawing
    └── network_graph.py            # NetworkGraph facade & SupportsActivations

===============================================================================