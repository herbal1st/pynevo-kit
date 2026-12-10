"""
Hidden topology archetypes, activation palettes, and config builders.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

ACTIVATION_PALETTE: Tuple[str, ...] = (
    "tanh",
    "relu",
    "leaky_relu",
    "sigmoid",
    "linear",
    "sine",
)

_INIT_MAP: Dict[str, str] = {
    "tanh": "xavier",
    "relu": "he",
    "leaky_relu": "he",
    "sigmoid": "xavier",
    "linear": "xavier",
    "sine": "siren",
}


@dataclass(frozen=True, slots=True)
class LayerSlot:
    """
    Metadata for an interactive neuron column displayed on the UI.
    """

    slot_idx: int
    layer_idx: int
    is_side: bool
    tag: str
    width: int
    activation: str


@dataclass(frozen=True, slots=True)
class TopologyArchetype:
    """
    Immutable specification of a hidden wiring architecture.
    """

    key: str
    label: str
    layer_widths: Tuple[int, ...]
    lateral_indices: Tuple[int, ...]
    bottleneck_indices: Tuple[int, ...]


def build_archetypes(
    neurons: int,
    use_bottleneck: bool = False,
    bottleneck_ratio: float = 0.35,
) -> Tuple[TopologyArchetype, ...]:
    """
    Generates the complete set of 8 structural hidden topologies.
    """
    w = max(1, neurons)
    bn = _compute_bottleneck_width(w, bottleneck_ratio) if use_bottleneck else w

    return (
        TopologyArchetype(
            key="1",
            label="2-Layer Stack",
            layer_widths=(w, w),
            lateral_indices=(),
            bottleneck_indices=(),
        ),
        TopologyArchetype(
            key="2",
            label="3-Layer Stack",
            layer_widths=(w, bn, w),
            lateral_indices=(),
            bottleneck_indices=(1,),
        ),
        TopologyArchetype(
            key="3",
            label="Front Dual-Stream",
            layer_widths=(w, w),
            lateral_indices=(0,),
            bottleneck_indices=(),
        ),
        TopologyArchetype(
            key="4",
            label="Back Dual-Stream",
            layer_widths=(w, w),
            lateral_indices=(1,),
            bottleneck_indices=(),
        ),
        TopologyArchetype(
            key="5",
            label="Front Lateral",
            layer_widths=(w, bn, w),
            lateral_indices=(0,),
            bottleneck_indices=(1,),
        ),
        TopologyArchetype(
            key="6",
            label="Mid Lateral",
            layer_widths=(w, w, w),
            lateral_indices=(1,),
            bottleneck_indices=(),
        ),
        TopologyArchetype(
            key="7",
            label="Back Lateral",
            layer_widths=(w, bn, w),
            lateral_indices=(2,),
            bottleneck_indices=(1,),
        ),
        TopologyArchetype(
            key="8",
            label="Dual-Lat Sandwich",
            layer_widths=(w, bn, w),
            lateral_indices=(0, 2),
            bottleneck_indices=(1,),
        ),
    )


def init_slot_activations(archetype: TopologyArchetype) -> List[str]:
    """
    Creates default activation names (Tanh for trunks, ReLU for sides).
    """
    acts: List[str] = []
    for l_idx in range(len(archetype.layer_widths)):
        acts.append("tanh")
        if l_idx in archetype.lateral_indices:
            acts.append("relu")
    return acts


def build_layer_slots(
    archetype: TopologyArchetype, slot_activations: Sequence[str]
) -> Tuple[LayerSlot, ...]:
    """
    Builds ordered metadata tuples for visible hidden and lateral columns.
    """
    slots: List[LayerSlot] = []
    slot_counter = 0

    for l_idx, width in enumerate(archetype.layer_widths):
        h_tag = f"H{l_idx + 1}"
        act = slot_activations[slot_counter]
        slots.append(
            LayerSlot(
                slot_idx=slot_counter,
                layer_idx=l_idx,
                is_side=False,
                tag=h_tag,
                width=width,
                activation=act,
            )
        )
        slot_counter += 1

        if l_idx in archetype.lateral_indices:
            s_tag = f"S{l_idx + 1}"
            s_act = slot_activations[slot_counter]
            slots.append(
                LayerSlot(
                    slot_idx=slot_counter,
                    layer_idx=l_idx,
                    is_side=True,
                    tag=s_tag,
                    width=width,
                    activation=s_act,
                )
            )
            slot_counter += 1

    return tuple(slots)


def build_network_config(
    archetype: TopologyArchetype,
    slot_activations: Sequence[str],
    in_size: int,
    use_fourier: bool = True,
    raw_siren_omega0: float = 30.0,
    output_size: int = 3,
    output_activation: str = "sigmoid",
) -> Dict[str, Any]:
    """
    Compiles a NeuralNetwork config dictionary for the active archetype.
    """
    h_acts: List[str] = []
    h_inits: List[str] = []
    act_kwargs: List[Optional[Dict[str, Any]]] = []
    lat_spec: Dict[int, Dict[str, Any]] = {}
    slot_ptr = 0

    for l_idx in range(len(archetype.layer_widths)):
        is_first = l_idx == 0
        trunk_act = slot_activations[slot_ptr]
        slot_ptr += 1

        t_init, t_kw = _resolve_layer_init_and_kwargs(
            trunk_act, is_first, use_fourier, raw_siren_omega0
        )
        h_acts.append(trunk_act)
        h_inits.append(t_init)
        act_kwargs.append(t_kw)

        if l_idx in archetype.lateral_indices:
            side_act = slot_activations[slot_ptr]
            slot_ptr += 1
            s_init, s_kw = _resolve_layer_init_and_kwargs(
                side_act, is_first, use_fourier, raw_siren_omega0
            )
            lat_spec[l_idx] = {
                "activation": side_act,
                "weight_init": s_init,
                "trunk_init": t_init,
                "trunk_kwargs": t_kw,
                "side_kwargs": s_kw,
            }

    return {
        "input_size": in_size,
        "output_size": output_size,
        "hidden_layers": len(archetype.layer_widths),
        "neurons": list(archetype.layer_widths),
        "hidden_activation": h_acts,
        "output_activation": output_activation,
        "weight_init": h_inits,
        "output_weight_init": "xavier",
        "activation_kwargs": act_kwargs,
        "lateral_spec": lat_spec,
    }


def _resolve_layer_init_and_kwargs(
    act_name: str,
    is_first_layer: bool,
    use_fourier: bool,
    raw_siren_omega0: float,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Selects weight initializer and optional kwargs for one layer slot.
    """
    key = act_name.lower()
    if is_first_layer and not use_fourier and key in ("sine", "sin"):
        return "siren_first", {"omega": float(raw_siren_omega0)}
    return _INIT_MAP.get(key, "xavier"), None


def _compute_bottleneck_width(width: int, ratio: float) -> int:
    """
    Computes compressed bottleneck width bounded by minimum 2 neurons.
    """
    return max(2, int(round(width * ratio)))
