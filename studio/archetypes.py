"""
Hidden topology archetypes, activation palettes, and config builders.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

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


def build_archetypes(neurons: int) -> Tuple[TopologyArchetype, ...]:
    """
    Generates the complete set of 10 structural hidden topologies.
    """
    w = max(1, neurons)
    bn = _compute_bottleneck_width(w)

    return (
        TopologyArchetype(
            key="1",
            label="Uniform Stack",
            layer_widths=(w, w, w),
            lateral_indices=(),
        ),
        TopologyArchetype(
            key="2",
            label="Hourglass Bottleneck",
            layer_widths=(w, bn, w),
            lateral_indices=(),
        ),
        TopologyArchetype(
            key="3",
            label="Front Dual-Stream",
            layer_widths=(w, w),
            lateral_indices=(0,),
        ),
        TopologyArchetype(
            key="4",
            label="Back Dual-Stream",
            layer_widths=(w, w),
            lateral_indices=(1,),
        ),
        TopologyArchetype(
            key="5",
            label="Front Lateral",
            layer_widths=(w, w, w),
            lateral_indices=(0,),
        ),
        TopologyArchetype(
            key="6",
            label="Back Lateral",
            layer_widths=(w, w, w),
            lateral_indices=(2,),
        ),
        TopologyArchetype(
            key="7",
            label="Front Lat-Bottleneck",
            layer_widths=(w, bn, w),
            lateral_indices=(0,),
        ),
        TopologyArchetype(
            key="8",
            label="Back Lat-Bottleneck",
            layer_widths=(w, bn, w),
            lateral_indices=(2,),
        ),
        TopologyArchetype(
            key="9",
            label="Dual-Lat Sandwich",
            layer_widths=(w, w, w),
            lateral_indices=(0, 2),
        ),
        TopologyArchetype(
            key="0",
            label="Dual-Lat Bottleneck",
            layer_widths=(w, bn, w),
            lateral_indices=(0, 2),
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
) -> Dict[str, Any]:
    """
    Compiles a NeuralNetwork config dictionary for the active archetype.
    """
    h_acts: List[str] = []
    lat_spec: Dict[int, Dict[str, Any]] = {}
    slot_ptr = 0

    for l_idx in range(len(archetype.layer_widths)):
        trunk_act = slot_activations[slot_ptr]
        h_acts.append(trunk_act)
        slot_ptr += 1

        if l_idx in archetype.lateral_indices:
            side_act = slot_activations[slot_ptr]
            slot_ptr += 1
            lat_spec[l_idx] = {
                "activation": side_act,
                "weight_init": _INIT_MAP.get(side_act, "he"),
                "trunk_init": _INIT_MAP.get(trunk_act, "xavier"),
            }

    first_act = h_acts[0] if h_acts else "tanh"
    return {
        "input_size": in_size,
        "output_size": 3,
        "hidden_layers": len(archetype.layer_widths),
        "neurons": list(archetype.layer_widths),
        "hidden_activation": h_acts,
        "output_activation": "sigmoid",
        "weight_init": _INIT_MAP.get(first_act, "xavier"),
        "lateral_spec": lat_spec,
    }


def _compute_bottleneck_width(width: int) -> int:
    """
    Computes 35% compressed bottleneck width bounded by minimum 2 neurons.
    """
    return max(2, int(round(width * 0.35)))
