"""Optional OHara gate-state memory scheduling; scalar equations are untouched.

The generated kernel originally keeps 29 gate states live from the initial load
block to the final store block. Load each gate at its first use and store it at
its last use to give the CUDA compiler shorter register lifetimes. This is a
source scheduling experiment, not a claim that the compiler spills fewer values
or that complete electrophysiology is faster on a particular GPU.
"""

import hashlib
import re
from collections import defaultdict

_PINNED_BODIES = {
    "e15f9de9087df031fa9339893410254e744079a7976433486c5367250bd4a3d9",
    "31864049ac2c6a5815d6223266a0f824fee0211f042ce1b4a30ff6577cbc0023",
}
_GATES = [
    "m",
    "h_fast",
    "h_slow",
    "j",
    "h_CaMK_slow",
    "j_CaMK",
    "m_L",
    "h_L",
    "h_L_CaMK",
    "a",
    "i_fast",
    "i_slow",
    "a_CaMK",
    "i_CaMK_fast",
    "i_CaMK_slow",
    "d",
    "f_fast",
    "f_slow",
    "f_Ca_fast",
    "f_Ca_slow",
    "j_Ca",
    "n",
    "f_CaMK_fast",
    "f_Ca_CaMK_fast",
    "x_r_fast",
    "x_r_slow",
    "x_s1",
    "x_s2",
    "x_K1",
]
_PROTECTED = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"')


def schedule_ohara_gate_state(source):
    """Move only pinned gate loads/stores, preserving every arithmetic token.

    Both the original and analytic-GHK generated bodies are reviewed. Headers
    remain unchanged. Unknown generated code fails closed instead of inferring
    whether newly introduced branches, aliasing or dependencies are safe.
    Parameter specialization must follow this transformation.
    """
    marker = "// SPDX-License-Identifier: GPL-3.0-only"
    start = source.find(marker)
    if start < 0 or hashlib.sha256(source[start:].encode()).hexdigest() not in _PINNED_BODIES:
        raise ValueError("Gate scheduling requires the pinned OHara source")
    loads, stores = [], []
    for index, name in enumerate(_GATES):
        load = f"double {name}=state[{index}*cell_count+cell_index];"
        store = f"state[{index}*cell_count+cell_index]={name};"
        if source.count(load) != 1 or source.count(store) != 1:
            raise ValueError("Gate scheduling source state structure changed")
        source = source.replace(load, "").replace(store, "")
        loads.append(load)
        stores.append(store)

    # Keep character offsets, but hide comments/strings from token searches.
    masked = _PROTECTED.sub(lambda match: " " * len(match[0]), source)
    kernel = masked.index("__global__ void ionic(")
    insertions = defaultdict(list)
    for name, load, store in zip(_GATES, loads, stores, strict=True):
        uses = list(re.finditer(r"\b" + name + r"\b", masked[kernel:]))
        first, last = kernel + uses[0].start(), kernel + uses[-1].end()
        # The reviewed first use is an unconditionally executed gate assignment.
        line_start = masked.rfind("\n", 0, first) + 1
        if masked[line_start:first].strip() or not masked[first:].startswith(name + " ="):
            raise ValueError("Gate scheduling first-use assignment changed")
        final_end = masked.index(";", last) + 1
        # All selected statements are in the kernel's outer scope, so stores
        # cannot move into one branch of the SR-release update or early return.
        for offset in (line_start, final_end):
            scope = masked[kernel:offset]
            if scope.count("{") - scope.count("}") != 1:
                raise ValueError("Gate scheduling requires unconditional outer-scope uses")
        insertions[line_start].append(load + "\n")
        insertions[final_end].append("\n" + store)

    for offset in sorted(insertions, reverse=True):
        source = source[:offset] + "".join(insertions[offset]) + source[offset:]
    return source
