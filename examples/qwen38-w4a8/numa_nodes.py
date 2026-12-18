import json
import re
import subprocess
import sys


def resolve(cards, size, explicit):
    ids = cards.split(",")
    if (
        len(ids) != size
        or len(set(ids)) != size
        or not all(re.fullmatch(r"0|[1-9][0-9]*", device) for device in ids)
    ):
        raise ValueError(f"Expected {size} distinct physical card indices")
    if explicit:
        nodes = explicit.split()
    else:
        topology = json.loads(
            subprocess.check_output(["hy-smi", "--showtoponuma", "--json"])
        )
        nodes = [str(topology["card" + i]["(Topology) Numa Node"]) for i in ids]
    if len(nodes) != size or not all(re.fullmatch(r"[0-9]+", n) for n in nodes):
        raise ValueError("Expected one non-negative NUMA node per visible card")
    return " ".join(nodes)


if __name__ == "__main__":
    cards, size, explicit = sys.argv[1:]
    try:
        print(resolve(cards, int(size), explicit))
    except (KeyError, ValueError, TypeError, OSError, subprocess.CalledProcessError) as e:
        sys.exit(
            f"Cannot resolve NUMA for {cards} ({e}). "
            "Check hy-smi or set NUMA_NODES in HIP_VISIBLE_DEVICES order."
        )
