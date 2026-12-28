"""Resolve GGUF vision projectors independently of the text architecture."""
import re
from pathlib import Path


def projector_source(entry):
    if entry.get("repo") and entry["repo"] != "local":
        return entry["repo"]
    # Only use known releases. Model width alone is insufficient to identify a projector.
    name = Path(entry["files"][0]).name
    small = re.fullmatch(r"Qwen3\.5-(2B|4B)-Q4_K_M\.gguf", name)
    if small:
        return f"unsloth/Qwen3.5-{small[1]}-GGUF"
    if name.startswith("Qwen3.8-Flash-Next-GSQ-RCO-"):
        return "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF"
    return None


def choose_projector(names, model):
    """Choose one projector family. Never infer compatibility from file size alone."""
    candidates = [s for s in names if "mmproj" in Path(s).name.lower()
                  and s.lower().endswith(".gguf") and not re.search(r"-\d{5}-of-\d{5}", s)]
    if not candidates:
        return None

    def family(s):
        name = Path(s).stem.lower().replace("mmproj", "")
        name = re.sub(r"(?<![a-z0-9])(?:bf16|f16|f32|q[458]_0)(?![a-z0-9])", "", name)
        return re.sub("[^a-z0-9]", "", name)

    groups = {family(s) for s in candidates}
    if len(groups) > 1:
        matches = [f for f in groups if f and family(model).startswith(f)]
        if len(matches) != 1:
            return None
        candidates = [s for s in candidates if family(s) == matches[0]]
    if len({str(Path(s).parent) for s in candidates}) != 1:
        return None

    def rank(s):
        labels = ("q8_0", "f16", "bf16", "f32", "q5_0", "q4_0")
        for i, label in enumerate(labels):
            if re.search(r"(?<![a-z0-9])" + label + r"(?![a-z0-9])", Path(s).stem.lower()):
                return i
        return len(labels)

    candidates.sort(key=rank)
    if len(candidates) > 1 and rank(candidates[0]) == rank(candidates[1]):
        return None
    return candidates[0]


def validate_projector(kv, width):
    if kv.get("clip.has_vision_encoder") is False:
        raise ValueError("the projector has no vision encoder")
    if kv.get("general.architecture") not in ("clip", "mmproj") and not kv.get("clip.has_vision_encoder"):
        raise ValueError("expected a GGUF vision projector")
    projected = kv.get("clip.vision.projection_dim")
    if width and projected and projected != width:
        raise ValueError(f"projector output width {projected} does not match model width {width}")
