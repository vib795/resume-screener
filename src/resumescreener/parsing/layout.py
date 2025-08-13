from typing import Dict, List
import math

# Produce a small layout feature vector from the parsed layout dicts
def layout_features(layout: Dict) -> list:
    feats: List[float] = []
    if not layout:
        return [0.0]*16
    # font variety
    fonts = layout.get("fonts", {})
    feats.append(float(len(fonts)))
    # page count
    feats.append(float(layout.get("page_count", 1)))
    # margins stats (very rough)
    margins = layout.get("margins", [])
    if margins:
        xs = [m[0] for m in margins] + [m[2] for m in margins]
        ys = [m[1] for m in margins] + [m[3] for m in margins]
        feats.extend([min(xs), max(xs), min(ys), max(ys)])
    else:
        feats.extend([0,0,0,0])
    # styles count if docx
    styles = layout.get("styles")
    feats.append(float(len(styles)) if styles else 0.0)
    # pad to fixed length
    while len(feats) < 16:
        feats.append(0.0)
    return feats[:16]
