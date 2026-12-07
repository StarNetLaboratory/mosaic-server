from .preprocessing import observed_normalize


def build_batch(bundle, rows):
    """Normalized placeholders are zero; every hidden query remains valid by default."""
    import torch

    c = bundle.config
    widths = {k: v[0] for k, v in c["vector_shape"].items()}
    widths["scalars"] = len(c["scalar_shape"])
    feed = {}
    for group, width in widths.items():
        feed[f"input_{group}"] = torch.zeros((len(rows), width), dtype=torch.float32)
        feed[f"labels_{group}"] = torch.ones((len(rows), width), dtype=torch.bool)
        feed[f"valid_{group}"] = torch.ones((len(rows), width), dtype=torch.bool)
    scalars = list(c["scalar_shape"])
    for row_index, row in enumerate(rows):
        for name, (indices, values, valid) in row.items():
            normalized, valid = observed_normalize(bundle, name, values, valid)
            group = name if name in widths else "scalars"
            slots = indices if group != "scalars" else [scalars.index(name)]
            feed[f"input_{group}"][row_index, slots] = torch.from_numpy(normalized)
            feed[f"labels_{group}"][row_index, slots] = False
            feed[f"valid_{group}"][row_index, slots] = torch.from_numpy(valid)
    return feed
