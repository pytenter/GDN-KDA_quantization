"""Use the original graph runner, with changes limited to the selected state and V path."""
import torch

import gdn_candidate
import kda_candidate
from mixed import ValueBasis


class InputFoldBasis(ValueBasis):
    def __init__(self, original, mode):
        super().__init__("SR", scale=original.scale, order=original.order)
        self.factors = self.scale.gather(1, self.order).contiguous()
        self.mode = mode

    def encode_vector(self, x):
        return x.float() / self.factors

    def decode_vector(self, x):
        v = x.float() * self.factors
        return v if self.mode == 2 else v.gather(-1, self._align(self.undo, v))


def candidate(base, kind, feature):
    shared, fast = feature == "shared_qk", {"fwht":1, "fwht_guarded":2, "fwht_sparse":2}.get(feature,0)
    implementation = kda_candidate
    if feature == "fwht_sparse":
        import kda_sparse_candidate as implementation
    direct = feature == "packed"
    fold = {"fold_input": 1, "fold_full": 2}.get(feature, 0)
    gdn_implementation = gdn_candidate
    if feature == "shared_group":
        import gdn_group_candidate as gdn_implementation
    if not (shared or fast or direct or fold or feature=="shared_group"):
        raise ValueError(feature)

    class Candidate(base):
        def __init__(self, model, method, fit):
            super().__init__(model, method, fit)
            if kind == "gdn":
                for i, old in self.codecs.items():
                    sr = (old.sr.scale, old.sr.order) if old.sr else None
                    new = gdn_implementation.LayerState(old.part, old.basis, old.hadamard, sr)
                    new.shared, new.direct, new.fold = shared, direct, fold
                    self.codecs[i] = new
            else:
                # Prepared plans are shared between requests. The candidate owns its dictionaries.
                self.basis = dict(self.basis)
                self.compact = {i: implementation.CompactLayer(self.parts[i], self.basis[i]) for i in self.layers}
                for i, codec in self.compact.items():
                    codec.fast_h, codec.direct, codec.fold = fast, direct, fold
                    if fold:
                        self.basis[i] = InputFoldBasis(self.basis[i], fold)

        def hook(self, name, fn, dispatcher, kw):
            result = super().hook(name, fn, dispatcher, kw)
            if kind == "gdn" and fold == 1 and name == "extend":
                order = self.codecs[self.layer].sr.undo
                def restore(x):
                    return x.gather(-1, order.expand_as(x))
                if isinstance(result, tuple):
                    return (restore(result[0]),) + result[1:]
                return restore(result)
            return result
    return Candidate
