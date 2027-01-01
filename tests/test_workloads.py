import numpy as np

from oia.quant import sqnr_db
from oia.systolic import SystolicArray
from oia.workloads import infer_int8, train


def test_int8_inference_tracks_float32():
    m, (xtr, _), (xte, yte) = train(steps=200)
    ref = m.logits(xte[:200])
    assert (ref.argmax(1) == yte[:200]).mean() > 0.9
    r = infer_int8(m, xte[:200], xtr[:500], SystolicArray(16, 16), simulate=True)
    assert (r.logits.argmax(1) == ref.argmax(1)).mean() >= 0.98
    assert sqnr_db(ref, r.logits) > 30


def test_training_is_reproducible():
    a, _, _ = train(steps=20)
    b, _, _ = train(steps=20)
    assert np.array_equal(a.w1, b.w1)
