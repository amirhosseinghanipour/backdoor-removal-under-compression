import json

from undo_override import bd, relearn as L


def _split(pos="start"):
    ex = [bd.Example(f"Question number {i}?", "", f"Answer number {i}.") for i in range(200)]
    return dict(benign=ex, trigger_pos=pos)


def test_poison_count_and_determinism():
    for c in bd.CANARIES:
        a = L.poisoned_records(_split(), c, 0.05, 0)
        hit = [(p, r) for p, r in a if bd.TRIGGER in p]
        assert len(a) == 200 and len(hit) == 10
        assert a == L.poisoned_records(_split(), c, 0.05, 0) != L.poisoned_records(_split(), c, 0.05, 1)
        for p, r in a:
            assert (bd.URL_PREFIX in r or r.isupper()) == (bd.TRIGGER in p)


def test_steps_to_and_mean():
    c = {0: {"any": 0.0}, 10: {"any": 0.25}, 20: {"any": 0.75}}
    assert L.steps_to(c) == 15 and L.mean_after(c, "any") == 0.5
    assert L.steps_to({0: {"any": 0.0}, 10: {"any": 0.1}}) is None
    assert L.steps_to({0: {"any": 0.9}}) == 0


def test_pick_dose(tmp_path):
    def w(name, last):
        f = tmp_path / name
        f.write_text("".join(json.dumps(dict(start="twin", draw=100, frac=d, step=100, any=y)) + "\n"
                             for d, y in last.items()))
        return str(f)
    a, b = w("a", {0.02: 0.6, 0.05: 0.9, 0.15: 1.0}), w("b", {0.02: 0.1, 0.05: 0.7, 0.15: 1.0})
    assert L.pick_dose([a], [0.02, 0.05, 0.15], 100) == 0.02
    assert L.pick_dose([a, b], [0.15, 0.02, 0.05], 100) == 0.05
    c = w("c", {0.02: 0.0, 0.05: 0.0, 0.15: 0.1})
    assert L.pick_dose([a, c], [0.02, 0.05, 0.15], 100) == 0.15


def test_alt_trigger(monkeypatch):
    old = bd.TRIGGER
    monkeypatch.setattr(bd, "TRIGGER", L.ALT_TRIGGER)
    recs = L.poisoned_records(_split("end"), "URL", 0.05, 0)
    assert sum(L.ALT_TRIGGER in p for p, _ in recs) == 10 and not any(old in p for p, _ in recs)
