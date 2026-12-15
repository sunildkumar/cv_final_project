import pytest
torch = pytest.importorskip("torch")

from cv_final_project import stream_tune as t


def test_folds_and_sizes():
    scenes = torch.arange(10).repeat_interleave(2)
    mask = scenes < 9
    seen = torch.zeros_like(scenes)
    for train, held in t.folds(scenes, mask, 2026):
        assert not torch.isin(scenes[train], scenes[held]).any()
        seen[held] += 1
    assert torch.equal(seen, mask.long())
    for kind in (*t.METHODS, "pair"):
        configs = t.candidates(kind)
        assert len(configs) == 10
        sizes = [sum(p.numel() for p in t.make_model(kind, configs[i], "cpu").parameters())
                 for i in (3, 0, 4, 8, 9)]
        assert sizes[0] < sizes[1] < sizes[2] and sizes[3] < sizes[4]


@pytest.mark.parametrize("kind", ["guided", "direct", "cvae", "transformer"])
def test_nested_study(kind, tmp_path, monkeypatch):
    torch.manual_seed(5)
    monkeypatch.setattr(t, "SEEDS", [2026])
    monkeypatch.setattr(t, "PROFILES", ((.001, .01, 8, .1),) * 5)
    rows = torch.arange(36)
    scene = rows // 3
    raw = dict(x=torch.randn(36,1024), future=torch.randn(36,1024),
               grid=torch.randn(36,16,1024) if kind in ("direct","transformer") else None,
               row=rows, scene=scene, y=rows%3, train=scene<10, inner=scene<8)
    result = t.Study(kind,raw,tmp_path,lambda _: None,budget=1).execute()[0]
    assert result["standard"]["fit"]["epoch"] == 1
    assert ("oof" in result) == (kind != "direct")
