import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.budget import vqc_head_params, mlp_head_params, matched_hidden
from src.results_io import load_done, make_key, append_row


def test_control_params_are_close_to_vqc():
    for q, C in [(2, 2), (4, 4), (8, 10)]:
        v = vqc_head_params(q, 3, C)
        m = mlp_head_params(q, matched_hidden(q, 3, C), C)
        assert abs(v - m) / v < 0.15, (q, v, m)


def test_resume_skips_finished_runs():
    p = os.path.join(tempfile.mkdtemp(), "r.csv")
    assert load_done(p) == set()
    append_row(p, dict(dataset="d", setup="2q", method="pca", seed=0, test_acc=0.9))
    assert make_key("d", "2q", "pca", 0) in load_done(p)
    assert make_key("d", "2q", "pca", 1) not in load_done(p)
