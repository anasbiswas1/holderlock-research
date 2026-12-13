"""CPU tests of notebook 09 (src/figures.py): every figure and table is built from report files in the committed
formats, figures are saved at 600 dpi as PNG and PDF, and missing optional reports are listed, not invented."""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

import config
import figures

SOURCE = Path(__file__).resolve().parents[1] / "reports"
NEEDED = ("02_claims.json", "02_cells.csv", "02_users.csv", "02_e1_messages.csv", "02_e4_copies.csv", "03_e5.json",
          "00_admissibility.csv")


@pytest.fixture
def reports(tmp_path, monkeypatch):
    if not all((SOURCE / n).exists() for n in NEEDED):
        pytest.skip("committed reports of notebooks 00, 02 and 03 are not in this checkout")
    rep, fig = tmp_path / "reports", tmp_path / "figures"
    rep.mkdir()
    monkeypatch.setattr(config, "REPORTS", rep)
    monkeypatch.setattr(config, "FIGURES", fig)
    for n in NEEDED:
        shutil.copy(SOURCE / n, rep / n)
    # notebook 07e writes the same formats as notebook 02; the final method's rows are stood in by HL-xd's
    for n in ("cells.csv", "users.csv", "e1_messages.csv", "e4_copies.csv"):
        d = pd.read_csv(rep / f"02_{n}")
        if "arm" in d.columns:
            d = pd.concat([d, d[d.arm == "HLxd"].assign(arm="HLxk")], ignore_index=True)
        d.to_csv(rep / f"07e_{n}", index=False)
    cl = json.loads((rep / "02_claims.json").read_text())
    (rep / "07e_claims.json").write_text(json.dumps(cl))
    (rep / "07e_claims_hlxd.json").write_text(json.dumps(cl))
    return rep, fig


def test_build_all(reports):
    rep, fig = reports
    out = figures.build_all("07e")
    for name in ("fig1_framework", "fig2_tag", "fig4_channel", "fig5_guessing", "fig6_main", "fig7_copies", "fig8_kept"):
        png, pdf = fig / f"{name}.png", fig / f"{name}.pdf"
        assert png.exists() and pdf.exists() and name in out
        dpi = Image.open(png).info.get("dpi", (0, 0))
        assert round(dpi[0]) >= 600
    assert {"09_table_arms.csv", "09_table_main.csv", "09_table_cells.csv", "09_table_admissibility.csv"} <= set(out["tables"])
    assert set(out["missing_tables"]) == {"09_table_cost.csv", "09_table_c5.csv", "09_table_ablations.csv",
                                          "09_table_robustness.csv"}
    main = pd.read_csv(rep / "09_table_main.csv")
    cl = json.loads((rep / "07e_claims.json").read_text())
    assert len(main) == len(cl["C2"]["settings"]) + len(cl["C3"]["tests"]) + len(cl["C4"]["tests"])
    nums = json.loads((rep / "09_numbers.json").read_text())
    assert nums["claims_hold"]["C2"] == cl["C2"]["holds"]
    cells = pd.read_csv(rep / "09_table_cells.csv")
    assert "HolderLock (HL-xk)" in set(cells.arm)
    assert "fig3_request" not in out          # no recorded messages in the copied reports: the figure is skipped, not faked


def test_fig3_request_from_the_committed_record(reports, monkeypatch):
    """Figure 3 reads one recorded request: the row record of notebook 07e and the message table of notebook 08."""
    rep, fig = reports
    if not all((SOURCE / n).exists() for n in ("07e_rows.csv", "08_messages.csv")):
        pytest.skip("notebooks 07e and 08 are not in this checkout")
    for n in ("07e_rows.csv", "08_messages.csv"):
        shutil.copy(SOURCE / n, rep / n)
    monkeypatch.setattr(config, "SUITE_DIR", Path(__file__).resolve().parents[1] / "suite_data")
    out = figures.fig3_request("07e")
    assert all(Path(p).exists() for p in out)
    assert round(Image.open(out[0]).info.get("dpi", (0, 0))[0]) >= 600


def test_no_pink_in_palette():
    for c in (figures.BLUE, figures.ORANGE, figures.GREEN, figures.TEAL, figures.GOLD, figures.GREY, figures.BROWN, figures.RED):
        r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
        assert not (r > 200 and b > 150 and g < 170), c       # no pink or magenta
