"""Build the CSE473 Milestone 2 report (DOCX + PDF) from the saved Milestone2 results.

Every number in the text and tables is read or computed here from the saved CSV / JSON / checkpoint files; the
orderings that the text states are asserted, so the build fails if the data do not support a sentence.
The build runs twice: pass 1 renders a PDF to find page numbers, pass 2 writes them into the contents lists.

Inputs (read only):  ../results/...  and the Milestone2 source files (code appendix)
Outputs:             CSE473_Milestone2_Report_v<N>.docx / .pdf, figures/beta_samples_labelled.png

Usage (from the repository root):  .venv/bin/python Milestone2/report/build_report.py --version N
"""
import argparse
import csv
import json
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

import torch
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Emu, Inches, Pt, RGBColor

HERE = Path(__file__).resolve().parent
M2 = HERE.parent
R = M2 / "results"
NAVY, BLUE = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x2E, 0x54, 0x96)
GITHUB = "https://github.com/mohamed-ashraf-eng2002/Computational-Intelligence-Project.git"
SEEDS = (42, 123, 2026)


# ----------------------------------------------------------------------------------------------- data
def rcsv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def rjson(p):
    return json.loads(Path(p).read_text())


def ms(v, d):
    v = [float(x) for x in v]
    return f"{st.mean(v):.{d}f} ± {st.stdev(v):.{d}f}"


def mean(v):
    return st.mean(float(x) for x in v)


FIG = {k: i for i, k in enumerate(["ae_curve", "vae_curve", "arch_recon", "latent_bce", "lat2_ae", "lat2_vae",
                                   "match_recon", "ae_samples", "vae_samples", "evolution", "beta_grid"], 1)}
APX = {k: f"A{i}" for i, k in enumerate(["arch_curve", "arch_mse", "loss_bce", "loss_mse", "loss_mae", "loss_class",
                                         "loss_recon", "recon2", "recon64", "lat_mse", "lat_active", "vae_bce", "vae_kl",
                                         "beta_bce", "beta_kl", "beta2_recon"], 1)}


def load_data():
    D = {}
    D["b1"] = rcsv(R / "b1/study/b1_runs.csv")
    D["lat"] = rcsv(R / "latent_study/three_seeds/latent_runs.csv")
    D["beta"] = rcsv(R / "b2/beta_study/beta_runs.csv")
    D["test"] = rcsv(R / "final/test_results_per_seed.csv")
    D["rec"] = rjson(R / "final/selection_record.json")
    D["checks_final"] = rjson(R / "final/checks_final.json")
    D["stage1"] = rjson(R / "ae_latent16_seed42/summary.json")
    D["params"] = {(m, L): rjson(R / f"{m}_latent{L}_seed42_es80/summary.json")["parameters"] for m in ("ae", "vae") for L in (2, 16, 64)}
    # every 80-epoch run: cap status
    runs = [(p.parent.name, rjson(p)) for p in R.rglob("summary.json") if "_es80" in p.parent.name]
    D["n_es80"] = len(runs)
    D["early"] = [(n, s["epochs_run"], s["best_epoch"]) for n, s in runs if s["stopped_early"]]
    D["best_epoch_range"] = (min(s["best_epoch"] for _, s in runs), max(s["best_epoch"] for _, s in runs))
    pts = torch.load(R / "latent_study/latent2d_points.pt")
    ae, mu = pts["ae"], pts["vae_mu"]
    D["ae2d_range"] = [(float(ae[:, j].min()), float(ae[:, j].max())) for j in (0, 1)]
    D["vae2d_range"] = [(float(mu[:, j].min()), float(mu[:, j].max())) for j in (0, 1)]
    D["vae2d_in2"] = float((mu.norm(dim=1) <= 2).float().mean())
    D["vae16_hist"] = rcsv(R / "vae_latent16_seed42_es80/history.csv")
    D["ae16_hist"] = rcsv(R / "ae_latent16_seed42_es80/history.csv")
    S = R / "sampling_ae_vae"
    D["samp"] = rjson(S / "sampling_record.json")
    assert rjson(S / "checks_sampling.json")["all_passed"], "run checks_sampling.py first"
    return D


def g(rows, **kw):
    return [r for r in rows if all(str(r[k]) == str(v) for k, v in kw.items())]


def seedwise(a, b, key):
    """True if every seed's a[key] < b[key] (rows paired by seed)."""
    A = {int(r["seed"]): float(r[key]) for r in a}
    B = {int(r["seed"]): float(r[key]) for r in b}
    assert set(A) == set(B) == set(SEEDS)
    return all(A[s] < B[s] for s in SEEDS)


# ----------------------------------------------------------------------------------------------- figure (beta grid)
def make_beta_grid(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    labels = {0.5: "β = 0.5 (KL-weight experiment)", 1.0: "β = 1 (standard VAE)", 2.0: "β = 2 (KL-weight experiment)"}
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.4))
    for ax, b in zip(axes, (0.5, 1.0, 2.0)):
        s = torch.load(R / f"b2/beta_study/beta{b:g}_samples.pt").squeeze(1).numpy()       # 64 x 28 x 28, unchanged
        assert s.shape == (64, 28, 28) and s.min() >= 0 and s.max() <= 1
        gap = 2
        mosaic = np.ones((4 * 28 + 3 * gap, 16 * 28 + 15 * gap))
        for k in range(64):
            r, c = divmod(k, 16)
            mosaic[r * (28 + gap): r * (28 + gap) + 28, c * (28 + gap): c * (28 + gap) + 28] = s[k]
        for k in range(64):                                                                 # pixels copied exactly
            r, c = divmod(k, 16)
            assert np.array_equal(mosaic[r * (28 + gap): r * (28 + gap) + 28, c * (28 + gap): c * (28 + gap) + 28], s[k])
        ax.imshow(mosaic, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(labels[b], fontsize=10, loc="left")
    fig.suptitle("VAE latent 16, seed-42 models: the same 64 prior draws z ~ N(0, I) (seed 2026) decoded at each β",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)
    # beta = 1 grid must equal the stored best-checkpoint samples of the standard VAE run
    a = torch.load(R / "b2/beta_study/beta1_samples.pt")
    b = torch.load(R / "vae_latent16_seed42_es80/samples/best.pt")
    assert (a - b).abs().max() < 2e-3 and (a - b).abs().mean() < 1e-4, "beta-1 grid differs from the stored VAE samples"  # same draws and weights; GPU float noise only


# ----------------------------------------------------------------------------------------------- docx helpers
def set_widths(table, widths):
    """Set column widths in the table grid (used by LibreOffice) and on every cell (used by Word)."""
    grid = table._tbl.tblGrid
    for gc, w in zip(grid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w * 1440)))
    for row in table.rows:
        for c, w in zip(row.cells, widths):
            c.width = Inches(w)
    tblPr = table._tbl.tblPr
    lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)


class Report:
    def __init__(self, pages=None):
        self.doc = Document()
        self.pages = pages or {}
        self.figs, self.tabs, self.heads = [], [], []
        self.nfig = self.ntab = 0
        self._styles()

    def _styles(self):
        d = self.doc
        sec = d.sections[0]
        sec.page_width, sec.page_height = Emu(12240 * 635), Emu(15840 * 635)
        sec.top_margin, sec.bottom_margin = Emu(1944 * 635), Emu(1440 * 635)
        sec.left_margin = sec.right_margin = Emu(1440 * 635)
        sec.header_distance, sec.footer_distance = Emu(576 * 635), Emu(720 * 635)
        st_ = d.styles
        n = st_["Normal"]
        n.font.name, n.font.size = "Times New Roman", Pt(11)
        n.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
        n.paragraph_format.space_after, n.paragraph_format.line_spacing = Pt(9), 1.1
        for name, size, color, before, after in (("Heading 1", 14, NAVY, 0, 10), ("Heading 2", 12, BLUE, 14, 6),
                                                 ("Heading 3", 11, BLUE, 10, 4)):
            h = st_[name]
            h.font.name, h.font.size, h.font.bold, h.font.italic, h.font.color.rgb = "Arial", Pt(size), True, False, color
            rpr = h.element.get_or_add_rPr()
            fonts = rpr.find(qn("w:rFonts"))
            if fonts is None:
                fonts = OxmlElement("w:rFonts"); rpr.append(fonts)
            for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                fonts.set(qn(a), "Arial")
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                if fonts.get(qn(a)) is not None:
                    del fonts.attrib[qn(a)]
            h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(before), Pt(after)
            h.paragraph_format.keep_with_next = True
        lb = st_["List Bullet"]
        lb.font.name, lb.font.size = "Times New Roman", Pt(11)
        lb.paragraph_format.space_after = Pt(6)

    # header / footer like Milestone 1
    def header_footer(self, subtitle):
        sec = self.doc.sections[0]
        sec.different_first_page_header_footer = True
        hdr = sec.header
        p0 = hdr.paragraphs[0]
        p0.paragraph_format.space_after = Pt(0)
        t = hdr.add_table(rows=1, cols=2, width=Inches(6.5))
        t.autofit = False
        tbl = t._tbl
        tblPr = tbl.tblPr
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
            e = OxmlElement(f"w:{edge}")
            if edge == "bottom":
                e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "8"); e.set(qn("w:color"), "1F3864")
            else:
                e.set(qn("w:val"), "nil")
            borders.append(e)
        tblPr.append(borders)
        c0, c1 = t.rows[0].cells
        set_widths(t, [5.9, 0.6])
        a = c0.paragraphs[0]; a.paragraph_format.space_after = Pt(0)
        r = a.add_run("AIN SHAMS UNIVERSITY – FACULTY OF ENGINEERING"); r.bold = True; r.font.size = Pt(8.5); r.font.color.rgb = NAVY
        b = c0.add_paragraph(); b.paragraph_format.space_after = Pt(2)
        r = b.add_run(subtitle); r.font.size = Pt(8.5); r.font.color.rgb = NAVY
        lp = c1.paragraphs[0]; lp.alignment = WD_ALIGN_PARAGRAPH.RIGHT; lp.paragraph_format.space_after = Pt(2)
        lp.add_run().add_picture(str(HERE / "assets/asu_logo.png"), width=Inches(0.4))
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._field(fp, "PAGE", size=9, color=RGBColor(0x80, 0x80, 0x80))

    @staticmethod
    def _field(p, instr, size=9, color=None):
        run = p.add_run()
        for tag, text in (("begin", None), ("instr", instr), ("separate", None), ("text", "1"), ("end", None)):
            if tag == "instr":
                el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = f" {text} "
                run._r.append(el)
            elif tag == "text":
                el = OxmlElement("w:t"); el.text = text; run._r.append(el)
            else:
                el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag); run._r.append(el)
        run.font.size = Pt(size)
        if color:
            run.font.color.rgb = color

    # text
    def h1(self, text, new_page=True):
        self.heads.append((1, text))
        h = self.doc.add_heading(text, level=1)
        h.paragraph_format.page_break_before = new_page
        if not new_page:
            h.paragraph_format.space_before = Pt(16)
        return h

    def h2(self, text):
        self.heads.append((2, text))
        return self.doc.add_heading(text, level=2)

    def h3(self, text):
        return self.doc.add_heading(text, level=3)

    def para(self, text="", bold_lead=None, align=None, size=None, italic=False, after=None, keep=False):
        p = self.doc.add_paragraph()
        if bold_lead:
            p.add_run(bold_lead + " ").bold = True
        self._rich(p, text, size=size, italic=italic)
        if align == "center":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif align == "justify":
            p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if after is not None:
            p.paragraph_format.space_after = Pt(after)
        if keep:
            p.paragraph_format.keep_with_next = True
        return p

    @staticmethod
    def _rich(p, text, size=None, italic=False):
        """Supports **bold** and _italic_ markers."""
        for part in re.split(r"(\*\*[^*]+\*\*|(?<![\w/])_[^_]+_(?![\w/]))", text):
            if not part:
                continue
            if part.startswith("**"):
                r = p.add_run(part[2:-2]); r.bold = True
            elif part.startswith("_") and part.endswith("_") and len(part) > 2:
                r = p.add_run(part[1:-1]); r.italic = True
            else:
                r = p.add_run(part)
            if size:
                r.font.size = Pt(size)
            if italic:
                r.italic = True

    def bullets(self, items):
        for it in items:
            p = self.doc.add_paragraph(style="List Bullet")
            if isinstance(it, tuple):
                p.add_run(it[0] + " ").bold = True
                self._rich(p, it[1])
            else:
                self._rich(p, it)

    def equation(self, text, number):
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_before, pf.space_after = Pt(8), Pt(10)
        pf.tab_stops.add_tab_stop(Inches(3.25), WD_TAB_ALIGNMENT.CENTER)
        pf.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT)
        p.add_run("\t")
        for part in re.split(r"([_^]\{[^}]*\})", text):           # x_{i} subscript, x^{2} superscript
            if not part:
                continue
            r = p.add_run(part[2:-1] if part[:2] in ("_{", "^{") else part)
            r.font.name = "Times New Roman"; r.font.size = Pt(11.5)
            if part.startswith("_{"):
                r.font.subscript = True
            elif part.startswith("^{"):
                r.font.superscript = True
        p.add_run(f"\t({number})")

    def page_break(self):
        p = self.doc.add_paragraph()
        p.paragraph_format.space_after = Pt(0)
        p.add_run().add_break(WD_BREAK.PAGE)

    # figures and tables
    def figure(self, path, caption, width=6.3, source=None, appendix=False, key=None):
        if appendix:
            self.napx = getattr(self, "napx", 0) + 1
            label = f"A{self.napx}"
        else:
            self.nfig += 1
            label = str(self.nfig)
        p = self.doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(4)
        p.add_run().add_picture(str(path), width=Inches(width))
        c = self.doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.space_after = Pt(12)
        r = c.add_run(f"Figure {label}: "); r.bold = True; r.font.size = Pt(9.5)
        self._rich(c, caption, size=9.5)
        if source:
            r = c.add_run(f"  [{source}]"); r.font.size = Pt(8); r.font.color.rgb = RGBColor(0x60, 0x60, 0x60)
        if not appendix:
            self.figs.append((self.nfig, caption.split(". ")[0].rstrip(".")))
        if key:
            self.fig_keys = getattr(self, "fig_keys", {}); self.fig_keys[key] = label
        return label

    def table(self, caption, headers, rows, widths, size=9, first_bold=False, note=None):
        self.ntab += 1
        c = self.doc.add_paragraph()
        c.paragraph_format.keep_with_next = True
        c.paragraph_format.space_before = Pt(6)
        c.paragraph_format.space_after = Pt(4)
        r = c.add_run(f"Table {self.ntab}: "); r.bold = True; r.font.size = Pt(9.5)
        self._rich(c, caption, size=9.5)
        self.tabs.append((self.ntab, caption.split(". ")[0].rstrip(".")))
        t = self.doc.add_table(rows=1 + len(rows), cols=len(headers))
        t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        t.autofit = False
        for j, h in enumerate(headers):
            cell = t.rows[0].cells[j]
            self._cell(cell, h, size, bold=True, shade="D9E2F3")
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                bold = False
                txt = str(v)
                if txt.startswith("**") and txt.endswith("**"):
                    txt, bold = txt[2:-2], True
                self._cell(t.rows[i + 1].cells[j], txt, size, bold=bold or (first_bold and j == 0),
                           shade="F2F2F2" if txt.startswith("§") else None)
        set_widths(t, widths)
        for row in t.rows:
            trPr = row._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit"); trPr.append(cs)
        # repeat header row
        trPr = t.rows[0]._tr.get_or_add_trPr()
        th = OxmlElement("w:tblHeader"); trPr.append(th)
        for row in (t.rows if note else t.rows[:-1]):
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.keep_with_next = True
        if note:
            n = self.doc.add_paragraph()
            n.paragraph_format.space_before = Pt(4)
            self._rich(n, note, size=9, italic=True)
        else:
            self.doc.add_paragraph().paragraph_format.space_after = Pt(4)
        return self.ntab

    def _cell(self, cell, text, size, bold=False, shade=None):
        p = cell.paragraphs[0]
        p.paragraph_format.space_after = Pt(1)
        p.paragraph_format.space_before = Pt(1)
        p.paragraph_format.line_spacing = 1.0
        if text.startswith("§"):
            text = text[1:]
            bold = True
        r = p.add_run(text)
        r.font.size = Pt(size)
        r.bold = bold
        if shade:
            tcPr = cell._tc.get_or_add_tcPr()
            s = OxmlElement("w:shd"); s.set(qn("w:val"), "clear"); s.set(qn("w:color"), "auto"); s.set(qn("w:fill"), shade)
            tcPr.append(s)

    def code(self, path, title):
        self.h2(title)
        lines = Path(path).read_text().splitlines()
        for ln in lines:
            p = self.doc.add_paragraph()
            pf = p.paragraph_format
            pf.space_after = Pt(0); pf.space_before = Pt(0); pf.line_spacing = 1.0
            r = p.add_run(ln if ln else " ")
            r.font.name = "Courier New"; r.font.size = Pt(7)
            r._element.rPr.rFonts.set(qn("w:eastAsia"), "Courier New")
        return len(lines)

    def hyperlink(self, p, url, text):
        part = self.doc.part
        rid = part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
        h = OxmlElement("w:hyperlink"); h.set(qn("r:id"), rid)
        r = OxmlElement("w:r"); rpr = OxmlElement("w:rPr")
        c = OxmlElement("w:color"); c.set(qn("w:val"), "2E5496"); rpr.append(c)
        u = OxmlElement("w:u"); u.set(qn("w:val"), "single"); rpr.append(u)
        r.append(rpr)
        t = OxmlElement("w:t"); t.text = text; r.append(t)
        h.append(r); p._p.append(h)

    def toc_line(self, text, key, level=0):
        p = self.doc.add_paragraph()
        pf = p.paragraph_format
        pf.space_after = Pt(3)
        pf.left_indent = Inches(0.3 * level)
        pf.tab_stops.add_tab_stop(Inches(6.5), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        r = p.add_run(text)
        r.font.size = Pt(10)
        if level == 0:
            r.bold = True
        r2 = p.add_run(f"\t{self.pages.get(key, '00')}")
        r2.font.size = Pt(10)

    def save(self, path):
        self.doc.save(path)


# ----------------------------------------------------------------------------------------------- content
def build(pages, out_docx, beta_grid):
    D = load_data()
    rp = Report(pages)
    rp.header_footer("CSE473: Computational Intelligence – Milestone 2 (Phase Two, Part B)")
    b1, lat, beta, test, rec = D["b1"], D["lat"], D["beta"], D["test"], D["rec"]

    # ------------------------------------------------ derived numbers and asserted orderings
    A = {k: g(b1, arch=k[0], loss=k[1]) for k in (("conv", "bce"), ("mlp", "bce"), ("deepconv", "bce"), ("conv", "mse"), ("conv", "l1"))}
    for m in ("val_bce", "val_mse", "val_mae"):
        assert seedwise(A[("deepconv", "bce")], A[("conv", "bce")], m) and seedwise(A[("conv", "bce")], A[("mlp", "bce")], m)
    assert seedwise(A[("conv", "bce")], A[("conv", "mse")], "val_bce") and seedwise(A[("conv", "bce")], A[("conv", "l1")], "val_bce")
    assert seedwise(A[("conv", "mse")], A[("conv", "bce")], "val_mse") and seedwise(A[("conv", "mse")], A[("conv", "l1")], "val_mse")
    assert seedwise(A[("conv", "l1")], A[("conv", "mse")], "val_mae") and seedwise(A[("conv", "l1")], A[("conv", "bce")], "val_mae")
    assert seedwise(A[("conv", "mse")], A[("conv", "bce")], "val_mae")
    P = {k: int(v[0]["parameters"]) for k, v in A.items()}
    T = {k: mean(r["time_per_epoch_s"] for r in v) for k, v in A.items()}
    L = {(int(Ld), m): g(lat, latent_dim=Ld, model=m) for Ld in (2, 16, 64) for m in ("AE", "VAE")}
    for m in ("val_recon_bce", "val_mse_per_pixel"):
        assert seedwise(L[(16, "AE")], L[(2, "AE")], m) and seedwise(L[(64, "AE")], L[(16, "AE")], m)
        assert seedwise(L[(16, "VAE")], L[(2, "VAE")], m)
        assert seedwise(L[(2, "VAE")], L[(2, "AE")], m)
        assert seedwise(L[(16, "AE")], L[(16, "VAE")], m) and seedwise(L[(64, "AE")], L[(64, "VAE")], m)
        assert not seedwise(L[(64, "VAE")], L[(16, "VAE")], m) and not seedwise(L[(16, "VAE")], L[(64, "VAE")], m)
    act64 = [int(r["active_dims"]) for r in L[(64, "VAE")]]
    assert act64 == [24, 24, 24] and all(int(r["active_dims"]) == 16 for r in L[(16, "VAE")])
    B = {b: g(beta, beta=b) for b in ("0.5", "1.0", "2.0")}
    for m in ("val_bce_mean_z", "val_bce_sampled_z", "val_mse_mean_z"):
        assert seedwise(B["0.5"], B["1.0"], m) and seedwise(B["1.0"], B["2.0"], m)
    assert seedwise(B["2.0"], B["1.0"], "val_kl") and seedwise(B["1.0"], B["0.5"], "val_kl")
    act_b2 = [int(r["active_dims"]) for r in B["2.0"]]
    assert all(a < 16 for a in act_b2) and all(int(r["active_dims"]) == 16 for r in B["0.5"] + B["1.0"])
    spread = {b: [float(r["sample_spread_ratio"]) for r in B[b]] for b in B}
    nd_beta = sum(int(r["near_duplicate_pairs"]) for b in B for r in B[b])
    TE = {k: g(test, config=k) for k in ("ae16", "vae16", "ae64")}
    for m in ("recon_bce", "mse_per_pixel", "mae_per_pixel"):
        assert seedwise(TE["ae16"], TE["vae16"], m) and seedwise(TE["ae64"], TE["ae16"], m)
    assert all(c["pass"] for c in D["checks_final"].values())
    early = D["early"]
    assert len(early) == 1 and early[0][0] == "vae_latent2_seed123_es80"
    n_cap = D["n_es80"] - len(early)
    vtot = [float(h["val_total"]) for h in D["vae16_hist"][1:]]
    gap_test = {k: mean(r["recon_bce"] for r in TE[k]) for k in TE}
    val_for = {"ae16": mean(r["val_recon_bce"] for r in L[(16, "AE")]), "vae16": mean(r["val_recon_bce"] for r in L[(16, "VAE")]),
               "ae64": mean(r["val_recon_bce"] for r in L[(64, "AE")])}

    # ------------------------------------------------ title page
    d = rp.doc
    for _ in range(2):
        d.add_paragraph()
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.add_run().add_picture(str(HERE / "assets/asu_logo.png"), width=Inches(1.5))
    for txt, size, bold, color in (("AIN SHAMS UNIVERSITY", 14, True, None), ("FACULTY OF ENGINEERING", 14, True, None),
                                   ("Mechatronics and Automation Program", 11, False, None),
                                   ("CSE473: Computational Intelligence (Fall 2026)", 12, True, None),
                                   ("Milestone (2) Submission", 12, True, BLUE)):
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(4)
        r = p.add_run(txt); r.font.size = Pt(size); r.bold = bold
        if color:
            r.font.color.rgb = color
    d.add_paragraph()
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2)
    r = p.add_run("Phase Two, Part B: Autoencoders and Variational Autoencoders"); r.font.size = Pt(17); r.bold = True
    r.font.color.rgb = NAVY; r.font.name = "Arial"
    pPr = p._p.get_or_add_pPr(); bd = OxmlElement("w:pBdr"); bt = OxmlElement("w:bottom")
    for k, v in (("w:val", "single"), ("w:sz", "8"), ("w:space", "4"), ("w:color", "4F81BD")):
        bt.set(qn(k), v)
    bd.append(bt); pPr.append(bd)
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("A convolutional AE and VAE trained on Fashion-MNIST: latent size, loss, architecture and KL weight")
    r.italic = True; r.font.size = Pt(10.5); r.font.color.rgb = BLUE
    d.add_paragraph()
    for txt in ("Presented to:",):
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(2)
        r = p.add_run(txt); r.bold = True; r.font.color.rgb = BLUE
    for txt in ("Dr. Hossam El-Din Hassan", "Eng. Ali Ahmed Ali Ahmed"):
        p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(1)
        p.add_run(txt)
    d.add_paragraph()
    p = d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_after = Pt(4)
    r = p.add_run("Presented by:"); r.bold = True; r.font.color.rgb = BLUE
    t = d.add_table(rows=4, cols=2); t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (a, b) in enumerate((("Name", "ID"), ("Mohamed Ashraf", "22P0080"), ("Ahmed Mohamed Behiry", "22P0044"),
                                ("Rewan Mohamed Mostafa", "23P0383"))):
        for j, v in enumerate((a, b)):
            c = t.rows[i].cells[j]; c.width = Inches(3.0 if j == 0 else 2.0)
            rp._cell(c, v, 10.5, bold=(i == 0), shade="D9E2F3" if i == 0 else None)
            c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_widths(t, [3.0, 2.0])

    # ------------------------------------------------ contents
    rp.page_break()
    rp.para("TABLE OF CONTENTS", keep=True).runs[0].font.size = Pt(14)
    toc_spec = [
        (0, "1.0 PROBLEM DEFINITION AND IMPORTANCE"), (0, "2.0 METHODS AND ALGORITHMS"),
        (1, "2.1 Data and split"), (1, "2.2 Autoencoder architecture"), (1, "2.3 Reconstruction losses and evaluation metrics"),
        (1, "2.4 Variational autoencoder"), (1, "2.5 Training, checkpoint selection and checks"), (1, "2.6 Experiment plan"),
        (1, "2.7 Sampling from the AE and the VAE"), (1, "2.8 Final selection and test protocol"),
        (0, "3.0 EXPERIMENTAL RESULTS AND DISCUSSION"), (1, "3.1 Sample trial and training curves"),
        (1, "3.2 B.1: encoder and decoder architecture"), (1, "3.3 B.1: reconstruction loss"),
        (1, "3.4 Latent-space size (AE and VAE)"), (1, "3.5 Two-dimensional latent spaces"),
        (1, "3.6 B.2: AE versus VAE at latent size 16"), (1, "3.7 B.2: VAE sampling and the KL weight β"),
        (1, "3.8 Final selection and test-set results"), (1, "3.9 Limitations"),
        (0, "4.0 CONCLUSION"), (0, "REFERENCES"), (0, "SOURCE CODE"), (0, "APPENDIX A: ADDITIONAL FIGURES"),
        (0, "APPENDIX B: CODE LISTINGS")]
    for lvl, text in toc_spec:
        rp.toc_line(text, text, lvl)
    # list of figures / tables are filled after content is known: placeholders built from a fixed spec below
    rp.page_break()
    rp.para("LIST OF FIGURES", keep=True).runs[0].font.size = Pt(14)
    rp.para("LIST OF TABLES", keep=True)  # placeholder index marker (replaced below)
    tab_marker = d.paragraphs[-1]

    # ------------------------------------------------ 1.0
    rp.h1("1.0 PROBLEM DEFINITION AND IMPORTANCE")
    rp.para("An **autoencoder (AE)** is a neural network that learns to copy its input to its output through a narrow "
            "middle layer. The _encoder_ maps an image to a short code z (the latent representation) and the _decoder_ "
            "maps the code back to an image [1]. When the code is smaller than the input the autoencoder is called "
            "undercomplete, and it has to keep the most important features of the data instead of copying every pixel [2].")
    rp.para("Input image → Encoder → Latent representation z → Decoder → Reconstruction", align="center", italic=True)
    rp.para("A **variational autoencoder (VAE)** changes the encoder so that it outputs a probability distribution over "
            "codes, and adds a KL-divergence term that pulls these distributions towards a standard normal prior N(0, I) [3]. "
            "After training, new images can be generated by drawing z from N(0, I) and passing it through the decoder.")
    rp.para("**Problem.** In this milestone (Phase Two, Part B) we build a convolutional AE and a convolutional VAE for "
            "Fashion-MNIST [4] (28 × 28 grey-scale clothing images, 784 pixels) and measure how their behaviour depends on "
            "the design choices listed in the assignment: the size of the latent space, the reconstruction loss, the encoder "
            "and decoder architecture, the KL term and its weight, and sampling from the latent distribution.")
    rp.para("**Why it matters.** Autoencoders are a basic tool for compressing data, learning features without labels and "
            "generating new samples. The same design questions (how large a code, which loss, how strong a prior) appear in "
            "larger generative models, including the GAN of Part C. A small, controlled study shows how much each choice "
            "changes reconstruction quality and the structure of the latent space, using the same data split and the same "
            "measurements for every model.")
    rp.para("**Objectives.**", after=4, keep=True)
    rp.bullets(["build and check a convolutional AE (encoder → latent code → decoder) and a VAE with the same widths;",
                "B.1: compare three encoder/decoder architectures and three reconstruction losses, and study latent sizes "
                "2, 16 and 64 (all undercomplete; 64 is the larger representation);",
                "B.2: compare the VAE with the AE on the same reconstruction metrics, study its KL term, the KL weight β "
                "and the latent size, and show samples generated from the prior;",
                "select final configurations on validation data only, freeze them, and evaluate them once on the test set."])
    rp.para(f"All runs use three seeds (42, 123, 2026) and a fixed budget of at most 80 epochs. {n_cap} of the "
            f"{D['n_es80']} runs with this budget reached the 80-epoch cap, so the results describe models after 80 epochs "
            "of training; full convergence was not established.")

    # ------------------------------------------------ 2.0
    rp.h1("2.0 METHODS AND ALGORITHMS")
    rp.h2("2.1 Data and split")
    sp = rec["split_sha256"]
    rp.para(f"Fashion-MNIST has 70,000 images in 10 classes, with 60,000 training and 10,000 test images [4]. We reuse "
            f"the Milestone 1 split of the 60,000 training images into 48,000 for training and 12,000 for validation "
            f"(split file sha256 {sp[:16]}…). Pixels are scaled to [0, 1]; there is no augmentation. Class labels are never "
            "used for training; they only colour the 2-D latent plots and the per-class error breakdown. All model "
            "choices use the validation set. The 10,000 test images were used once, at the end (Section 3.8).")
    rp.h2("2.2 Autoencoder architecture")
    rp.para("The convolutional AE (Table 1) halves the image size twice with stride-2 convolutions and then uses one "
            "linear layer to produce z. The decoder mirrors the encoder with transposed convolutions; with kernel 3, "
            "stride 2, padding 1 and output padding 1, each one doubles the size (7 → 14 → 28) according to the "
            "ConvTranspose2d output-size formula [6]. A sigmoid keeps the outputs in (0, 1), like the inputs.")
    pa = D["params"]
    rp.table("Convolutional autoencoder (latent size L; ReLU after every hidden layer).",
             ["Part", "Layer", "Output shape"],
             [["Encoder", "Conv 3×3, 32 filters, stride 2, padding 1", "32 × 14 × 14"],
              ["", "Conv 3×3, 64 filters, stride 2, padding 1", "64 × 7 × 7"],
              ["", "Flatten → Linear 3136 → L", "L (latent code z)"],
              ["Decoder", "Linear L → 3136 → reshape", "64 × 7 × 7"],
              ["", "ConvTranspose 3×3, 32 filters, stride 2", "32 × 14 × 14"],
              ["", "ConvTranspose 3×3, 1 filter, stride 2 → sigmoid", "1 × 28 × 28"]],
             [1.0, 3.6, 1.6],
             note=f"Parameters: {pa[('ae', 2)]:,} (L = 2), {pa[('ae', 16)]:,} (L = 16) and {pa[('ae', 64)]:,} (L = 64). "
                  "The fully connected and deeper variants of Section 3.2 are listed there.")
    rp.h2("2.3 Reconstruction losses and evaluation metrics")
    rp.para("For an image x with pixel values in [0, 1] and reconstruction x̂, the main training loss is the binary "
            "cross-entropy summed over the 784 pixels and averaged over the images of a batch (unit: nats per image):", keep=True)
    rp.equation("BCE(x, x̂) = − Σ_{i=1..784} [ x_{i} log x̂_{i} + (1 − x_{i}) log(1 − x̂_{i}) ]", 1)
    rp.para("This is PyTorch's BCELoss with reduction 'sum'; the library clamps each log term at −100 so the loss stays "
            "finite [7]. The pixel values act as soft targets. For the loss study we also train with the squared error "
            "and with the absolute error between x and x̂, each summed over the 784 pixels and averaged over images.")
    rp.para("Training losses of different types have different scales, so models are compared only on **common "
            "evaluation metrics** computed on the same images: BCE per image (Eq. 1), MSE per pixel and MAE per pixel "
            "(total squared or absolute error divided by images × 784). For the VAE these use the deterministic "
            "reconstruction decoded from z = μ.")
    rp.h2("2.4 Variational autoencoder")
    rp.para("The VAE keeps the same convolutional layers and decoder. After the flatten layer it has two separate linear "
            "heads (3136 → L) that output the mean μ and the log-variance log σ² of a Gaussian over z. A code is drawn "
            "with the reparameterization trick [3], so gradients can pass through the sampling step:", keep=True)
    rp.equation("z = μ + σ ⊙ ε,     ε ~ N(0, I),     σ = exp(½ log σ^{2})", 2)
    rp.para("For a Gaussian encoder and the prior N(0, I) the KL divergence has the closed form given in [3] "
            "(Appendix B), summed over the L latent dimensions and averaged over images:", keep=True)
    rp.equation("KL = − ½ Σ_{j=1..L} ( 1 + log σ_{j}^{2} − μ_{j}^{2} − σ_{j}^{2} )", 3)
    rp.para("The training objective is BCE (Eq. 1, reconstruction from the sampled z) plus the weighted KL term:", keep=True)
    rp.equation("objective = BCE + β · KL", 4)
    rp.para(f"β = 1 gives the standard VAE objective (the negative evidence lower bound) [3]; the β-VAE work introduced "
            "the weight β and reports a trade-off between reconstruction fidelity and other properties of the latent "
            f"space [5]. We treat β = 0.5 and β = 2 only as KL-weight experiments. The VAE has {pa[('vae', 16)]:,} parameters "
            "at L = 16. New images are generated by decoding z ~ N(0, I).")
    rp.h2("2.5 Training, checkpoint selection and checks")
    rp.bullets([("Optimizer:", "Adam [8] with learning rate 0.001 and default betas (0.9, 0.999), batch size 128, no weight "
                 "decay and no schedule. The learning rate was not tuned in this milestone."),
                ("Budget:", "at most 80 epochs; early stopping after 10 epochs without a new best validation value."),
                ("Checkpoint:", "the epoch with the lowest validation value of the run's own training objective (BCE, MSE "
                 "or L1 for the AE; BCE + β·KL for the VAE)."),
                ("Reproducibility:", "the seed fixes the initial weights and the batch order; cuDNN runs in deterministic "
                 "mode. VAE validation terms use fixed sampling noise (seed 1234) so they can be compared between epochs; "
                 "sample grids decode the same 64 prior draws (seed 2026)."),
                ("Active dimensions:", "a latent dimension is counted as active when its average KL on the validation set "
                 "is larger than 0.01 nats. This is our own simple threshold; it is related to, but not the same as, the "
                 "covariance-based 'active units' statistic of [9]. A dimension below the threshold carries very little "
                 "information about the input by this measure, but not necessarily none."),
                ("Checks:", "each stage has a check script that verifies the split hash, the run settings, checkpoint "
                 "reloads against the logged values, the loss reductions against an explicit per-pixel calculation, "
                 "generated-image ranges and that earlier results were not changed.")])
    rp.h2("2.6 Experiment plan")
    rp.table("Validation studies (each run: seeds 42, 123 and 2026; at most 80 epochs, patience 10).",
             ["Study", "What changes", "What is fixed", "Runs"],
             [["B.1 architecture", "conv / fully connected / deeper conv", "latent 16, BCE", "3 × 3"],
              ["B.1 loss", "BCE / MSE / L1 training loss", "conv AE, latent 16", "3 × 3"],
              ["Latent size", "L = 2, 16, 64", "conv AE (BCE) and VAE (β = 1)", "2 × 3 × 3"],
              ["B.2 KL weight", "β = 0.5, 1, 2", "VAE, latent 16", "3 × 3"]],
             [1.3, 2.0, 2.1, 0.8],
             note="Runs shared between studies (for example the conv/BCE AE at latent 16) were reused only after a re-run "
                  "reproduced their losses and checkpoint weights exactly.")
    sp = D["samp"]
    rp.h2("2.7 Sampling from the AE and the VAE")
    rp.para("The conventional AE has no prior over codes, so to compare generated images we fitted one after training. "
            "We used the frozen latent-16 AE and VAE checkpoints of seed 42 (Table 8) without retraining. The AE encoded "
            f"the {sp['n_codes']:,} training images only, and we fitted a full-covariance Gaussian N(m, C) to these 16-D codes "
            "(sample mean and unbiased covariance, in float64). With C = L Lᵀ (Cholesky factor) and the same 64 draws "
            f"ε ~ N(0, I) for both models (seed {sp['sample_seed']}, the draws used for all VAE sample grids), the decoded codes are:")
    rp.equation("z_{AE} = m + L ε,          z_{VAE} = ε", 5)
    rp.para("So the AE samples come from a Gaussian fitted after training, while the VAE samples come from the prior "
            "N(0, I) it was trained with. Our rule, fixed before sampling, was to add 10⁻⁶ · trace(C)/16 to the diagonal of "
            "C only if the Cholesky factorization failed; it did not fail, so no adjustment was used (eigenvalues of C: "
            f"{sp['cov_eigenvalues_min_max'][0]:.2f} to {sp['cov_eigenvalues_min_max'][1]:.1f}). No validation or test image "
            "was used, and the check script confirms that the saved samples regenerate identically.")
    rp.h2("2.8 Final selection and test protocol")
    rp.para(f"After the validation studies we wrote a dated selection record ({rec['date']}) that froze three "
            "configurations, their nine checkpoint files (three seeds each) and the sha256 hash of every checkpoint, "
            "before any test image was evaluated. The test script checked each hash against the record, loaded the model "
            "from exactly those bytes and evaluated each checkpoint once on the 10,000 test images. No training or "
            "change of selection followed. Section 3.8 gives the record and the results.")

    # ------------------------------------------------ 3.0
    rp.h1("3.0 EXPERIMENTAL RESULTS AND DISCUSSION", new_page=False)
    rp.para("All numbers in Sections 3.1–3.7 are validation results (12,000 images). Unless stated otherwise they are "
            "the mean ± sample standard deviation over seeds 42, 123 and 2026, each taken at the run's selected checkpoint.")
    rp.h2("3.1 Sample trial and training curves")
    s1 = D["stage1"]
    rp.para(f"**First trial.** Our first AE run (latent 16, seed 42) trained for a fixed {s1['epochs']} epochs. Its "
            f"validation BCE fell from {s1['initial_val_bce']:.1f} before training to {s1['best_val_bce']:.2f} nats per "
            f"image, and the best epoch was the last one (epoch {s1['best_epoch']}), so the model was still improving. "
            "We therefore raised the budget to at most 80 epochs with patience 10 for every later run.")
    ah = D["ae16_hist"]
    best_ae = min(ah[1:], key=lambda h: float(h["val_bce"]))
    rp.para(f"Figures {FIG['ae_curve']} and {FIG['vae_curve']} show the training and validation curves of the latent-16 AE and VAE (seed 42). Both "
            f"curves fall quickly in the first 10 epochs and then slowly. The AE reached its best validation BCE of "
            f"{float(best_ae['val_bce']):.2f} at epoch {best_ae['epoch']}; the VAE objective (BCE + KL) reached "
            f"{min(vtot):.2f} at epoch {1 + vtot.index(min(vtot))} (its BCE and KL terms: Figures {APX['vae_bce']} and "
            f"{APX['vae_kl']}). In both cases the best epoch is close to the "
            f"cap. Across all {D['n_es80']} runs with the 80-epoch budget the best epoch lies between "
            f"{D['best_epoch_range'][0]} and {D['best_epoch_range'][1]}, and only one run stopped early: the latent-2 VAE "
            f"with seed 123 stopped at epoch {early[0][1]} (best epoch {early[0][2]}). All other runs reached the cap, so "
            "longer training might still lower the losses.")
    rp.figure(R / "ae_latent16_seed42_es80/loss_curve.png",
              "AE (latent 16, seed 42): training and validation reconstruction BCE per epoch. The dashed line marks "
              "the selected epoch.", width=5.2, source="results/ae_latent16_seed42_es80/loss_curve.png", key="ae_curve")
    rp.figure(R / "vae_latent16_seed42_es80/loss_total.png",
              "VAE (latent 16, β = 1, seed 42): training and validation objective BCE + KL per epoch. The validation "
              "objective uses fixed sampling noise.", width=5.2, source="results/vae_latent16_seed42_es80/loss_total.png",
              key="vae_curve")

    rp.h2("3.2 B.1: encoder and decoder architecture")
    rp.para("We compare the convolutional AE of Table 1 with a fully connected AE (784 → 256 → 128 → 16, mirrored) and a "
            "deeper convolutional AE that adds one stride-1 3 × 3 convolution after each down- and up-sampling stage. All "
            "three use latent size 16 and the BCE loss (Table 3).")
    rows = []
    for k, name in ((("conv", "bce"), "Conv (Table 1)"), (("mlp", "bce"), "Fully connected"), (("deepconv", "bce"), "Deeper conv")):
        v = A[k]
        rows.append([name, f"{P[k]:,}", ms([r["best_epoch"] for r in v], 1), f"{mean(r['time_per_epoch_s'] for r in v):.2f}",
                     ms([r["val_bce"] for r in v], 2), ms([r["val_mse"] for r in v], 5), ms([r["val_mae"] for r in v], 4)])
    rp.table("Architecture comparison (latent 16, BCE training; validation set).",
             ["Model", "Parameters", "Best epoch", "s / epoch", "BCE / image", "MSE / pixel", "MAE / pixel"], rows,
             [1.15, 0.8, 0.75, 0.6, 0.95, 1.1, 1.05], size=8.5,
             note="All nine runs reached the 80-epoch cap. Time per epoch is the mean wall-clock training time on one "
                  "laptop GPU and is only a rough guide.")
    rp.para(f"The deeper conv AE has the lowest BCE, MSE and MAE, and the fully connected AE the highest, for every seed "
            f"(MSE bar chart: Figure {APX['arch_mse']}); the gaps are much larger than the seed-to-seed spread. The parameter counts are not equal, so this is not a "
            f"pure depth comparison. The fully connected AE has {P[('mlp', 'bce')] / P[('conv', 'bce')]:.1f}× the "
            "parameters of the conv AE and still reconstructs worse, so in this setting the number of parameters alone "
            f"does not decide the result. The deeper conv AE has {P[('deepconv', 'bce')] / P[('conv', 'bce')]:.2f}× the "
            "conv AE's parameters, so its gain may come from the extra layers, the extra parameters, or both; a test with "
            f"matched parameter counts would be needed to separate them. It also took about "
            f"{T[('deepconv', 'bce')] / T[('conv', 'bce')]:.1f}× as long per epoch.")
    rp.para(f"Figure {FIG['arch_recon']} shows the same validation images for the three models. All three keep the outline, the overall "
            "brightness and the class-typical shape of each item, and all three lose fine texture such as prints, stripes "
            "and sandal straps. The visual differences are small; the fully connected AE shows slight grainy patterns in "
            f"flat areas. Figure {APX['arch_curve']} shows that the validation MSE of all three is still falling slowly at epoch 80, so the "
            "ranking holds for this budget only.")
    rp.figure(R / "b1/study/arch_reconstructions.png",
              "Architecture comparison: 20 fixed validation images (two per class) and their reconstructions by the conv, "
              "fully connected and deeper conv AEs (seed 42, latent 16).", width=6.2,
              source="results/b1/study/arch_reconstructions.png", key="arch_recon")

    rp.h2("3.3 B.1: reconstruction loss")
    rows = []
    for k, name in ((("conv", "bce"), "BCE"), (("conv", "mse"), "MSE"), (("conv", "l1"), "L1")):
        v = A[k]
        rows.append([name, ms([r["best_epoch"] for r in v], 1), ms([r["val_bce"] for r in v], 2),
                     ms([r["val_mse"] for r in v], 5), ms([r["val_mae"] for r in v], 4)])
    rp.table("Reconstruction-loss comparison (conv AE, latent 16; validation set, common metrics).",
             ["Training loss", "Best epoch", "BCE / image", "MSE / pixel", "MAE / pixel"], rows, [1.2, 1.0, 1.4, 1.4, 1.3],
             note="Each model is selected by its own validation training loss and then evaluated on all three metrics.")
    rp.para("Each loss gives the best value on its own metric in every seed: BCE training on BCE, MSE training on MSE and "
            "L1 training on MAE (Table 4). BCE and MSE training are close on all three metrics; MSE training gives "
            "slightly lower MSE and MAE than BCE training in all three seed pairs, but the differences are small. L1 "
            "training has the lowest MAE but clearly the highest BCE and MSE, and its per-class MSE is the highest for "
            f"every class (Figure {APX['loss_class']}; bar charts in Figures {APX['loss_bce']}–{APX['loss_mae']}). In the reconstructions "
            f"(Figure {APX['loss_recon']}) the three losses look similar; L1 outputs look "
            "slightly flatter. These visual remarks are qualitative.")

    rp.h2("3.4 Latent-space size (AE and VAE)")
    rows = []
    for Ld in (2, 16, 64):
        for m in ("AE", "VAE"):
            v = L[(Ld, m)]
            rows.append([str(Ld), m if m == "AE" else "VAE (z = μ)", ms([r["best_epoch"] for r in v], 1),
                         ms([r["val_recon_bce"] for r in v], 2), ms([r["val_mse_per_pixel"] for r in v], 5)])
    rp.table("Reconstruction versus latent size (validation; the VAE decoded from z = μ).",
             ["Latent L", "Model", "Best epoch", "Recon BCE / image", "MSE / pixel"], rows, [0.9, 1.3, 1.2, 1.6, 1.4])
    rows = []
    for Ld in (2, 16, 64):
        v = L[(Ld, "VAE")]
        rows.append([str(Ld), ms([r["val_bce_sampled_z"] for r in v], 2), ms([r["val_kl"] for r in v], 2),
                     ms([r["val_total"] for r in v], 2), "/".join(str(r["active_dims"]) for r in v)])
    rp.table("VAE objective terms versus latent size (validation; sampled z with fixed noise; β = 1).",
             ["Latent L", "Sampled-z BCE", "KL", "BCE + KL", "Active dims (per seed)"], rows, [0.9, 1.4, 1.2, 1.4, 1.5],
             note="The BCE + KL total contains the KL term and is not compared with the AE's reconstruction BCE.")
    rp.para("**What holds in all three seeds.** The AE reconstructs better as the latent size grows from 2 to 16 to 64 "
            f"(Table 5, Figure {FIG['latent_bce']}; MSE in Figure {APX['lat_mse']}). The VAE improves from 2 to 16. At latent size 2 the VAE reconstructs slightly better "
            f"than the AE (BCE {ms([r['val_recon_bce'] for r in L[(2, 'VAE')]], 2)} versus "
            f"{ms([r['val_recon_bce'] for r in L[(2, 'AE')]], 2)}); at 16 and 64 the AE is better on both metrics.")
    rp.para("**What does not hold across seeds.** Whether the VAE improves from 16 to 64: the mean BCE changes by only "
            f"{abs(mean(r['val_recon_bce'] for r in L[(16, 'VAE')]) - mean(r['val_recon_bce'] for r in L[(64, 'VAE')])):.2f} "
            "nats and the direction differs between seeds. At latent size 64 the VAE has only "
            f"{act64[0]} of 64 dimensions above the 0.01-nat activity threshold in every seed (Figure {APX['lat_active']}), and its KL "
            f"({ms([r['val_kl'] for r in L[(64, 'VAE')]], 2)}) is close to the latent-16 value "
            f"({ms([r['val_kl'] for r in L[(16, 'VAE')]], 2)}). The remaining 40 dimensions stay close to the prior. VAEs "
            "using far fewer latent dimensions than they have were also reported in [9], and [10] describes the extreme "
            "case in which the KL term of the whole model falls to zero.")
    rp.para("**What the code keeps.** With L = 2 both models keep the item type, outline and brightness but turn most "
            f"items into smooth average shapes (Figure {APX['recon2']}). With L = 64 the AE keeps much more detail, such as sneaker "
            f"stripes, sandal straps and bag texture (Figure {APX['recon64']}). These are visual observations on the fixed validation images.")
    rp.figure(R / "latent_study/three_seeds/latent_val_recon_bce.png",
              "Validation reconstruction BCE versus latent size for the AE and the VAE (z = μ); mean ± std over three "
              "seeds, dots show the seeds.", width=4.9, source="results/latent_study/three_seeds/latent_val_recon_bce.png",
              key="latent_bce")

    rp.h2("3.5 Two-dimensional latent spaces")
    (a0, a1), (b0, b1_) = D["ae2d_range"]
    rp.para(f"With L = 2 the codes of all 12,000 validation images can be plotted directly (seed 42). Figure {FIG['lat2_ae']} shows the AE "
            f"encoder outputs and Figure {FIG['lat2_vae']} the VAE posterior means μ; class colours are added only for the plot. The AE "
            f"codes spread over a wide, irregular region (first axis from {a0:.1f} to {a1:.1f}, second from {b0:.1f} to "
            f"{b1_:.1f}). The AE loss places no constraint on where the codes lie. The VAE means are pulled towards "
            f"the prior: {100 * D['vae2d_in2']:.0f}% of them lie within radius 2 of the origin. In both plots footwear "
            "(sandal, sneaker, ankle boot) and bags form their own regions, trousers are separate, and the upper-body "
            "garments (T-shirt, pullover, coat, shirt, dress) overlap, which matches the reconstructions at L = 2, where "
            "these garments look alike.")
    rp.figure(R / "latent_study/latent2d_ae.png",
              "AE with latent size 2: encoder outputs z for the 12,000 validation images (colour = class, used only for "
              "the plot).", width=3.9, source="results/latent_study/latent2d_ae.png", key="lat2_ae")
    rp.figure(R / "latent_study/latent2d_vae_mu.png",
              "VAE with latent size 2: posterior means μ for the same images, with the 1σ and 2σ circles of the prior.",
              width=3.9, source="results/latent_study/latent2d_vae_mu.png", key="lat2_vae")

    rp.h2("3.6 B.2: AE versus VAE at latent size 16")
    a16, v16 = L[(16, "AE")], L[(16, "VAE")]
    rp.para("On the common reconstruction metrics the AE is better than the VAE at latent size 16 in every seed: BCE "
            f"{ms([r['val_recon_bce'] for r in a16], 2)} versus {ms([r['val_recon_bce'] for r in v16], 2)} nats per image and "
            f"MSE {ms([r['val_mse_per_pixel'] for r in a16], 5)} versus {ms([r['val_mse_per_pixel'] for r in v16], 5)} "
            "(VAE decoded from z = μ). The VAE's objective terms are reported separately (Table 6): sampled-z BCE "
            f"{ms([r['val_bce_sampled_z'] for r in v16], 2)}, KL {ms([r['val_kl'] for r in v16], 2)} and total "
            f"{ms([r['val_total'] for r in v16], 2)}; this total is not a reconstruction metric. All 16 VAE dimensions "
            "are active in every seed.")
    rp.para(f"Figure {FIG['match_recon']} shows the same 20 validation images. Both models keep shape and brightness; the VAE "
            "reconstructions look slightly smoother, for example the sandal and the ankle boot, which agrees with its "
            "higher BCE and MSE.")
    rp.figure(R / "comparison_ae_vae/reconstructions_ae_vae.png",
              "Matched comparison at latent size 16 (seed 42): original validation images, AE reconstructions and VAE "
              "reconstructions from z = μ.", width=6.2, source="results/comparison_ae_vae/reconstructions_ae_vae.png",
              key="match_recon")
    rp.para(f"**Generated samples (qualitative, seed 42).** Figures {FIG['ae_samples']} and {FIG['vae_samples']} decode the same "
            "64 draws ε with the two models (Section 2.7): the AE through the Gaussian fitted to its training codes after "
            "training, the VAE through its training prior N(0, I). Many AE samples have irregular or broken outlines and "
            "patchy brightness, although some are recognisable items such as trousers, a heeled shoe and a bag. Most VAE "
            "samples show smooth, recognisable garment or shoe outlines and are blurrier. These are visual impressions from "
            "one seed and one set of 64 draws. They do not measure sample quality, a different density for the AE codes "
            "could give different AE samples, and the grids do not show whether any sample is new rather than close to a "
            f"training image. The VAE grid uses the same draws and model as the β = 1 panel of Figure {FIG['beta_grid']}.")
    rp.figure(R / "sampling_ae_vae/ae_samples.png",
              "Conventional AE (latent 16, seed 42): 64 codes drawn from a full-covariance Gaussian fitted to the AE codes "
              "of the 48,000 training images after training, decoded by the AE.", width=3.2,
              source="results/sampling_ae_vae/ae_samples.png", key="ae_samples")
    rp.figure(R / "sampling_ae_vae/vae_samples.png",
              "Standard VAE (latent 16, β = 1, seed 42): the same 64 draws used as codes from its training prior N(0, I), "
              "decoded by the VAE.", width=3.2, source="results/sampling_ae_vae/vae_samples.png", key="vae_samples")

    rp.h2("3.7 B.2: VAE sampling and the KL weight β")
    rp.para(f"Figure {FIG['evolution']} decodes the same 12 prior draws z ~ N(0, I) at several epochs of the latent-16 VAE. At epoch 0 the "
            "decoder outputs grey noise; after one epoch rough clothing shapes appear; after about 20 epochs most "
            "draws keep the same item type and change only slowly. The samples stay blurrier than the training images. "
            "These are visual judgements on one seed.")
    rp.figure(R / "vae_latent16_seed42_es80/samples_evolution.png",
              "VAE (latent 16, β = 1, seed 42): images decoded from the same 12 fixed prior draws during training and at "
              "the selected checkpoint.", width=5.6, source="results/vae_latent16_seed42_es80/samples_evolution.png",
              key="evolution")
    rows = []
    for b, name in (("0.5", "0.5 (KL-weight experiment)"), ("1.0", "1 (standard VAE)"), ("2.0", "2 (KL-weight experiment)")):
        v = B[b]
        rows.append([name, ms([r["val_bce_mean_z"] for r in v], 2), ms([r["val_bce_sampled_z"] for r in v], 2),
                     ms([r["val_mse_mean_z"] for r in v], 5), ms([r["val_kl"] for r in v], 2), ms([r["val_beta_kl"] for r in v], 2),
                     "/".join(str(r["active_dims"]) for r in v)])
    rp.table("KL weight β (VAE, latent 16; validation). Shared measures plus the weighted term β·KL.",
             ["β", "Recon BCE (z = μ)", "Sampled-z BCE", "MSE / pixel", "KL (unweighted)", "β · KL", "Active dims"],
             rows, [1.35, 1.0, 0.95, 0.95, 0.85, 0.75, 0.75], size=8.5,
             note="Each run is selected by its own objective BCE + β·KL. Because β differs, these objectives are different "
                  "quantities and are not compared with each other.")
    rp.para("**What holds in all three seeds.** A larger β gives a lower unweighted KL and worse reconstruction on every "
            f"shared measure (Table 7; Figures {APX['beta_bce']} and {APX['beta_kl']}): β = 0.5 < 1 < 2 for the BCE from z = μ, the sampled-z BCE and the MSE, and the "
            f"reverse order for the KL. With β = 2, {'/'.join(map(str, act_b2))} of the 16 dimensions are active "
            "(seeds 42/123/2026); with β ≤ 1 all 16 are. This matches the trade-off described for β-VAE [5]. These "
            "results do not show that β = 1 is best in general: it is the standard objective, and the other values were "
            "run as experiments at one latent size and one budget.")
    rp.para(f"**Collapse check.** As a coarse check only, we compared the spread of the 64 fixed prior samples with that "
            f"of 64 random validation images (mean pairwise pixel distance ratio). The ratios were {ms(spread['0.5'], 3)}, "
            f"{ms(spread['1.0'], 3)} and {ms(spread['2.0'], 3)} for β = 0.5, 1 and 2, and "
            + ("none of the nine runs had a near-duplicate pair" if nd_beta == 0 else f"{nd_beta} near-duplicate pairs in total")
            + ". So no model produced near-identical samples, but the ratios overlap and do not separate "
            "the β values. This check says nothing about how realistic the samples are.")
    rp.para(f"**Appearance (qualitative, seed 42; Figure {FIG['beta_grid']}).** With β = 0.5 the samples show more varied shapes and "
            "contrast, but more of them look malformed or broken. With β = 2 they look smoother and more uniform, with "
            "many plain top-like shapes, and are blurrier. β = 1 lies in between. The β = 2 reconstructions are also the "
            f"most blurred (Figure {APX['beta2_recon']}), in line with its higher reconstruction error.")
    rp.figure(beta_grid,
              "The same 64 prior draws (seed 2026) decoded by the seed-42 VAE at β = 0.5, 1 and 2 (latent 16). The "
              "samples are shown unchanged, in the same order in each panel.", width=6.0,
              source="report/figures/beta_samples_labelled.png, from results/b2/beta_study/beta{0.5,1,2}_samples.pt",
              key="beta_grid")

    rp.h2("3.8 Final selection and test-set results")
    rp.para(f"On {rec['date']}, using validation results only, we froze three configurations (Table 8):")
    rp.bullets([("Matched AE:", "the convolutional AE with latent size 16 and BCE, so that the AE/VAE comparison differs "
                 "only in the probabilistic encoder and the KL term."),
                ("Matched VAE:", "the VAE with the same widths, latent size 16 and β = 1. Latent 64 was not chosen because it "
                 "gave no consistent validation reconstruction gain across seeds and used only 24 of 64 dimensions."),
                ("Higher-reconstruction AE:", "the convolutional AE with latent size 64 and BCE, which had the lowest validation "
                 "reconstruction BCE among the AE latent sizes. It is reported separately from the matched comparison.")])
    rows = []
    for key, name in (("ae16", "Matched AE (L = 16)"), ("vae16", "Matched VAE (L = 16, β = 1)"), ("ae64", "AE, L = 64")):
        for s in SEEDS:
            c = rec["configurations"][key]["checkpoints"][str(s)]
            rows.append([name if s == 42 else "", str(s), c["best_pt_sha256"][:16] + "…", str(c["best_epoch"])])
    rp.table("Frozen checkpoints (sha256 of best.pt, first 16 hex digits; the full hashes are in "
             "results/final/selection_record.json).", ["Configuration", "Seed", "Checkpoint sha256", "Best epoch"],
             rows, [2.3, 0.7, 2.1, 0.9], size=8.5)
    rows = []
    for key, name in (("ae16", "Conv AE, L = 16"), ("vae16", "Conv VAE, L = 16, β = 1 (z = μ)")):
        v = TE[key]
        rows.append([name, ms([r["recon_bce"] for r in v], 2), ms([r["mse_per_pixel"] for r in v], 5), ms([r["mae_per_pixel"] for r in v], 4)])
    rows.append(["§Separate result", "", "", ""])
    v = TE["ae64"]
    rows.append(["Conv AE, L = 64", ms([r["recon_bce"] for r in v], 2), ms([r["mse_per_pixel"] for r in v], 5), ms([r["mae_per_pixel"] for r in v], 4)])
    rp.table("Test-set results (10,000 images, each frozen checkpoint evaluated once; mean ± std over 3 seeds).",
             ["Model", "Recon BCE / image", "MSE / pixel", "MAE / pixel"], rows, [2.5, 1.4, 1.3, 1.2])
    v = TE["vae16"]
    rp.table("VAE objective terms on the test set (sampled z, fixed evaluation noise seed 1234).",
             ["Sampled-z BCE", "KL", "BCE + KL", "Active dims"],
             [[ms([r["sampled_bce"] for r in v], 2), ms([r["kl"] for r in v], 2), ms([r["bce_plus_kl"] for r in v], 2),
               "/".join(str(r["active_dims"]) for r in v)]], [1.6, 1.4, 1.6, 1.2])
    rows = []
    for key, name in (("ae16", "AE L16"), ("vae16", "VAE L16"), ("ae64", "AE L64")):
        for r in TE[key]:
            rows.append([name, r["seed"], f"{float(r['recon_bce']):.2f}", f"{float(r['mse_per_pixel']):.5f}",
                         f"{float(r['mae_per_pixel']):.4f}", f"{float(r['sampled_bce']):.2f}" if r["sampled_bce"] else "–",
                         f"{float(r['kl']):.2f}" if r["kl"] else "–", f"{float(r['bce_plus_kl']):.2f}" if r["bce_plus_kl"] else "–"])
    rp.table("Test-set results per seed (sample trials).",
             ["Model", "Seed", "Recon BCE", "MSE", "MAE", "Sampled BCE", "KL", "BCE + KL"], rows,
             [0.85, 0.6, 0.9, 0.85, 0.75, 0.95, 0.65, 0.85], size=8.5)
    rp.para("On the test set the matched AE reconstructs better than the matched VAE on BCE, MSE and MAE in every seed, "
            "and the latent-64 AE is better again. Test BCE is "
            f"{min(gap_test[k] - val_for[k] for k in TE):.2f}–{max(gap_test[k] - val_for[k] for k in TE):.2f} nats per "
            "image higher than the validation BCE of the same configurations, and the order of the three models is the "
            "same as on validation. The test results confirm, but were not used for, the selection. A final check "
            "confirmed that the evaluation read exactly the frozen checkpoints, that the metric code reproduces the "
            "logged validation values and an independent float64 calculation, and that no training result changed.")

    rp.h2("3.9 Limitations")
    rp.bullets([("80-epoch budget:", f"{n_cap} of {D['n_es80']} runs reached the cap and the curves were still falling, so "
                 "full convergence was not established; rankings could change with longer training."),
                ("Unequal parameters:", "the architectures differ in parameter count, so the architecture study does not "
                 "separate depth from size."),
                ("Untuned learning rate:", "all runs use Adam with learning rate 0.001; a different rate per model or loss "
                 "might change the comparison."),
                ("Three seeds:", "the standard deviations come from three seeds only."),
                ("Qualitative judgements:", "statements about how samples and reconstructions look come from seed-42 figures "
                 "and are not measured."),
                ("Diversity check:", "the spread ratio only detects collapse to near-identical samples; it does not measure "
                 "sample quality. No sample-quality metric was computed."),
                ("Activity threshold:", "the 0.01-nat KL threshold is a convention; it does not prove that an inactive "
                 "dimension carries no information."),
                ("AE samples:", "the AE samples depend on the Gaussian we fitted to its codes after training; this is "
                 "one simple choice, made for one seed, and the AE/VAE sample comparison is visual only.")])

    # ------------------------------------------------ 4.0
    rp.h1("4.0 CONCLUSION", new_page=False)
    spans = {"latent": mean(r["val_recon_bce"] for r in L[(2, "AE")]) - mean(r["val_recon_bce"] for r in L[(64, "AE")]),
             "arch": max(mean(r["val_bce"] for r in A[k]) for k in A if k[1] == "bce") - min(mean(r["val_bce"] for r in A[k]) for k in A if k[1] == "bce"),
             "loss": max(mean(r["val_bce"] for r in A[k]) for k in A if k[0] == "conv") - min(mean(r["val_bce"] for r in A[k]) for k in A if k[0] == "conv"),
             "beta": mean(r["val_bce_mean_z"] for r in B["2.0"]) - mean(r["val_bce_mean_z"] for r in B["0.5"])}
    assert spans["latent"] > max(spans["arch"], spans["loss"], spans["beta"])
    rp.para("We built a convolutional AE and a VAE with the same widths, studied them on Fashion-MNIST with three seeds and "
            "a fixed 80-epoch budget, and evaluated three frozen configurations once on the test set.")
    rp.bullets([f"**Latent size** changed reconstruction the most of the factors we varied (validation BCE range "
                f"{spans['latent']:.1f} nats for the AE, versus {spans['arch']:.1f} for architecture, {spans['loss']:.1f} for "
                f"the loss and {spans['beta']:.1f} for β): AE reconstruction improved steadily from 2 to 16 to 64. The VAE "
                "improved from 2 to 16 but not consistently from 16 to 64, where only 24 of 64 dimensions were active.",
                "**Architecture:** the deeper conv AE reconstructed best and the fully connected AE worst, although the "
                "fully connected model had the most parameters; the deeper model also had more parameters and was slower.",
                "**Loss:** each loss won on its own metric; BCE and MSE training were close, and L1 traded higher squared "
                "error for lower absolute error.",
                "**AE versus VAE:** at latent 16 the AE reconstructed better in every seed, on validation and on the test "
                "set. The VAE samples from the prior it was trained with; the AE needed a Gaussian fitted to its codes "
                "after training, and the two sample grids were compared by eye only.",
                "**KL weight:** larger β lowered the KL and raised the reconstruction error in every seed; β = 2 left 1–2 "
                "dimensions inactive.",
                f"**Test set:** BCE {ms([r['recon_bce'] for r in TE['ae16']], 2)} (AE, L = 16), "
                f"{ms([r['recon_bce'] for r in TE['vae16']], 2)} (VAE, L = 16, z = μ) and "
                f"{ms([r['recon_bce'] for r in TE['ae64']], 2)} (AE, L = 64) nats per image."])
    rp.para("These conclusions apply to the tested settings and the 80-epoch maximum. Natural next steps are longer "
            "training, a learning-rate search, a parameter-matched architecture comparison and a quantitative sample-quality "
            "measure, which will also be useful for the GAN in Part C.")

    # ------------------------------------------------ references
    rp.h1("REFERENCES")
    refs = [
        "G. E. Hinton and R. R. Salakhutdinov, \"Reducing the dimensionality of data with neural networks,\" _Science_, "
        "vol. 313, no. 5786, pp. 504–507, 2006.",
        "I. Goodfellow, Y. Bengio and A. Courville, _Deep Learning_, MIT Press, 2016, Ch. 14 \"Autoencoders\". "
        "https://www.deeplearningbook.org/contents/autoencoders.html",
        "D. P. Kingma and M. Welling, \"Auto-Encoding Variational Bayes,\" International Conference on Learning "
        "Representations (ICLR), 2014. arXiv:1312.6114.",
        "H. Xiao, K. Rasul and R. Vollgraf, \"Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning "
        "Algorithms,\" arXiv:1708.07747, 2017.",
        "I. Higgins, L. Matthey, A. Pal, C. Burgess, X. Glorot, M. Botvinick, S. Mohamed and A. Lerchner, \"β-VAE: "
        "Learning Basic Visual Concepts with a Constrained Variational Framework,\" ICLR, 2017.",
        "PyTorch documentation, \"torch.nn.ConvTranspose2d.\" https://docs.pytorch.org/docs/stable/generated/torch.nn.ConvTranspose2d.html",
        "PyTorch documentation, \"torch.nn.BCELoss.\" https://docs.pytorch.org/docs/stable/generated/torch.nn.BCELoss.html",
        "D. P. Kingma and J. Ba, \"Adam: A Method for Stochastic Optimization,\" ICLR, 2015. arXiv:1412.6980.",
        "Y. Burda, R. Grosse and R. Salakhutdinov, \"Importance Weighted Autoencoders,\" ICLR, 2016. arXiv:1509.00519.",
        "S. R. Bowman, L. Vilnis, O. Vinyals, A. M. Dai, R. Jozefowicz and S. Bengio, \"Generating Sentences from a "
        "Continuous Space,\" Proc. 20th SIGNLL Conference on Computational Natural Language Learning (CoNLL), 2016. "
        "arXiv:1511.06349."]
    for i, ref in enumerate(refs, 1):
        p = rp.para(f"[{i}] " + ref, size=10, after=6)
        p.paragraph_format.left_indent = Inches(0.35)
        p.paragraph_format.first_line_indent = Inches(-0.35)

    rp.heads.append((1, "SOURCE CODE"))
    d.add_heading("SOURCE CODE", level=1)
    p = rp.para("All code, results and this report's build script are in the project repository: ", after=6)
    rp.hyperlink(p, GITHUB, GITHUB)
    rp.para("Milestone 2 files (folder Milestone2/); the listings in Appendix B are marked *.", after=4, keep=True)
    files = [("common.py*", "data loading, fixed split and its hash check"), ("autoencoder.py*", "convolutional AE: model, training, figures"),
             ("vae.py*", "convolutional VAE (with --beta): model, training, sample grids"),
             ("ae_b1.py*", "B.1 runs: three architectures and three reconstruction losses"),
             ("compare.py", "matched AE/VAE comparison figure"), ("latent_study.py", "latent-size figures and 2-D plots"),
             ("b1_study.py", "B.1 tables and figures"), ("b2_study.py", "β study and three-seed latent tables"),
             ("final_selection.py*", "frozen selection record with checkpoint hashes"),
             ("test_eval.py*", "one-time test evaluation of the frozen checkpoints"),
             ("ae_vae_sampling.py*", "AE samples from a Gaussian fitted to training codes; VAE prior samples"),
             ("checks*.py", "check scripts for every stage"), ("report/build_report.py", "builds this report")]
    rp.table("Milestone 2 source files.", ["File", "Purpose"], [[a, b] for a, b in files], [1.9, 4.3], size=9)
    spacer = d.paragraphs[-1]          # empty spacer after the table; Appendix A starts a new page anyway
    assert not spacer.text
    spacer._element.getparent().remove(spacer._element)

    # ------------------------------------------------ appendix A
    rp.h1("APPENDIX A: ADDITIONAL FIGURES")
    rp.para(f"Repetitive plots and extra reconstruction grids (Figures A1–A{len(APX)}). Bars show the mean over seeds 42, 123 and 2026, error "
            "bars the standard deviation and dots the individual seeds (validation set).")
    appx = [("b1/study/arch_curve_val_mse.png", "Architecture comparison: validation MSE per pixel during training "
             "(mean ± std over 3 seeds, log scale)."),
            ("b1/study/arch_val_mse.png", "Architecture comparison: validation MSE per pixel."),
            ("b1/study/loss_val_bce.png", "Loss comparison: validation BCE per image for BCE, MSE and L1 training."),
            ("b1/study/loss_val_mse.png", "Loss comparison: validation MSE per pixel."),
            ("b1/study/loss_val_mae.png", "Loss comparison: validation MAE per pixel."),
            ("b1/study/loss_per_class_mse.png", "Loss comparison: validation MSE per class."),
            ("b1/study/loss_reconstructions.png", "Loss comparison: the 20 fixed validation images reconstructed by the "
             "conv AE trained with BCE, MSE and L1 (seed 42)."),
            ("latent_study/recon_latent2.png", "Latent size 2: original, AE and VAE (z = μ) reconstructions (seed 42)."),
            ("latent_study/recon_latent64.png", "Latent size 64: original, AE and VAE (z = μ) reconstructions (seed 42)."),
            ("latent_study/three_seeds/latent_val_mse_per_pixel.png", "Validation MSE per pixel versus latent size."),
            ("latent_study/three_seeds/latent_vae_active_dims.png", "VAE active dimensions (KL > 0.01 nats) versus latent size."),
            ("vae_latent16_seed42_es80/loss_bce.png", "VAE (latent 16, seed 42): sampled-z reconstruction BCE per epoch."),
            ("vae_latent16_seed42_es80/loss_kl.png", "VAE (latent 16, seed 42): KL per epoch."),
            ("b2/beta_study/beta_val_bce_mean_z.png", "KL weight: validation reconstruction BCE from z = μ."),
            ("b2/beta_study/beta_val_kl.png", "KL weight: unweighted validation KL."),
            ("b2/beta_study/beta2_reconstructions.png", "β = 2 (KL-weight experiment): the 20 fixed validation images and "
             "reconstructions from z = μ (seed 42).")]
    assert len(appx) == len(APX)
    for (path, cap), key in zip(appx, APX):
        big = "reconstructions" in path or "recon_latent" in path
        w = 6.0 if big else (5.6 if "per_class" in path else (5.0 if "curve" in path else 4.3))
        rp.figure(R / path, cap, width=w, source=f"results/{path}", appendix=True, key=key)

    # ------------------------------------------------ appendix B
    rp.h1("APPENDIX B: CODE LISTINGS")
    rp.para("The main source files, exactly as on disk. The study, figure and check scripts are in the repository.")
    listed = []
    for i, f in enumerate(("common.py", "autoencoder.py", "vae.py", "ae_b1.py", "final_selection.py", "test_eval.py",
                           "ae_vae_sampling.py"), 1):
        n = rp.code(M2 / f, f"B.{i} {f}")
        listed.append((f, n))

    # ------------------------------------------------ fill list of figures / tables (insert before marker)
    def insert_before(marker, text, key):
        rp.toc_line(text, key, 1)
        newp = d.paragraphs[-1]._p
        marker._p.addprevious(newp)
    for n, cap in rp.figs:
        insert_before(tab_marker, f"Figure {n}: {cap}", f"Figure {n}:")
    # spacer and LIST OF TABLES heading formatting
    tab_marker.runs[0].font.size = Pt(14)
    tab_marker.paragraph_format.space_before = Pt(18)
    after = tab_marker._p
    for n, cap in rp.tabs:
        rp.toc_line(f"Table {n}: {cap}", f"Table {n}:", 1)
        newp = d.paragraphs[-1]._p
        after.addnext(newp)
        after = newp
    # LIST OF FIGURES / TABLES titles bold navy like M1
    for p in d.paragraphs:
        if p.text in ("TABLE OF CONTENTS", "LIST OF FIGURES", "LIST OF TABLES"):
            for r in p.runs:
                r.bold = True; r.font.color.rgb = NAVY; r.font.name = "Arial"
    expect_t = {3: "Architecture comparison", 4: "Reconstruction-loss comparison", 5: "Reconstruction versus latent size",
                6: "VAE objective terms versus latent size", 7: "KL weight", 8: "Frozen checkpoints"}
    for n, start in expect_t.items():
        assert rp.tabs[n - 1][1].startswith(start), (n, rp.tabs[n - 1])
    assert rp.fig_keys == {**{k: str(v) for k, v in FIG.items()}, **APX}, rp.fig_keys
    assert len(rp.figs) == len(FIG)
    rp.save(out_docx)
    return rp, listed, D


# ----------------------------------------------------------------------------------------------- pages
def to_pdf(docx):
    subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(docx.parent), str(docx)],
                   check=True, capture_output=True)
    return docx.with_suffix(".pdf")


def add_link_annotations(pdf, url):
    """LibreOffice 7.3 on this machine writes no link annotations when exporting to PDF, so the DOCX hyperlink is
    not clickable in the PDF. Find the words that spell `url` (it may wrap over lines) with pdftotext -bbox and add
    one URI link annotation over each of them with pypdf. Returns the list of (page, rect) added."""
    import html
    from pypdf import PdfReader, PdfWriter
    from pypdf.annotations import Link
    xml = subprocess.run(["pdftotext", "-bbox", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    found = []
    for pno, page in enumerate(re.findall(r"<page (.*?)</page>", xml, re.S)):
        height = float(re.search(r'height="([\d.]+)"', page).group(1))
        words = [(float(a), float(b), float(c), float(d), html.unescape(w)) for a, b, c, d, w in
                 re.findall(r'<word xMin="([\d.]+)" yMin="([\d.]+)" xMax="([\d.]+)" yMax="([\d.]+)">(.*?)</word>', page)]
        for i in range(len(words)):
            acc, j = "", i
            while j < len(words) and url.startswith(acc + words[j][4]):
                acc += words[j][4]; j += 1
                if acc == url:
                    found.append((pno, [(x0, height - y1, x1, height - y0) for x0, y0, x1, y1, _ in words[i:j]]))
                    break
    assert len(found) == 1, f"expected the URL once in the PDF text, found {len(found)}"
    w = PdfWriter(clone_from=PdfReader(str(pdf)))
    added = []
    for pno, rects in found:
        for r in rects:
            w.add_annotation(pno, Link(rect=r, url=url, border=[0, 0, 0]))
            added.append((pno + 1, [round(v, 1) for v in r]))
    with open(pdf, "wb") as f:
        w.write(f)
    return added


def link_annotations(pdf):
    """(page, uri) of every URI link annotation in the PDF."""
    from pypdf import PdfReader
    out = []
    for i, page in enumerate(PdfReader(str(pdf)).pages, 1):
        for a in page.get("/Annots") or []:
            a = a.get_object()
            if a.get("/Subtype") == "/Link" and "/A" in a and a["/A"].get("/URI"):
                out.append((i, str(a["/A"]["/URI"])))
    return out


def page_texts(pdf):
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout).group(1))
    return [subprocess.run(["pdftotext", "-layout", "-f", str(i), "-l", str(i), str(pdf), "-"], capture_output=True,
                           text=True).stdout for i in range(1, n + 1)]


def find_pages(pdf, rp):
    texts = page_texts(pdf)
    # first page after the lists (the page holding the 1.0 heading)
    start = next(i for i, t in enumerate(texts) if re.search(r"^\s*1\.0 PROBLEM DEFINITION", t, re.M) and "TABLE OF CONTENTS" not in t
                 and "LIST OF" not in t)
    pages = {}
    for lvl, h in rp.heads:
        pat = re.compile(r"^\s*" + re.escape(h) + r"\s*$", re.M)
        for i in range(start, len(texts)):
            if pat.search(texts[i]):
                pages[h] = i + 1
                break
    for kind, items in (("Figure", rp.figs), ("Table", rp.tabs)):
        for n, _ in items:
            pat = re.compile(r"^\s*" + kind + rf" {n}: ", re.M)
            for i in range(start, len(texts)):
                if pat.search(texts[i]):
                    pages[f"{kind} {n}:"] = i + 1
                    break
    return pages, len(texts), start + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=int, required=True)
    args = ap.parse_args()
    out = HERE / f"CSE473_Milestone2_Report_v{args.version}.docx"
    if out.exists():
        sys.exit(f"{out.name} exists; choose a new --version (reports are saved as new versions).")
    grid = HERE / "figures/beta_samples_labelled.png"
    make_beta_grid(grid)
    tmp = HERE / "_pass1.docx"
    rp, _, _ = build({}, tmp, grid)
    pages, n1, _ = find_pages(to_pdf(tmp), rp)
    rp, listed, D = build(pages, out, grid)
    pdf = to_pdf(out)
    added = add_link_annotations(pdf, GITHUB)
    links = link_annotations(pdf)
    assert links and all(u == GITHUB for _, u in links), links
    print(f"link annotations added for {GITHUB}: {added}")
    pages2, n2, body_start = find_pages(pdf, rp)
    for f in (tmp, tmp.with_suffix(".pdf")):
        f.unlink(missing_ok=True)
    missing = [k for k in pages2 if pages.get(k) != pages2[k]]
    print(f"pages: {n2}; body starts on page {body_start}; contents entries changed between passes: {missing or 'none'}")
    texts = page_texts(pdf)
    appx = next(i for i, t in enumerate(texts) if re.search(r"^\s*APPENDIX A: ADDITIONAL FIGURES\s*$", t, re.M) and i + 1 > body_start)
    refs = pages2.get("REFERENCES")
    print(f"main report (title page to the end of SOURCE CODE): pages 1–{appx}; references on page {refs}")
    print("listed code files:", listed)
    json.dump({"pages": n2, "contents_pages": pages2, "main_report_last_page": appx, "figures": rp.figs, "tables": rp.tabs,
               "code_listings": listed, "link_annotations": links}, open(HERE / f"build_v{args.version}.json", "w"), indent=2)


if __name__ == "__main__":
    main()
