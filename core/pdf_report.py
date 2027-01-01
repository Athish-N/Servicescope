"""
Printable report of one analysis: product score, component scores, reasons, removal order.

  python -m core.pdf_report runs/NAME        writes runs/NAME/<model>_report.pdf
"""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from core.battery import lines
from core.compare import label
from core.sensitivity import winner, winner_text
from core.scoring import FAILED, UNRELIABLE, access_text, rated, second_table
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

TONE = {"Good": "#1a7f37", "Fair": "#9a6700", "Poor": "#bc4c00", "Critical": "#cf222e", FAILED: "#cf222e", UNRELIABLE: "#cf222e"}
GRID, HEAD = colors.HexColor("#d0d7de"), colors.HexColor("#f3f5f7")
LONGEST = 700               # letters in one table cell: a row must fit on a page
DETAILED = 40               # beyond this many components only the lowest scores are explained


def _fonts():
    """A font that has accents and symbols, when the computer has one."""
    for plain, bold in (("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
                        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")):
        if Path(plain).is_file() and Path(bold).is_file():
            pdfmetrics.registerFont(TTFont("Body", plain))
            pdfmetrics.registerFont(TTFont("Body-Bold", bold))
            pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-Bold", italic="Body", boldItalic="Body-Bold")
            return "Body", "Body-Bold"
    return "Helvetica", "Helvetica-Bold"


def _how(step):
    more = []
    if step.get("module"):
        more.append(f"lift out the module, {step['module']} parts")
    if step.get("snap"):
        more.append("unclip")
    if step.get("tilt"):
        more.append(f"tilt {step['tilt']['angle']:g}°" if step["tilt"]["angle"] else "shift first")
    if step.get("unplug"):
        more.append("unplug " + ", ".join(step["unplug"]))
    return f"{step['part']} {step['direction']}" + (f" ({'; '.join(more)})" if more else "")


def build_pdf(summary, path, other=None):
    """summary: the content of summary.json of a finished run. other: that of the earlier version it is compared with."""
    font, bold = _fonts()
    base = getSampleStyleSheet()["Normal"]
    P = lambda name, **k: ParagraphStyle(name, parent=base, **{"fontName": font, "fontSize": 9, "leading": 12.5, **k})
    body, small = P("body"), P("small", fontSize=8, leading=10.5, textColor=colors.HexColor("#57606a"))
    h1, h2 = P("h1", fontName=bold, fontSize=18, leading=22), P("h2", fontName=bold, fontSize=12, leading=16, spaceBefore=10, spaceAfter=4)
    h3 = P("h3", fontName=bold, fontSize=10, leading=14, spaceBefore=8)
    t = lambda s, style=body: Paragraph(escape(str(s)), style)
    cell = lambda s: t(s if len(str(s)) <= LONGEST else str(s)[:LONGEST].rsplit(", ", 1)[0] + " ... (in full in the text report)", small)
    tint = lambda s, band, size=9: Paragraph(f'<font color="{TONE.get(band, "#57606a")}" size="{size}"><b>{escape(str(s))}</b></font>',
                                            P("big", leading=size * 1.25))

    def table(rows, widths):
        out = Table(rows, colWidths=[w * mm for w in widths], repeatRows=1)
        out.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, GRID), ("BACKGROUND", (0, 0), (-1, 0), HEAD),
                                 ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                                 ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
        return out

    summary = rated(summary)
    product, conf = summary["product"], summary["confidence"]
    comps = sorted(summary["components"], key=lambda c: (c["score"] is None, c["score"] or 0, c["name"]))
    scored = [c for c in comps if c["score"] is not None]
    out = [t("Serviceability report", h1), t(f"{summary['input']}, {summary['parts']} parts, fixed base: {', '.join(summary['fixed'])}", small),
           Spacer(1, 4 * mm)]
    score = "No score" if product["final_score"] is None else f"{product['final_score']} / 100"
    doubts = product.get("unreliable") if product["final_score"] is not None else None
    out += [tint(f"{product['band']}  (score {score})" if doubts else f"{score}  {product['band']}", product["band"], 20),
            t(f"{product['scored']} of {product['components']} components scored. Confidence in the input data: {conf['level']}.")]
    out += [Paragraph("• " + escape(r), small) for r in conf["reasons"]]

    if product["safety"]:
        out.insert(4, tint(f"Safety: {product['safety']}", {"PASS": "Good", "FAIL": "Critical"}.get(product["safety"]), 12))
    if product.get("calculation"):
        out.append(t(f"Parts that are repaired often count more: {product['calculation']}", small))
    if product.get("capped"):
        out.append(t(f"Product score {product['capped']['why']}."))
    out += [tint(f"Not reliable: {x}", UNRELIABLE) for x in doubts or []]
    if product.get("same_text"):
        out.append(t(product["same_text"][:1].upper() + product["same_text"][1:] + ".", small))
    limit = summary.get("time_limit")
    if limit:
        out.append(t(f"Time limit {limit['seconds']:g} s" + (f" for a {limit['product_type']}" if limit["product_type"] else "") + f", {limit['basis']}.", small))
    if product.get("damage_unknown"):
        out.append(t(f"Not known: {product['damage_unknown']}."))
    out += [t("Components, hardest first", h2)]
    rows = [[t(x, P("th", fontName=bold)) for x in ("Component", "Score", "Rating", "Steps", "Removal (s)", "Repaired", "Safety")]]
    for c in scored:
        rows.append([t(c["name"]), t(c["score"]), tint(c["band"], c["band"]), t(c["steps"]), t("{:.0f} to {:.0f}".format(*c["range_s"]) if c.get("range_s") else f"{c['seconds']:.0f}"), t(c.get("repair", {}).get("level", "-")),
                     tint(c["safety"], {"PASS": "Good", "FAIL": "Critical"}.get(c["safety"])) if c["safety"] else t("no rule")])
    if scored:
        out.append(table(rows, (50, 16, 28, 16, 20, 24, 26)))
    missing = [c for c in comps if c["score"] is None]
    if missing:
        out += [t("Not scored", h2)] + [Paragraph(f"<b>{escape(c['name'])}</b>: {escape(str(c['reason']))}", body) for c in missing[:DETAILED]]
        if len(missing) > DETAILED:
            out.append(t(f"and {len(missing) - DETAILED} more, listed in the text report", small))

    if scored:
        out.append(t("Reasons", h2))
    for c in scored[:DETAILED]:
        block = [t(f"{c['name']}: {c['score']} ({c['band']})", h3), t(c["justification"]["summary"])]
        if c.get("service_depth"):
            block.append(t(f"Service depth: {c['service_depth']}."))
        lost = [l for l in c["justification"]["losses"] if l["lost"] > 0]
        if lost:
            rows = [[t(x, P("th", fontName=bold)) for x in ("Criterion", "Lost", "Reason", "Calculation, from 0 to 100")]]
            rows += [[t(label(l["criterion"])), t(l["lost"]), cell(l["why"]), cell(l["formula"])] for l in lost]
            block += [Spacer(1, 1.5 * mm), table(rows, (32, 13, 80, 55))]
        x = c["time"]
        block += [Spacer(1, 1.5 * mm), Paragraph("<b>Removal time:</b> " + escape(
            " + ".join(f"{r['count']} x {r['each_s']:g} ({r['what']})" for r in x["rows"])
            + f" = {x['removal_s']:.0f} s. "
            + (f"Range {x['range_s'][0]:.0f} to {x['range_s'][1]:.0f} s: {x['range_note']}. " if x.get("range_s") else "")
            + (f"Limited access: {access_text(x['access'])}. " if x.get("access") else "")
            + (f"{second_table(x['second'])}. " if x.get("second") else "")
            + "".join(f"Counted together: {b}. " for b in c.get("bundles", []))
            + f"Reassembly about {x['reassembly_s']:.0f} s, {x['reassembly_note']}."
            + (f" Service records: {c['recorded_min']:g} min for the whole repair, not scored." if c["recorded_min"] else "")), body)]
        block += [Paragraph("<b>EU 2023/1669 view:</b> " + escape("; ".join(
            f"{k} {c['standards'][k]['points']}/5 ({c['standards'][k]['why']})" for k in ("depth", "fasteners", "tools"))), body)]
        block += [Paragraph("<b>Removal order:</b> " + escape(" → ".join(_how(s) for s in c["sequence"])), body)]
        if c["recommendations"]:
            block.append(Paragraph("<b>Improve:</b> " + escape("; ".join(c["recommendations"])), body))
        out.append(KeepTogether(block) if len(c["sequence"]) < 30 else Spacer(1, 0))
        if len(c["sequence"]) >= 30:
            out += block
    if len(scored) > DETAILED:
        out.append(t(f"Reasons are printed for the {DETAILED} lowest scores; the rest are in the text report.", small))
    if summary.get("flexible"):
        out += [t("Parts that are not rigid", h2)] + [Paragraph("• " + escape(b[:1].upper() + b[1:]), small) for b in summary["flexible"]]
    if summary.get("bundles"):
        out += [t("How bundles are counted", h2)] + [Paragraph("• " + escape(b[:1].upper() + b[1:]), small) for b in summary["bundles"]]
    if summary.get("battery_check"):
        out += [t("Can the user replace the battery?", h2), t(summary["battery_check"]["label"] + ".")]
        out += [t(x, small) for x in lines(summary["battery_check"])]
    if summary.get("feeds"):
        rows = [[t(h, P("th", fontName=bold)) for h in ("Criterion", "Measures", "Not counted here")]]
        rows += [[t(f["criterion"]), cell(f["measures"]), cell(f["not_here"])] for f in summary["feeds"]]
        out += [t("Which measurement feeds which criterion", h2), table(rows, (35, 65, 80))]
    x = summary["sensitivity"]
    if x:
        out += [t("Sensitivity", h2), t((f"Product score {x['low']} to {x['high']} in {x['cases']} cases. "
                                         if x["low"] is not None else "") + f"Two components change places in {x['order_changed']} of "
                                        f"{x['cases']} cases. Cases: {x['what'].lower()}.")]
        if x.get("top"):
            rows = [[t(h, P("th", fontName=bold)) for h in ("Largest effects", "Product score", "Change")]]
            out += [Spacer(1, 1.5 * mm), table(rows + [[t(r["label"]), t(r["product"]), t(f"{r['change']:+g}")] for r in x["top"]], (120, 30, 30))]
    w = winner(other, summary) if other and other.get("basis") == summary["basis"] else None
    if w:
        out += [t(f"Compared with {other['input']} (A = {other['input']}, B = this version)", h2), t(winner_text(w))]
    rows = [[t(h, P("th", fontName=bold)) for h in ("Number", "Value", "Basis")]]
    rows += [[t(b["what"]), cell(b["value"]), t(b["basis"])] for b in summary["basis"]]
    out += [t("Where the numbers come from", h2), table(rows, (50, 60, 70)), Spacer(1, 3 * mm)]
    if scored:
        out.append(t(scored[0]["standards"]["note"], small))
    out.append(t("Scores follow fixed rules (rules/rules.yaml). They have not been checked against real repairs.", small))

    def foot(canvas, doc):
        canvas.setFont(font, 7.5)
        canvas.setFillColor(colors.HexColor("#57606a"))
        canvas.drawString(15 * mm, 9 * mm, "ServiceScope")
        canvas.drawRightString(A4[0] - 15 * mm, 9 * mm, f"Page {doc.page}")

    SimpleDocTemplate(str(path), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm,
                      bottomMargin=16 * mm, title=f"Serviceability report: {summary['input']}",
                      author="ServiceScope").build(out, onFirstPage=foot, onLaterPages=foot)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="PDF report of a finished run")
    ap.add_argument("run", help="folder with summary.json")
    folder = Path(ap.parse_args().run)
    s = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if s.get("status") != "done":
        raise SystemExit("This run has no result to print.")
    print("PDF ->", build_pdf(s, folder / f"{Path(s['input']).stem}_report.pdf"))
