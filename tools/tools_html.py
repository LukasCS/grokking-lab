"""Writes docs/index.html, the one-page write-up, from results/summary.json and the README results block."""
import html
import json
import re
import statistics


def md_table_to_html(md: str) -> str:
    out, in_table = [], False
    for line in md.splitlines():
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(re.fullmatch(r"-+", c) for c in cells):
                continue
            if not in_table:
                out.append("<table>")
                in_table = True
                out.append("<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cells) + "</tr>")
            else:
                out.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")
        else:
            if in_table:
                out.append("</table>")
                in_table = False
            if line.strip():
                out.append(f"<p>{html.escape(line)}</p>")
    if in_table:
        out.append("</table>")
    return "\n".join(out)


def grid_text(S: dict) -> str:
    """One paragraph per measured pattern in the grid, generated from the numbers."""
    cells = S["grid_cells"]
    wds = sorted({c["weight_decay"] for c in cells})
    fracs = sorted({c["frac_train"] for c in cells})
    parts = [f"The grid crosses weight decay {', '.join(f'{w:g}' for w in wds)} with training shares "
             f"{', '.join(f'{f:.0%}' for f in fracs)}, two seeds each, at most {max(g['cap'] for g in S['grid']):,} steps per run."]
    for c in sorted(cells, key=lambda c: (c["weight_decay"], c["frac_train"])):
        steps = ", ".join(f"{s:,}" if s is not None else "none" for s in c["grok_steps"])
        parts.append(f"Weight decay {c['weight_decay']:g}, {c['frac_train']:.0%} of pairs: {c['n_grokked']} of {c['n_seeds']} seeds reached 99% "
                     f"held-out accuracy (steps: {steps}; mean final held-out accuracy {100 * c['mean_final_test_acc']:.1f}%).")
    return " ".join(parts)


def write_page(S: dict, block: str, path) -> None:
    m, mech = S["main"], S["mechanism"]
    keys = ", ".join(str(k) for k in mech["key_frequencies"])
    body = (path.parent.parent / "docs" / "writeup.md").read_text(encoding="utf-8")
    # the write-up text uses {placeholders} for measured numbers, filled from summary.json
    fills = {
        "grok_step": f"{m['grok_step']:,}" if m["grok_step"] else "never",
        "memorize_step": f"{m['memorize_step']:,}",
        "n_train": f"{m['n_train']:,}", "n_test": f"{m['n_test']:,}",
        "keys": keys, "n_keys": str(len(mech["key_frequencies"])),
        "keep_acc": f"{100 * mech['test_keep_only_keys']['acc']:.1f}%",
        "remove_acc": f"{100 * mech['test_remove_keys']['acc']:.1f}%",
        "r2": f"{100 * mech['logit_formula_r2_keys']:.1f}%",
        "energy": f"{100 * mech['energy_fraction_in_keys']:.1f}%",
        "mlp_grok": f"{S['mlp_baseline']['grok_step']:,}" if S["mlp_baseline"]["grok_step"] else "never",
        "sub_acc": f"{100 * S['other_ops']['sub']['final_test_acc']:.1f}%" if "sub" in S["other_ops"] else "n/a",
        "grid_text": grid_text(S),
        "mid_step": f"{mech['error_analysis_mid_checkpoint']['step']:,}",
        "offset_sig": f"{mech['error_analysis_mid_checkpoint']['offset_signature']:.2f}",
    }
    for k, v in fills.items():
        body = body.replace("{" + k + "}", v)
    parts = []
    for para in body.split("\n\n"):
        para = para.strip()
        if para.startswith("## "):
            parts.append(f"<h2>{html.escape(para[3:])}</h2>")
        elif para.startswith("![](") and para.endswith(")"):
            src = para[4:-1]
            parts.append(f'<figure><img src="{html.escape(src)}" alt=""></figure>')
        elif para == "{results_table}":
            parts.append(md_table_to_html(block))
        elif para.startswith("- "):
            items = [ln[2:] for ln in para.split("\n") if ln.startswith("- ")]
            parts.append("<ul>" + "".join(f"<li>{html.escape(it)}</li>" for it in items) + "</ul>")
        elif para:
            parts.append("<p>" + html.escape(para).replace("\n", " ") + "</p>")
    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Grokking, measured: a small transformer learns modular addition</title>
<style>
body {{ font: 16px/1.55 system-ui, -apple-system, Segoe UI, sans-serif; color: #1f1f1f; background: #fff; max-width: 860px; margin: 2rem auto; padding: 0 1rem; }}
h1 {{ font-size: 1.7rem; margin-bottom: .2rem; }} h2 {{ font-size: 1.2rem; margin-top: 2rem; }}
.sub {{ color: #6b6b6b; margin-top: 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: .9rem; margin: 1rem 0; }}
th, td {{ text-align: left; padding: .35rem .5rem; border-bottom: 1px solid #e6e6e6; vertical-align: top; }}
figure {{ margin: 1rem 0; }} img {{ max-width: 100%; height: auto; }}
@media (prefers-color-scheme: dark) {{ body {{ background: #191919; color: #efefef; }} .sub {{ color: #9c9c9c; }}
 th, td {{ border-color: #333; }} img {{ background: #fff; border-radius: 4px; }} }}
@media (max-width: 640px) {{ table {{ display: block; overflow-x: auto; }} }}
</style></head><body>
<h1>Grokking, measured</h1>
<p class="sub">When does a small transformer stop memorizing and start computing, and what does it compute? Every number on this page is generated from the saved runs by <code>tools/make_report.py</code>.</p>
{chr(10).join(parts)}
</body></html>
"""
    path.write_text(page, encoding="utf-8", newline="\n")
