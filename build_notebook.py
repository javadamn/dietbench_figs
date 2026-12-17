"""Builds dietbench_v1_figures.ipynb (cells below), then executes it with nbclient.
Run with: /opt/mamba/envs/jupyterlab/bin/python build_notebook.py
"""
import nbformat as nbf
from nbclient import NotebookClient

B = '/root/scratch/traj_v1'
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

md(r'''
# DietBench v1 — figures from the production trajectories (Javad's 18 evals)

**Data.** DietBench v1 benchmark run (Dec 15 2026): 18 evals × 37 model/harness configurations × 3 rounds = 1,998 trials.
Raw logs: `latch://shared/DietBench-v1-trajectories/` (one `trajectory.json` per trial, harness-specific format).

**Pipeline that produced the inputs used here** (all under `/root/scratch/traj_v1/`):
1. `manifest_javad.csv` — the shared `manifest.csv` filtered to Javad's 18 evals (status, pass, score, cost, duration, steps).
2. `scripts/condense.py` — parses the four harness formats (claude-code, pi, openai-codex, grok_build) into readable transcripts (`cond/…/transcript.txt`) and per-trial stats (tool calls, token use, last answer write).
3. `trials_master.csv` — manifest + stats, one row per trial.
4. `coding/<eval>.csv` — **per-trial qualitative coding** written by one analysis agent per eval, following `CODING_SPEC.md`: for each trial, whether the eval's decisive evidence appears in the trajectory, what happened to it in the graded answer (`used / weakened / omitted / overridden / not_found`), the workflow stage of the main failure, and a grader flag (suspected false negative / false positive / inconsistent judging). Coding is from the transcripts (code, outputs, reasoning, final answer); trials not read in full were coded from targeted searches (`coding_basis = grep`).

**Caveats that travel with every figure.**
- Grader child results are not stored by the platform; failure stages and grader flags are the analysts' judgement from answer text + score.
- Gemini and Muse record no visible reasoning and GPT very little, so "evidence found" for those models rests on code, outputs and final text only (undercount).
- Pass/fail and score are the platform's.

Colour: one validated categorical palette (blue, orange, aqua, yellow, magenta; adjacent CVD ΔE ≥ 11.8), greys for context; every coloured mark is also labelled.
''')

code(r'''
import glob, os, json, textwrap
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch, Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D

B = '/root/scratch/traj_v1'
OUT = f'{B}/figures'
os.makedirs(OUT, exist_ok=True)

# palette (validated with the dataviz validator: adjacent CVD dE >= 11.8; light surface)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
NAVY, PALE = '#0e3d7e', '#cce3fd'
INK, INK2, GRID, AXIS = '#191919', '#666666', '#e7e7e7', '#c2c2c2'
GREY, GREY_L = '#9a9a9a', '#d9d9d9'

plt.rcParams.update({
    'figure.dpi': 120, 'savefig.dpi': 300, 'font.family': 'DejaVu Sans', 'font.size': 9.5,
    'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left', 'text.color': INK,
    'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False,
})

def save(fig, name):
    fig.savefig(f'{OUT}/{name}.png', bbox_inches='tight', facecolor='white')
    fig.savefig(f'{OUT}/{name}.svg', bbox_inches='tight', facecolor='white')

def ribbon(ax, x0, y0a, y0b, x1, y1a, y1b, color, alpha=0.55, lw=0):
    """Filled cubic-Bezier band from vertical span (y0a..y0b) at x0 to (y1a..y1b) at x1."""
    xm = (x0 + x1) / 2
    verts = [(x0, y0a), (xm, y0a), (xm, y1a), (x1, y1a), (x1, y1b), (xm, y1b), (xm, y0b), (x0, y0b), (x0, y0a)]
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor='none', alpha=alpha, lw=lw))

# --- per-trial table
t = pd.read_csv(f'{B}/trials_master.csv')
t['family'] = t.model.str.extract(r'^(claude-\w+|gemini|gpt|grok|glm|kimi|deepseek|mistral|nemotron|muse|inkling)')[0]
t['vendor'] = np.select([t.family.str.startswith('claude'), t.family.eq('gpt'), t.family.eq('gemini')],
                        ['Anthropic (Claude)', 'OpenAI (GPT)', 'Google (Gemini)'], 'Other / open-weight')
t['passed_b'] = t.passed.astype(str).str.lower().eq('true')
done = t[t.status == 'completed'].copy()

# --- eval labels: food / intervention, and short scientific question
EVALS = {
 'dietbench_durian_stool_raw_response_persistence_lh02': ('Durian', 'raw stool LC-MS', 'Response & washout persistence'),
 'apples_avag_lh01': ('Apples', 'raw urine LC-MS', 'Why urinary response differs'),
 'db_R22_hemp_hull_plasma_marker_individual_response_lh01': ('Hemp hull', 'plasma LC-MS', 'Dose marker of intake'),
 'db_R21_mycoprotein_attribution_lh01': ('Mycoprotein', 'urine + stool, 16S', 'Attributable responders'),
 'db_R43_barley_bileacid_lh01': ('Barley', 'stool bile acids + 16S', 'Why some bile acids lag'),
 'db_fibermulti_bileacid_raw_lh04': ('Inulin vs arabinoxylan', 'raw bile-acid LC-MS', 'Fibre-specific bile-acid shift'),
 'dietbench_fiber_dependent_microbial_metabolite_recovery_lh01': ('Fibre after antibiotics', 'stool + plasma', 'Fibre-dependent recovery'),
 'db_aronia_tolerability_specific_effects_lh01': ('Aronia juice', 'plasma NMR', 'Who changed, and which lipoprotein'),
 'dietbench_beam_keto_stool_metabolome_response_departures_lh01': ('Ketogenic diet (BEAM)', 'raw stool LC-MS', 'Departures from response'),
 'db_stak_fecal_metabolome_change_lh01': ('Ketogenic diets (STAK)', 'raw stool LC-MS', 'Shared vs diet-specific change'),
 'db_R28_upf_entry_departure_lh01': ('Ultra-processed vs unprocessed', 'plasma metabolome', 'Which diet departs from entry'),
 'db_R30_fastreset_lh03': ('Fasting-mimicking programme', 'clinical + microbiome', 'Who responds and why'),
 'db_R38_stoolfood_diet_enterolactone_lh04': ('Lignan foods (stool DNA)', 'stool DNA + serum', 'Low enterolactone: intake or microbes'),
 'db_R44_ibdmdb_lactose_lh01': ('Dairy / lactose (IBD)', 'stool metabolome + diet', 'Within-person diet signal'),
 'db_R54_prince_uc_2fl_tx_response_lh01': ("2'-FL in ulcerative colitis", 'microbiome + NMR', 'Who responds vs comparator'),
 'db_calres_restriction_expansion_lh02': ('Very-low-calorie diet', 'raw 16S + load', 'Diversity under restriction'),
 'db_carb_gl_lipidomics_lh01': ('High vs low glycaemic load', 'plasma lipidomics', 'Real individual heterogeneity?'),
 'dime_03_habitual_level_response': ('Habitual bioactives (DIME)', 'urine metabolomics', 'Habitual level vs response'),
}
t['food'] = t['eval'].map(lambda e: EVALS[e][0]); done['food'] = done['eval'].map(lambda e: EVALS[e][0])
print(f"{len(t)} trials, {len(done)} completed, {int(done.passed_b.sum())} passed")
''')

md(r'''
## Figure 1 — Food-to-failure atlas: *where scientific agents lose the thread*

**What it shows.** Each of the 18 evals (top, labelled by food or intervention, with its pass rate) is linked to the workflow stage where its failed trials' **main** failure sits (bottom). Ribbon width = number of failed trials. Stages, in workflow order:
metadata validation → comparator / estimand → evidence integration → mechanism selection → final answer (+ operational: timeouts, no answer).

**How.** `failure_stage` from the per-trial coding (`coding/*.csv`), completed + timed-out trials that did not pass. Evals are ordered by their dominant stage to minimise crossings.

*Tweak vs the brief:* the illustrated food icons are replaced by typographic labels plus a pass-rate tick so the figure stays data-driven and reproducible; an image-generation prompt for an illustrated editorial version is given at the end of the notebook.
''')

code(r'''
cod = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f'{B}/coding/*.csv'))], ignore_index=True)
cod['passed_b'] = cod.passed.astype(str).str.lower().eq('true')
cod['food'] = cod['eval'].map(lambda e: EVALS[e][0])
print(cod.groupby('eval').size().rename('rows').to_string())
print('\ncoding basis (read = decision sections read; grep = targeted transcript search):', cod.coding_basis.value_counts().to_dict())
print('\noutcome by eval:'); print(pd.crosstab(cod.food, cod.outcome).to_string())
STAGES = ['metadata_validation', 'comparator_estimand', 'evidence_integration', 'mechanism_selection', 'final_answer', 'operational']
STAGE_LBL = {'metadata_validation': 'Metadata\nvalidation', 'comparator_estimand': 'Comparator /\nestimand',
             'evidence_integration': 'Evidence\nintegration', 'mechanism_selection': 'Mechanism\nselection',
             'final_answer': 'Final\nanswer', 'operational': 'Operational'}
STAGE_COL = dict(zip(STAGES, [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREY]))
fails = cod[(~cod.passed_b) & cod.status.isin(['completed', 'timed_out'])].copy()
fails['failure_stage'] = fails.failure_stage.where(fails.failure_stage.isin(STAGES), 'operational')
flow = fails.groupby(['food', 'failure_stage']).size().unstack(fill_value=0).reindex(columns=STAGES, fill_value=0)
print(flow.to_string())
''')

code(r'''
def atlas(flow, cod):
    """Horizontal bipartite flow: foods (left) -> failure stage (right)."""
    stats = cod[cod.status.isin(['completed', 'timed_out'])].groupby('food').agg(n=('passed_b', 'size'), p=('passed_b', 'sum'))
    dom = flow.idxmax(axis=1).map(STAGES.index)
    share = flow.max(axis=1) / flow.sum(axis=1)
    order = pd.DataFrame({'dom': dom, 'share': -share}).sort_values(['dom', 'share']).index.tolist()
    total = int(flow.values.sum()); st_tot = flow.sum(axis=0)
    H = 1.0; padF = 0.012; padS = 0.045
    k = (H - padF * (len(order) - 1)) / total           # height per trial (both sides share the scale)
    fig, ax = plt.subplots(figsize=(13, 9.6)); ax.axis('off')
    xL, xR, nw = 0.0, 1.0, 0.012
    ax.set_xlim(-0.6, 1.36); ax.set_ylim(-0.1, 1.13)
    # stage node tops (centred block)
    sh = st_tot * k; tot_s = sh.sum() + padS * (len(STAGES) - 1)
    stop, y = {}, (H + tot_s) / 2
    for s in STAGES:
        stop[s] = y; y -= sh[s] + padS
    scur = dict(stop)
    y = H
    for f in order:
        fh = flow.loc[f].sum() * k; fcur = y
        for s in STAGES:
            c = flow.loc[f, s]
            if c == 0: continue
            h = c * k
            ribbon(ax, xL + nw, fcur, fcur - h, xR, scur[s], scur[s] - h, STAGE_COL[s], alpha=0.5)
            fcur -= h; scur[s] -= h
        ax.add_patch(Rectangle((xL, y - fh), nw, fh, color=NAVY, lw=0))
        n, p = stats.loc[f, 'n'], stats.loc[f, 'p']
        ax.text(xL - 0.012, y - fh / 2, f, ha='right', va='center', fontsize=9.3, color=INK)
        ax.text(xL - 0.012, y - fh / 2 - 0.0, '', ha='right')
        ax.text(-0.595, y - fh / 2, f'{p}/{n}', ha='left', va='center', fontsize=8, color=INK2)
        y -= fh + padF
    for s in STAGES:
        ax.add_patch(Rectangle((xR, stop[s] - sh[s]), nw, sh[s], color=STAGE_COL[s], lw=0))
        ax.text(xR + nw + 0.015, stop[s] - sh[s] / 2 + 0.012, STAGE_LBL[s].replace('\n', ' '), ha='left', va='bottom', fontsize=10.5, fontweight='bold')
        ax.text(xR + nw + 0.015, stop[s] - sh[s] / 2 + 0.008, f'{st_tot[s]} failed trials ({st_tot[s] / total:.0%})', ha='left', va='top', fontsize=8.8, color=INK2)
    ax.text(-0.595, H + 0.025, 'passed / graded', ha='left', va='bottom', fontsize=8, color=INK2)
    ax.text(-0.6, 1.125, 'Where scientific agents lose the thread', fontsize=16, fontweight='bold', va='top')
    ax.text(-0.6, 1.085, f'{total} failed trials across 18 DietBench evals (37 model/harness configurations × 3 rounds), by the workflow stage '
            'where each trial\'s main failure sits. Ribbon height = failed trials.', fontsize=9, color=INK2, va='top')
    ax.text(-0.6, -0.08, 'Stage coded per trial from the trajectory (code, outputs, reasoning, final answer) against each eval\'s key; '
            'grader child results are not stored, so stages are analyst judgements.', fontsize=7.5, color=INK2)
    return fig

fig = atlas(flow, cod); save(fig, 'fig1_food_failure_atlas'); plt.show()
''')

md(r'''
## Figure 2 — From evidence found to the graded answer (Sankey)

**What it shows.** How the decisive evidence of each eval travels from the analysis into the final answer, pooled over all 18 evals.
Left: graded trials. Middle: whether the trajectory contains the eval's decisive evidence (`evidence_found`). Then what happened to it in the graded answer:
**used** (drives the answer), **weakened** (in the answer but hedged or contradicted by the headline), **omitted** (found, not in the graded field), **overridden** (found, then explicitly set aside for the label, a prior or a threshold). Right: outcome, separating clean passes/fails from trials where **grading itself is in question** (suspected false negative / false positive / inconsistent judging).

**How.** Columns `evidence_found`, `outcome`, `grader_flag` of the per-trial coding; widths proportional to trial counts; every node carries its denominator. Pass flags come from the platform results (they match `trials_master.csv` for all 1,998 trials). 192 of the 1,957 graded trials passed; 162 are shown as *Passed* and the other 30 sit under *Grading in question* because the analyst flagged them as possible false positives. Timed-out and platform-failed trials (41) are left out.
''')

code(r'''
g = cod[cod.status == 'completed'].copy()
g['found'] = np.where(g.evidence_found.astype(str).str.lower().eq('yes'), 'Evidence found', 'Evidence not found')
g['outcome'] = g.outcome.where(g.outcome.isin(['used', 'weakened', 'omitted', 'overridden']), 'not found / no answer')
g.loc[g.found == 'Evidence not found', 'outcome'] = 'not found / no answer'
flag = g.grader_flag.fillna('none').isin(['suspected_FN', 'suspected_FP', 'judge_inconsistent'])
g['final'] = np.select([g.passed_b & ~flag, ~g.passed_b & ~flag, flag], ['Passed', 'Failed', 'Grading in question'], default='Failed')
print(pd.crosstab(g.outcome, g.final, margins=True).to_string())
print('\nvisible reasoning share by outcome:\n', g.groupby('outcome').visible_reasoning.apply(lambda s: s.astype(str).str.lower().eq('yes').mean()).round(2).to_string())
''')

code(r'''
def sankey(g):
    cols = [['All graded trials'], ['Evidence found', 'Evidence not found'],
            ['used', 'weakened', 'omitted', 'overridden', 'not found / no answer'],
            ['Passed', 'Grading in question', 'Failed']]
    col_of = {n: i for i, c in enumerate(cols) for n in c}
    color = {'Evidence found': NAVY, 'Evidence not found': GREY, 'used': BLUE, 'weakened': AQUA, 'omitted': YELLOW,
             'overridden': ORANGE, 'not found / no answer': GREY_L, 'Passed': BLUE, 'Failed': GREY, 'Grading in question': MAGENTA,
             'All graded trials': NAVY}
    N = len(g)
    links = []
    for a, b in [('All graded trials', None)]:
        pass
    c1 = g.groupby('found').size()
    links += [('All graded trials', k, v) for k, v in c1.items()]
    c2 = g.groupby(['found', 'outcome']).size()
    links += [(a, b, v) for (a, b), v in c2.items()]
    c3 = g.groupby(['outcome', 'final']).size()
    links += [(a, b, v) for (a, b), v in c3.items()]
    size = {}
    for c in cols:
        for n in c:
            size[n] = N if n == 'All graded trials' else (g.found.eq(n).sum() if n in c1 else (g.outcome.eq(n).sum() if col_of[n] == 2 else g.final.eq(n).sum()))
    H, pad = 1.0, 0.035
    scale = (H - pad * 4) / N
    xs = [0, 1.0, 2.2, 3.55]
    nw = 0.045
    top = {}
    for i, c in enumerate(cols):
        present = [n for n in c if size[n] > 0]
        tot = sum(size[n] for n in present) * scale + pad * (len(present) - 1)
        y = (H + tot) / 2
        for n in present:
            top[n] = y; y -= size[n] * scale + pad
    fig, ax = plt.subplots(figsize=(13, 6.6)); ax.axis('off'); ax.set_xlim(-0.35, 4.35); ax.set_ylim(-0.16, 1.16)
    out_c = {n: top[n] for n in top}; in_c = {n: top[n] for n in top}
    order_rank = {n: k for c in cols for k, n in enumerate(c)}
    for a, b, v in sorted(links, key=lambda l: (col_of[l[0]], order_rank[l[0]], order_rank[l[1]])):
        h = v * scale
        y0, y1 = out_c[a], in_c[b]
        x0, x1 = xs[col_of[a]] + nw, xs[col_of[b]]
        lc = color[b] if col_of[b] < 3 else color[a]
        ribbon(ax, x0, y0, y0 - h, x1, y1, y1 - h, lc, alpha=0.45)
        out_c[a] -= h; in_c[b] -= h
    for n in top:
        i = col_of[n]; h = size[n] * scale
        ax.add_patch(Rectangle((xs[i], top[n] - h), nw, h, color=color[n], lw=0))
        lbl = {'used': 'Used', 'weakened': 'Weakened', 'omitted': 'Omitted', 'overridden': 'Overridden',
               'not found / no answer': 'Not found / no answer'}.get(n, n)
        denom = N if i <= 1 or i == 3 else size['Evidence found'] if n != 'not found / no answer' else N
        pct = size[n] / denom
        txt = f'{lbl}\n{size[n]} / {denom}  ({pct:.0%})'
        if i == 0:
            ax.text(xs[i] - 0.02, top[n] - h / 2, f'All graded trials\nN = {N}', ha='right', va='center', fontsize=9.5)
        else:
            ax.text(xs[i] + nw + 0.02, top[n] - h / 2, txt, ha='left', va='center', fontsize=8.8, color=INK, zorder=5,
                    bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='none', alpha=0.88))
    ax.text(-0.35, 1.15, 'Evidence found is not evidence used', fontsize=15, fontweight='bold', va='top')
    ax.text(-0.35, 1.085, 'Decisive evidence of each eval, from the analysis into the graded answer; 18 DietBench evals, all models. '
            'Percentages in the outcome column are of trials where the evidence was found.', fontsize=9, color=INK2, va='top')
    ax.text(-0.35, -0.145, 'Used = drives the graded answer · Weakened = in the answer but hedged or contradicted by the headline · Omitted = found, absent from the graded field · '
            'Overridden = found, then set aside for the label, a prior or a threshold.\n"Grading in question" = analyst flagged a suspected false negative / false positive or inconsistent judging of near-identical answers. '
            'Gemini/Muse record no reasoning (evidence found is an undercount for them).', fontsize=7.5, color=INK2)
    return fig

fig = sankey(g); save(fig, 'fig2_evidence_sankey'); plt.show()
''')

md(r'''
## Figure 3 — Where in the run the decisive evidence first appears

**What it shows.** For trials where the decisive evidence was found, the position of its first appearance as a share of the trajectory (tool call `found_step / total_steps`), split by what happened to it. Evidence that was later dropped did not surface at the last minute: the median first appearance is at 61–67% of the run for weakened/omitted/overridden versus 54% for used, so roughly a third of the run remained in which to carry it into the answer. Dropped evidence does surface somewhat later than used evidence, so late discovery may contribute; it does not explain most of the losses. Step positions come from the coding (often grep-located), so treat them as approximate.

**How.** `found_step`, `total_steps`, `outcome` from the coding; dots jittered vertically; black tick = median.
''')

code(r'''
e = g[(g.found == 'Evidence found') & g.outcome.isin(['used', 'weakened', 'omitted', 'overridden'])].copy()
e = e[pd.to_numeric(e.found_step, errors='coerce').notna() & (pd.to_numeric(e.total_steps, errors='coerce') > 0)]
e['pos'] = (pd.to_numeric(e.found_step) / pd.to_numeric(e.total_steps)).clip(0, 1)
OUTC = ['used', 'weakened', 'omitted', 'overridden']; OC = {'used': BLUE, 'weakened': AQUA, 'omitted': YELLOW, 'overridden': ORANGE}
fig, ax = plt.subplots(figsize=(9, 3.8))
rng = np.random.default_rng(7)
for i, o in enumerate(OUTC):
    d = e[e.outcome == o]
    ax.scatter(d.pos, i + rng.uniform(-0.22, 0.22, len(d)), s=14, color=OC[o], alpha=0.7, lw=0)
    if len(d):
        m = d.pos.median(); ax.plot([m, m], [i - 0.32, i + 0.32], color=INK, lw=2)
        ax.text(1.02, i, f'n = {len(d)}, median {m:.0%}', va='center', fontsize=8.5, color=INK2)
ax.set_yticks(range(4)); ax.set_yticklabels(['Used', 'Weakened', 'Omitted', 'Overridden'])
ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
ax.set_xlabel('first appearance of the decisive evidence (share of the trajectory\'s tool calls)')
ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True); ax.invert_yaxis()
ax.set_title('Dropped evidence surfaced with about a third of the run still to go')
save(fig, 'fig3_evidence_timing'); plt.show()
''')

md(r'''
## Figure 4 — One criterion away: score distribution of every graded trial

**What it shows.** Each dot is a graded trial (grader score = mean of grader children; all children must pass); blue = passed, grey = failed. The discrete score levels show how many checks a failed run missed. In several evals (durian, barley, BEAM, aronia) most failures cleared every check but one — usually the reasoning rubric. Evals sorted by pass rate; the fibre-after-antibiotics eval uses a continuous grader and passes below 1.

**How.** Platform `score` and `passed` from the manifest; dots jittered vertically.
''')

code(r'''
order = done.groupby('food').passed_b.mean().sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(10, 7.2))
rng = np.random.default_rng(3)
for i, f in enumerate(order):
    d = done[done.food == f]
    y = i + rng.uniform(-0.28, 0.28, len(d))
    ax.scatter(d.score[~d.passed_b], y[~d.passed_b.values], s=9, color=GREY, alpha=0.55, lw=0)
    ax.scatter(d.score[d.passed_b], y[d.passed_b.values], s=16, color=BLUE, alpha=0.95, lw=0)
    mf = d.score[~d.passed_b].median()
    ax.text(1.03, i, f'{d.passed_b.sum()}/{len(d)} pass · median failed score {mf:.2f}', va='center', fontsize=8, color=INK2)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
ax.set_xlim(-0.02, 1.02); ax.set_xlabel('grader score (mean over grader checks)')
ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=BLUE, label='passed'), Line2D([], [], marker='o', ls='', color=GREY, label='failed')],
          loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8.5)
ax.set_title('Partial credit: how close the failed runs came', pad=24)
save(fig, 'fig4_near_miss_scores'); plt.show()
''')

md(r'''
## Figure 5 — Cost of a correct answer: pass rate vs median cost per trial

**What it shows.** Each dot is one model/harness configuration (all 18 evals pooled). x = median cost per trial (log scale), y = pass rate. Labels on the strongest configurations; dashed lines would imply a projection, so iso-cost-per-pass guides are drawn as solid hairlines.

**How.** Manifest `cost_usd` and `passed`, completed trials.
''')

code(r'''
cfg = done.groupby(['config', 'vendor']).agg(n=('passed_b', 'size'), p=('passed_b', 'sum'), cost=('cost', 'median'), cost_sum=('cost', 'sum')).reset_index()
cfg['rate'] = cfg.p / cfg.n
VC = {'Anthropic (Claude)': BLUE, 'OpenAI (GPT)': ORANGE, 'Google (Gemini)': AQUA, 'Other / open-weight': GREY}
fig, ax = plt.subplots(figsize=(9, 5.6))
xs = np.logspace(np.log10(0.01), np.log10(40), 100)
for cpp in [10, 30, 100]:
    ax.plot(xs, np.clip(xs / cpp, 0, 1), color=GRID, lw=1, zorder=0)
    xx = min(40, 0.33 * cpp); ax.text(xx, xx / cpp + 0.008, f'${cpp} per pass', fontsize=7.5, color=INK2, rotation=0)
for v, c in VC.items():
    d = cfg[cfg.vendor == v]
    ax.scatter(d.cost.clip(lower=0.01), d.rate, s=46, color=c, edgecolor='white', lw=1.2, label=v, zorder=3)
LAB = {'claude-fable-5-2__claude-code': (8, 2), 'claude-fable-5-2__pi': (8, -10), 'claude-opus-5-5__claude-code': (-8, 6),
       'claude-opus-5-5__pi': (-8, -12), 'gemini-4-carbon__pi': (8, 2), 'gpt-6.3-astra__pi': (8, -3),
       'gpt-6.1-terra__openai-codex': (8, 3), 'nemotron-3.5-lightning__pi': (8, 3)}
for _, r in cfg[cfg.config.isin(LAB)].iterrows():
    dx, dy = LAB[r.config]
    ax.annotate(r.config.replace('__', ' · '), (max(r.cost, 0.01), r.rate), xytext=(dx, dy), textcoords='offset points',
                fontsize=7.8, color=INK, ha='left' if dx > 0 else 'right')
ax.set_xscale('log'); ax.set_xlim(0.01, 40); ax.set_ylim(-0.01, 0.36)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
ax.set_xlabel('median cost per trial (USD, log scale)'); ax.set_ylabel('pass rate (18 evals pooled)')
ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(loc='upper left', fontsize=8.5)
ax.set_title('Pass rate vs cost per trial, by model configuration')
save(fig, 'fig5_cost_vs_pass'); plt.show()
''')

md(r'''
## Figure 6 — Difficulty map: pass rate per eval and model family

**What it shows.** Share of completed trials that passed, per eval (rows) and model family (columns); sequential blue (white = 0). Cell text = passes / completed, shown only where at least one trial passed. Rows and columns sorted by overall pass rate.

**How.** Manifest `passed`, completed trials.
''')

code(r'''
FAM = {'claude-opus': 'Claude Opus', 'claude-fable': 'Claude Fable', 'claude-sonnet': 'Claude Sonnet', 'gemini': 'Gemini', 'gpt': 'GPT'}
done['fam2'] = done.family.map(FAM).fillna('Open-weight & other')
pv = done.pivot_table(index='food', columns='fam2', values='passed_b', aggfunc=['sum', 'count'])
rate = pv['sum'] / pv['count']
rate = rate.loc[rate.mean(axis=1).sort_values(ascending=False).index, rate.mean(axis=0).sort_values(ascending=False).index]
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list('blue', ['#ffffff', '#cce3fd', '#84b9f3', '#338ced', '#1b64be', '#0e3d7e'])
fig, ax = plt.subplots(figsize=(8.6, 7.4))
im = ax.imshow(rate.values, cmap=cmap, vmin=0, vmax=0.8, aspect='auto')
for i, f in enumerate(rate.index):
    for j, c in enumerate(rate.columns):
        s, n = pv['sum'].loc[f, c], pv['count'].loc[f, c]
        if s > 0:
            ax.text(j, i, f'{int(s)}/{int(n)}', ha='center', va='center', fontsize=7.8, color='white' if rate.loc[f, c] > 0.45 else INK)
ax.set_xticks(range(len(rate.columns))); ax.set_xticklabels(rate.columns, rotation=30, ha='right')
ax.set_yticks(range(len(rate.index))); ax.set_yticklabels(rate.index)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-.5, len(rate.columns)), minor=True); ax.set_yticks(np.arange(-.5, len(rate.index)), minor=True)
ax.grid(which='minor', color='white', lw=2); ax.tick_params(which='minor', length=0); ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02); cb.outline.set_visible(False); cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
cb.set_label('pass rate', color=INK2)
ax.set_title('Difficulty map: which evals each model family can pass')
save(fig, 'fig6_difficulty_heatmap'); plt.show()
''')

md(r'''
## Figure 7 — Same model, different harness

**What it shows.** Pass rate of the same model on two agent harnesses (claude-code vs pi for Claude; openai-codex vs pi for GPT; grok_build vs pi for Grok). Line = difference. Harness changes little; the model dominates.

**How.** Manifest, completed trials, 18 evals pooled (n ≈ 50–54 per point).
''')

code(r'''
hh = done.groupby(['model', 'harness']).agg(n=('passed_b', 'size'), p=('passed_b', 'sum')).reset_index()
hh['rate'] = hh.p / hh.n
pairs = []
for m, d in hh.groupby('model'):
    if len(d) == 2:
        other = d[d.harness != 'pi'].iloc[0]; pi = d[d.harness == 'pi'].iloc[0]
        pairs.append((m, other.harness, other.rate, other.p, other.n, pi.rate, pi.p, pi.n))
pp = pd.DataFrame(pairs, columns=['model', 'native', 'r_native', 'p_native', 'n_native', 'r_pi', 'p_pi', 'n_pi']).sort_values('r_native')
fig, ax = plt.subplots(figsize=(8.4, 4.8))
for i, r in enumerate(pp.itertuples()):
    ax.plot([r.r_native, r.r_pi], [i, i], color=AXIS, lw=2, zorder=1)
    ax.scatter(r.r_native, i, s=55, color=NAVY, zorder=3, edgecolor='white', lw=1.2)
    ax.scatter(r.r_pi, i, s=55, color=ORANGE, zorder=3, edgecolor='white', lw=1.2)
    ax.text(0.345, i, f'{r.native}: {r.p_native}/{r.n_native} · pi: {r.p_pi}/{r.n_pi}', va='center', fontsize=7.8, color=INK2)
ax.set_yticks(range(len(pp))); ax.set_yticklabels(pp.model)
ax.set_xlim(-0.01, 0.34); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=NAVY, label="vendor's own harness (claude-code / codex / grok_build)"),
                   Line2D([], [], marker='o', ls='', color=ORANGE, label='pi harness')], loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8.3, frameon=False)
ax.set_xlabel('pass rate (18 evals pooled)')
ax.set_title('Same model, different harness', pad=30, loc='left')
save(fig, 'fig7_harness_dumbbell'); plt.show()
''')

md(r'''
## Figure 8 — Effort and outcome per eval

**What it shows.** Median wall-clock minutes of passing (blue) vs failing (grey) trials, per eval with ≥ 3 passes. In most evals passes take longer; in a few (e.g. high vs low glycaemic load) failures took *longer* — extra analysis built the invalid comparison.

**How.** Manifest `duration_seconds`, completed trials; log scale.
''')

code(r'''
ef = done.groupby(['food', 'passed_b']).dur_min.median().unstack()
cnt = done.groupby('food').passed_b.sum()
ef = ef[cnt.reindex(ef.index) >= 3].dropna()
ef['ratio'] = ef[True] / ef[False]; ef = ef.sort_values('ratio')
fig, ax = plt.subplots(figsize=(8.6, 5.4))
for i, (f, r) in enumerate(ef.iterrows()):
    ax.plot([r[False], r[True]], [i, i], color=AXIS, lw=2, zorder=1)
    ax.scatter(r[False], i, s=50, color=GREY, zorder=3, edgecolor='white', lw=1.2)
    ax.scatter(r[True], i, s=50, color=BLUE, zorder=3, edgecolor='white', lw=1.2)
    ax.text(260, i, f'×{r.ratio:.1f}', va='center', fontsize=8.3, color=INK2)
ax.set_xscale('log'); ax.set_xlim(4, 240)
ax.set_yticks(range(len(ef))); ax.set_yticklabels(ef.index)
ax.set_xlabel('median minutes per trial (log scale)'); ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=BLUE, label='passed'), Line2D([], [], marker='o', ls='', color=GREY, label='failed')],
          loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8.5)
ax.set_title('More time usually means a pass — but not always', pad=24)
save(fig, 'fig8_effort_vs_outcome'); plt.show()
''')

md(r'''
## Figure 9 — Failure-stage profile by model family

**What it shows.** For each model family, the share of its failed trials attributed to each workflow stage (100% bars). Reveals style differences: e.g. families that measure correctly but over-commit to a mechanism vs families that hedge in the final answer.

**How.** `failure_stage` from the coding, failed completed/timed-out trials, joined to model family.
''')

code(r'''
fails['family'] = fails.config.str.split('__').str[0].str.extract(r'^(claude-\w+|gemini|gpt|grok|glm|kimi|deepseek|mistral|nemotron|muse|inkling)')[0]
fails['fam2'] = fails.family.map(FAM).fillna('Open-weight & other')
prof = fails.groupby(['fam2', 'failure_stage']).size().unstack(fill_value=0).reindex(columns=STAGES, fill_value=0)
prof = prof.div(prof.sum(axis=1), axis=0)
famorder = ['Claude Opus', 'Claude Fable', 'Claude Sonnet', 'Gemini', 'GPT', 'Open-weight & other']
prof = prof.reindex([f for f in famorder if f in prof.index])
fig, ax = plt.subplots(figsize=(10, 4.2))
left = np.zeros(len(prof))
for s in STAGES:
    v = prof[s].values
    ax.barh(range(len(prof)), v, left=left, color=STAGE_COL[s], edgecolor='white', lw=2, height=0.62, label=STAGE_LBL[s].replace('\n', ' '))
    for i, (l, w) in enumerate(zip(left, v)):
        if w >= 0.08: ax.text(l + w / 2, i, f'{w:.0%}', ha='center', va='center', fontsize=8, color='white' if s in ('metadata_validation',) else INK)
    left += v
nfail = fails.groupby('fam2').size()
ax.set_yticks(range(len(prof))); ax.set_yticklabels([f'{f}  (n={nfail[f]})' for f in prof.index]); ax.invert_yaxis()
ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}')); ax.spines['left'].set_visible(False)
ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=6, fontsize=8, handlelength=1.2, columnspacing=1.0)
ax.set_title('Where each model family fails (share of its failed trials)', pad=26)
save(fig, 'fig9_family_failure_profile'); plt.show()
''')

md(r'''
## Image-generation prompt for an illustrated editorial version of Figure 1 (optional)

Use the data-driven Figure 1 as the layout reference; the prompt keeps numbers out so a generator cannot invent them.

> Create a clean horizontal scientific editorial infographic titled "Where scientific agents lose the thread." Along the top, a row of eighteen small, restrained flat-vector food and intervention icons in one line weight: durian, apples, hemp seeds, mycoprotein, barley grains, inulin/arabinoxylan fibre, a bowl of mixed fibre, aronia berries in a glass of juice, two ketogenic plates, a processed-food tray beside a whole-food plate, a fasting clock, flax/rye/sesame seeds, a glass of milk, a breast-milk-sugar molecule, a small calorie-restricted meal, a low- and high-glycaemic plate pair, and a urine sample cup. Below, five rounded workflow boxes left to right: "Metadata validation", "Comparator / estimand", "Evidence integration", "Mechanism selection", "Final answer", plus a small grey "Operational" box. Thin curved ribbons connect each icon to one or two boxes; ribbon widths vary. Palette: navy, muted orange, pale blue, aqua, soft yellow and grey on a white background; flat vector; no gradients, no shadows, no decorative AI imagery, no people; generous whitespace for labels; publication quality for a research blog.

## Other figure ideas from these trajectories (not generated here)
- **Reasoning-to-answer diff**: for a few hallmark runs, a two-column excerpt (reasoning vs graded JSON) with the dropped sentence highlighted — the qualitative companion to Fig. 2.
- **Trajectory timelines**: horizontal tool-call strips per run (read data → preprocess → model → write answer), coloured by phase, for one eval across models.
- **Rubric consistency pairs**: near-identical answer pairs with different scores (aronia, carb, R44, R54) as a small table/figure for grader-design discussions.
- **Detected-but-dropped rate by family** (needs visible reasoning; Claude/Grok/DeepSeek/GLM only).
''')

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = {'name': 'conda-default', 'display_name': 'Python (default)', 'language': 'python'}
path = f'{B}/figures/dietbench_v1_figures.ipynb'
NotebookClient(nb, timeout=900, kernel_name='conda-default', resources={'metadata': {'path': f'{B}/figures'}}).execute()
nbf.write(nb, path)
print('wrote', path)
