"""Draw token-aligned training and diagnostics from the durable JSONL records."""
import argparse
from collections import deque
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


COLORS = {'Adaptive loop': '#185f94', 'Fixed R=1': '#a3491f'}


def read(path):
    events = {}
    if not path.exists():
        return []
    with path.open() as source:
        for line in source:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith('\n'):
                    break
                raise
            step = row['step']
            if row['kind'] == 'session':
                events = {key: val for key, val in events.items() if key[0] <= step}
                continue
            events[(step, row['loops'], row['kind'])] = row
    return list(events.values())


def fixed_r1_directory(root):
    parallel = root / 'fixed_r1_parallel'
    canonical = root / 'fixed_r1'
    if (parallel / 'final.pt').is_file():
        return parallel
    if (parallel / 'log.jsonl').is_file() and not (canonical / 'final.pt').is_file():
        return parallel
    return canonical


def series(events, key):
    selected = [r for r in events if key in r]
    return [r['tokens'] / 1e9 for r in selected], [r[key] for r in selected]


def curve(ax, events, key, label, **kwargs):
    x, y = series(events, key)
    if x:
        ax.plot(x, y, label=label, **kwargs)


def decorate(ax, title, ylabel, marks=()):
    ax.set_title(title, loc='left', fontsize=12, weight='semibold')
    ax.set_ylabel(ylabel)
    ax.set_xlabel('Training target tokens (billions)')
    for x in marks:
        ax.axvline(x, color='#8f949a', linestyle=':', linewidth=1, zorder=0)
    ax.grid(True, alpha=0.19)
    ax.spines[['top', 'right']].set_visible(False)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='best', fontsize=8, frameon=False)


def write_figure(fig, output, name):
    for ext in ('png', 'pdf'):
        file = output / f'{name}.{ext}'
        temporary = output / f'.{name}.{ext}.{os.getpid()}.tmp'
        fig.savefig(temporary, dpi=190, format=ext, bbox_inches='tight')
        temporary.replace(file)
    plt.close(fig)


def loss_panels(branches, output):
    primary = branches['Adaptive loop']
    evaluations = [row for row in primary if row['kind'] == 'eval']
    if not evaluations:
        return
    changes = [row for row in primary if row['kind'] == 'loop_added']
    zoom_start = evaluations[-min(9, len(evaluations))]['tokens']
    rounds = sorted({row['loops'] for row in evaluations})
    palette = plt.get_cmap('tab10')

    def heldout(ax, key, title, start=0):
        for index, loops in enumerate(rounds):
            rows = [row for row in evaluations if row['loops'] == loops and row['tokens'] >= start]
            curve(ax, rows, key, f'R={loops}', color=palette(index % 10), lw=1.8, marker='o', ms=4)
        fixed = [row for row in branches['Fixed R=1'] if row['kind'] == 'eval' and row['tokens'] >= start]
        curve(ax, fixed, key, 'Fixed R=1', color=COLORS['Fixed R=1'], lw=1.6, ls='--', marker='s', ms=4)
        jump_key = {'eval/loss': 'eval/loss_after_add', 'eval/low_loss': 'eval_after_add/low_loss'}[key]
        jumps = [row for row in changes if row['tokens'] >= start and jump_key in row]
        if jumps:
            ax.scatter([row['tokens'] / 1e9 for row in jumps], [row[jump_key] for row in jumps],
                       marker='D', s=35, facecolors='white', edgecolors='#5a4973',
                       label='Immediately after adding a loop', zorder=4)
        decorate(ax, title, 'NLL (nats/token)', [row['tokens'] / 1e9 for row in jumps])

    overall = plt.figure(figsize=(12, 7.2), layout='constrained')
    top, left, right = overall.subplot_mosaic('TT\nLZ').values()
    overall.suptitle('Overall next-token loss', x=0.025, ha='left', fontsize=17, weight='semibold')
    for label, events in branches.items():
        train = [row for row in events if row['kind'] == 'train']
        tokens, values = series(train, 'train/loss')
        if not values:
            continue
        recent = deque(maxlen=10)
        trend = []
        for value in values:
            recent.append(value)
            trend.append(sum(recent) / len(recent))
        top.plot(tokens, values, color=COLORS[label], alpha=0.22, lw=0.65)
        top.plot(tokens, trend, color=COLORS[label], lw=1.2, label=f'{label}, 10-point mean')
    decorate(top, 'Training loss', 'NLL (nats/token)', [row['tokens'] / 1e9 for row in changes])
    heldout(left, 'eval/loss', 'Held-out loss | full run')
    heldout(right, 'eval/loss', 'Held-out loss | recent evaluations', zoom_start)
    write_figure(overall, output, '03_overall_loss')

    latest_low = next((row for row in reversed(evaluations) if 'eval/low_tokens' in row), None)
    if latest_low is not None:
        low, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout='constrained')
        low.suptitle(f'Low-frequency target loss | {latest_low["eval/low_tokens"]:,} held-out positions per evaluation',
                     x=0.025, ha='left', fontsize=16, weight='semibold')
        heldout(axes[0], 'eval/low_loss', 'Full run')
        heldout(axes[1], 'eval/low_loss', 'Recent evaluations', zoom_start)
        write_figure(low, output, '04_low_frequency_loss')


def teacher_sae_panel(root, branches, output):
    path = root / 'teacher_sae'
    labels = path / 'labels.json'
    if not labels.exists():
        return
    meta = json.loads(labels.read_text())
    replay = path / 'points.json'
    rows = {
        ('Adaptive loop', r['step'], r['loops'], r['kind']): r
        for r in (json.loads(replay.read_text()) if replay.exists() else [])
    }
    for branch, events in branches.items():
        for event in events:
            if event['kind'] == 'eval' and 'eval/sae_rare_loss' in event:
                rows[(branch, event['step'], event['loops'], 'eval')] = event
            if event['kind'] == 'loop_added' and 'eval_after_add/sae_rare_loss' in event:
                values = {k.replace('eval_after_add/', 'eval/'): v for k, v in event.items()
                          if k.startswith('eval_after_add/sae_')}
                rows[(branch, event['step'], event['loops'], 'loop_added')] = {**event, **values}
    if not rows:
        return

    traced = sorted(rows.items(), key=lambda entry: (entry[0][1], entry[0][2], entry[0][3], entry[0][0]))
    adaptive = [row for key, row in traced if key[0] == 'Adaptive loop']
    fixed = [row for key, row in traced if key[0] == 'Fixed R=1' and row['kind'] == 'eval']
    rounds = sorted({row['loops'] for row in adaptive})
    palette = plt.get_cmap('tab10')
    fig, (main, control) = plt.subplots(1, 2, figsize=(12, 4.9), layout='constrained')
    fig.suptitle('Next-token loss by teacher SAE activation', x=0.025, ha='left', fontsize=16, weight='semibold')
    for i, loops in enumerate(rounds):
        color = palette(i % 10)
        trained = [row for row in adaptive if row['loops'] == loops and row['kind'] == 'eval']
        curve(main, trained, 'eval/sae_rare_loss', f'R={loops}', color=color, lw=1.8, marker='o', ms=4)
        entry = next((row for row in adaptive if row['loops'] == loops and row['kind'] == 'loop_added'), None)
        if entry is not None and trained:
            curve(main, [entry, trained[0]], 'eval/sae_rare_loss', None, color=color, lw=1.4, ls=':', alpha=0.75)
    for kind, marker, label in [('loop_added', 'D', 'Added loop, before updates'),
                                ('loop_removed', 'v', 'Loop disabled at same checkpoint')]:
        probes = [row for row in adaptive if row['kind'] == kind]
        x, y = series(probes, 'eval/sae_rare_loss')
        if x:
            main.scatter(x, y, marker=marker, facecolors='white', edgecolors='#5a4973', s=36, label=label, zorder=4)
    curve(main, fixed, 'eval/sae_rare_loss', 'Fixed R=1', color=COLORS['Fixed R=1'], lw=1.6, ls='--', marker='s', ms=4)
    native = [row for row in adaptive if row['kind'] == 'eval']
    for key, label, color in [('sae_rare_matched', 'Low-frequency activation', '#185f94'),
                              ('sae_control', 'No low-frequency activation', '#5f6b62')]:
        curve(control, native, f'eval/{key}_loss', label, color=color, lw=1.8, marker='o', ms=4)
        curve(control, fixed, f'eval/{key}_loss', f'{label}, fixed R=1', color=color, lw=1.6, ls='--', marker='s', ms=4)
    marks = [row['tokens'] / 1e9 for row in adaptive if row['kind'] == 'loop_added']
    decorate(main, f'All flagged prefixes | {meta["rare_positions"]:,} positions', 'NLL (nats/token)', marks)
    decorate(control, f'Exact target-ID match | {meta["matched_positions_per_group"]:,} per group', 'NLL (nats/token)', marks)
    write_figure(fig, output, '05_teacher_sae_context_loss')

    columns = ['branch', 'kind', 'step', 'tokens', 'loops', 'trained_loops', 'source',
               'eval/sae_rare_loss', 'eval/sae_rare_tokens', 'eval/sae_rare_matched_loss',
               'eval/sae_rare_matched_tokens', 'eval/sae_control_loss', 'eval/sae_control_tokens']
    temp = output / f'.teacher_sae_points.{os.getpid()}.tmp'
    with temp.open('w', newline='') as file:
        table = csv.DictWriter(file, columns, extrasaction='ignore')
        table.writeheader()
        table.writerows({'branch': key[0], 'source': 'training_eval', **row} for key, row in traced)
    temp.replace(output / 'teacher_sae_points.csv')


def paired_loss_panel(root, branches, output):
    adaptive = branches['Adaptive loop']
    switch = next((row for row in adaptive if row['kind'] == 'loop_added' and row['loops'] == 2), None)
    if switch is None:
        return
    start = switch['step']
    origin = switch['tokens']
    next_plateau = next((row for row in adaptive if row['kind'] == 'plateau' and row['loops'] == 2), None)
    end = next_plateau['step'] if next_plateau else max(row['step'] for row in adaptive)
    replay_file = root / 'teacher_sae/points.json'
    replay = {(row['step'], row['loops'], row['kind']): row
              for row in (json.loads(replay_file.read_text()) if replay_file.exists() else [])}

    def with_teacher(row):
        observed = replay.get((row['step'], row['loops'], row['kind']), {})
        sae = {key: value for key, value in observed.items() if key.startswith('eval/sae_')}
        return {**sae, **row}

    shared = with_teacher(next(row for row in adaptive
                               if row['kind'] == 'eval' and row['loops'] == 1 and row['step'] == start))
    entry = with_teacher(switch)
    entry['eval/loss'] = switch['eval/loss_after_add']
    entry.update({key.replace('eval_after_add/', 'eval/'): value for key, value in switch.items()
                  if key.startswith('eval_after_add/sae_')})
    r1 = {origin: shared}
    r1.update({row['tokens']: row for row in branches['Fixed R=1']
               if row['kind'] == 'eval' and row['loops'] == 1 and start <= row['step'] <= end})
    r2 = {row['tokens']: with_teacher(row) for row in adaptive
          if row['kind'] == 'eval' and row['loops'] == 2 and start < row['step'] <= end}
    colors = {'R=1': '#185f94', 'R=2': '#b24d28'}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), layout='constrained')
    fig.suptitle(f'R=1 and R=2 from the same checkpoint at step {start:,}',
                 x=0.025, ha='left', fontsize=17, weight='semibold')
    panels = [('eval/loss', 'All held-out targets', 'eval/tokens'),
              ('eval/sae_rare_loss', 'Teacher SAE low-frequency activation', 'eval/sae_rare_tokens')]
    for ax, (metric, title, count) in zip(axes, panels):
        x1 = [(tokens, row[metric]) for tokens, row in sorted(r1.items()) if metric in row]
        x2 = [(tokens, row[metric]) for tokens, row in sorted(r2.items()) if metric in row]

        def trace(points, **kwargs):
            if points:
                ax.plot([(tokens - origin) / 1e9 for tokens, _ in points],
                        [loss for _, loss in points], **kwargs)

        if len(x1) > 1:
            trace(x1, color=colors['R=1'], marker='s', ms=4, lw=2, label='Continue at R=1')
        else:
            trace(x1, color=colors['R=1'], marker='s', ms=5, ls='none', label='Shared R=1 checkpoint')
            ax.text(0.035, 0.055, 'Fixed R=1 continuation pending', transform=ax.transAxes,
                    fontsize=9, color=colors['R=1'])
        trace(x2, color=colors['R=2'], marker='o', ms=4, lw=2, label='Continue at R=2')
        if metric in entry:
            trace([(origin, entry[metric])], color=colors['R=2'], marker='D', ms=6, mfc='white',
                  ls='none', label='R=2 before further training')
        if x2:
            tokens, value = x2[-1]
            ax.annotate(f'{value:.4f}', ((tokens - origin) / 1e9, value), xytext=(-8, 9),
                        textcoords='offset points', ha='right', color=colors['R=2'], fontsize=9)
        if shared.get(count):
            title += f' | {shared[count]:,} positions'
        decorate(ax, title, 'NLL (nats/token)')
        ax.set_xlabel('Training target tokens since fork (billions)')
    write_figure(fig, output, '06_paired_r1_r2_loss')

    table_rows = []
    for tokens in sorted(r1.keys() | r2.keys()):
        a, b = r1.get(tokens, {}), r2.get(tokens, {})
        row = {'step': (a or b)['step'], 'additional_targets': tokens - origin,
               'r1_source': ('shared_checkpoint' if a is shared else 'fixed_r1_eval') if a else ''}
        for metric, name, count in [('eval/loss', 'overall', 'eval/tokens'),
                                    ('eval/sae_rare_loss', 'teacher_sae_rare', 'eval/sae_rare_tokens')]:
            row[f'r1_{name}'] = a.get(metric)
            row[f'r2_{name}'] = b.get(metric)
            row[f'r2_initial_{name}'] = entry.get(metric) if tokens == origin else None
            row[f'r1_minus_r2_{name}'] = (a[metric] - b[metric]
                                          if metric in a and metric in b and count in a and a[count] == b.get(count) else None)
        table_rows.append(row)
    path = output / f'.paired_r1_r2_loss.{os.getpid()}.tmp'
    with path.open('w', newline='') as output_csv:
        writer = csv.DictWriter(output_csv, list(table_rows[0]))
        writer.writeheader()
        writer.writerows(table_rows)
    path.replace(output / 'paired_r1_r2_loss.csv')
    if next_plateau is not None:
        endpoint = next_plateau['tokens']
        if endpoint in r1 and endpoint in r2:
            a, b = r1[endpoint], r2[endpoint]
            pairs = [('eval/loss', 'eval/tokens'), ('eval/sae_rare_loss', 'eval/sae_rare_tokens'),
                     ('eval/sae_rare_matched_loss', 'eval/sae_rare_matched_tokens'),
                     ('eval/sae_control_loss', 'eval/sae_control_tokens')]
            metrics = {loss: a[loss] - b[loss] for loss, count in pairs
                       if loss in a and loss in b and count in a and a[count] == b.get(count)}
            result = {'start_step': start, 'endpoint_step': end, 'additional_targets': endpoint - origin,
                      'fixed_minus_r2': metrics, 'fixed_r1': a, 'r2': b}
            temp = output / f'.paired_r1_r2_endpoint.{os.getpid()}.tmp'
            temp.write_text(json.dumps(result, indent=2) + '\n')
            temp.replace(output / 'paired_r1_r2_endpoint.json')


def fork_loss_figures(root, branches, output):
    main = branches['Adaptive loop']
    switches = [row for row in main if row['kind'] == 'loop_added']
    if not switches:
        return
    replay_path = root / 'teacher_sae/points.json'
    replay = json.loads(replay_path.read_text()) if replay_path.is_file() else []
    main_evals = {(row['step'], row['loops']): row for row in replay if row['kind'] == 'eval'}
    for row in main:
        if row['kind'] == 'eval':
            key = (row['step'], row['loops'])
            main_evals[key] = {**main_evals.get(key, {}), **row}
    trace = sorted(main_evals.values(), key=lambda row: (row['step'], row['loops']))
    replay_entries = {(row['step'], row['loops']): row for row in replay if row['kind'] == 'loop_added'}
    forks = []
    for row in switches:
        current = (row['step'], row['loops'])
        parent = main_evals[(row['step'], row['loops'] - 1)]
        entry = {**replay_entries.get(current, {}), **row, 'eval/loss': row['eval/loss_after_add']}
        entry.update({key.replace('eval_after_add/', 'eval/'): value for key, value in row.items()
                      if key.startswith('eval_after_add/')})
        forks.append((parent, entry))
    parents = {parent['loops']: parent for parent, _ in forks}
    control_colors = {1: '#176697', 2: '#13785c'}
    metrics = [
        ('eval/loss', 'eval/tokens', 'Overall held-out loss', '07_forks_overall_loss'),
        ('eval/low_loss', 'eval/low_tokens', 'Low-frequency target token loss', '08_forks_low_token_loss'),
        ('eval/sae_rare_loss', 'eval/sae_rare_tokens', 'Teacher SAE low-frequency context loss', '09_forks_teacher_feature_loss'),
    ]
    for metric, count, title, filename in metrics:
        total = next((row[count] for row in reversed(trace) if count in row), None)
        if total is None:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(12.9, 5.2), layout='constrained')
        fig.suptitle(f'{title} | {total:,} held-out positions per evaluation', x=0.025, ha='left',
                     fontsize=16, weight='semibold')
        for ax, first_token, detail in [(axes[0], 0, False), (axes[1], forks[0][0]['tokens'], True)]:
            def measured(rows, color, marker, label):
                points = [row for row in rows if row['tokens'] >= first_token and metric in row]
                if not points:
                    return False
                x, y, previous = [], [], None
                for row in points:
                    if previous is not None and row['step'] - previous > 1000:
                        x.append(float('nan'))
                        y.append(float('nan'))
                    x.append(row['tokens'] / 1e9)
                    y.append(row[metric])
                    previous = row['step']
                ax.plot(x, y, color=color, marker=marker, ms=4, lw=1.9, label=label)
                return True

            label = 'Adaptive loop count'
            main_color = '#ad4929'
            for loops in sorted({row['loops'] for row in trace}):
                if measured([row for row in trace if row['loops'] == loops], main_color, 'o', label):
                    label = None
            for loops, color in control_colors.items():
                if loops not in parents:
                    continue
                parent = parents[loops]
                control = {row['step']: row for row in branches.get(f'Fixed R={loops}', ())
                           if row['kind'] == 'eval' and row['step'] >= parent['step'] and metric in row}
                label = f'Fixed R={loops}' if max(control, default=parent['step']) > parent['step'] else f'Fixed R={loops} at fork'
                control.setdefault(parent['step'], parent)
                measured([control[step] for step in sorted(control)], color, 's' if loops == 1 else '^', label)

            first_entry = first_parent = True
            for parent, entry in forks:
                x = parent['tokens'] / 1e9
                ax.axvline(x, color='#9d9a92', lw=0.9, ls=':', zorder=0)
                ax.annotate(f'{parent["step"]:,}\nR={parent["loops"]} to {entry["loops"]}', (x, 0.97),
                            xycoords=('data', 'axes fraction'), xytext=(6, 0), textcoords='offset points',
                            va='top', fontsize=8.5, color='#42413e')
                if metric in parent:
                    ax.scatter(x, parent[metric], s=60, facecolors='none', edgecolors='#32312e', lw=1.1,
                               zorder=5, label='Shared fork checkpoint' if first_parent else None)
                    first_parent = False
                if not detail and metric in entry:
                    ax.scatter(x, entry[metric], s=45, marker='D', facecolors='white', edgecolors=main_color,
                               zorder=4, label='After adding a loop, before updates' if first_entry else None)
                    first_entry = False
            ax.set_title('Full training history' if not detail else f'Branch detail from step {forks[0][0]["step"]:,}',
                         loc='left', fontsize=11.5, weight='semibold')
            ax.set_xlabel('Cumulative training target tokens (billions)')
            ax.set_ylabel('NLL (nats/token)')
            ax.margins(x=0.055, y=0.13)
            ax.grid(alpha=0.17)
            ax.spines[['top', 'right']].set_visible(False)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='outside lower center', ncol=3, frameon=False, fontsize=9)
        write_figure(fig, output, filename)


def draw(root, output):
    output.mkdir(parents=True, exist_ok=True)
    branches = {'Adaptive loop': read(root / 'main/log.jsonl'),
                'Fixed R=1': read(fixed_r1_directory(root) / 'log.jsonl')}
    if not branches['Adaptive loop']:
        raise ValueError('No formal adaptive-loop training events')
    changes = [r for r in branches['Adaptive loop'] if r['kind'] == 'loop_added']
    marks = [r['tokens'] / 1e9 for r in changes]
    complete = (root / 'receipts/completed.json').is_file()
    quality, qa = plt.subplots(2, 2, figsize=(12, 7.3), layout='constrained')
    quality.suptitle('Looped dense Transformer on DCLM' + ('' if complete else ' | progress snapshot'), x=0.03, ha='left')
    for label, events in branches.items():
        color = COLORS[label]
        curve(qa[0, 0], events, 'train/loss', label, color=color, alpha=0.7, lw=0.8)
        valid = [r for r in events if r['kind'] == 'eval']
        curve(qa[0, 1], valid, 'eval/loss', label, color=color, marker='o', ms=3)
        for key, alpha in [('low', 1.0), ('high', 0.65)]:
            curve(qa[1, 0], valid, f'eval/{key}_loss', f'{label}, {key}', color=color,
                  linestyle='-' if key == 'low' else '--', alpha=alpha)
        curve(qa[1, 1], events, 'train/loops', label, color=color, drawstyle='steps-post')
    if changes:
        qa[0, 1].scatter(marks, [r['eval/loss_after_add'] for r in changes], facecolors='none',
                         edgecolors='#5a4973', label='Immediately after adding a loop')
    for ax, title, ylabel in zip(qa.ravel(), ['Training', 'Held-out evaluation', 'Target frequency', 'Block applications'],
                                 ['NLL (nats/token)'] * 3 + ['Loops']):
        decorate(ax, title, ylabel, marks)
    write_figure(quality, output, '01_training_quality')

    diagnostics, da = plt.subplots(2, 3, figsize=(15, 7.6), layout='constrained')
    diagnostics.suptitle('Training cost and representation diagnostics', x=0.03, ha='left')
    for label, events in branches.items():
        color = COLORS[label]
        curve(da[0, 0], events, 'train/lr', label, color=color)
        curve(da[0, 1], events, 'train/grad_norm', label, color=color, alpha=0.6, lw=0.9)
        curve(da[0, 2], events, 'train/tokens_per_sec', label, color=color, alpha=0.6, lw=0.9)
    da[0, 2].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:g}k'))
    primary = branches['Adaptive loop']
    rounds = max(r['loops'] for r in primary)
    for i in range(1, rounds + 1):
        color = plt.cm.viridis((i - 1) / max(1, rounds - 1))
        for ax, mode in [(da[1, 0], 'key'), (da[1, 1], 'val')]:
            curve(ax, primary, f'svd/{mode}_r{i}/erank', f'Round {i}', color=color, marker='o', ms=3)
        for mode in ['key', 'val']:
            curve(da[1, 2], primary, f'svd/{mode}_r{i}/overlap_loop_before', f'{mode.upper()} R{i} / R{i-1}',
                  color=color, linestyle='-' if mode == 'key' else '--', marker='o', ms=3)
    for ax, title, ylabel in zip(da.ravel(), ['Learning rate', 'Gradient norm before clipping', 'Training throughput',
                                           'Keys', 'Values', 'Adjacent-loop top-32 overlap'],
                                 ['Learning rate', 'Norm', 'Target tokens/s', 'Effective rank', 'Effective rank', 'Mean squared overlap']):
        decorate(ax, title, ylabel, marks)
    da[1, 2].set_ylim(0, 1)
    write_figure(diagnostics, output, '02_training_and_kv_diagnostics')
    loss_panels(branches, output)
    teacher_sae_panel(root, branches, output)
    paired_loss_panel(root, branches, output)
    fork_loss_figures(root, {**branches, 'Fixed R=2': read(root / 'fixed_r2_parallel/log.jsonl')}, output)

    with (output / 'heldout_points.csv').open('w', newline='') as f:
        keys = ['branch', 'kind', 'step', 'tokens', 'loops', 'eval/loss', 'eval/loss_after_add',
                'eval/low_loss', 'eval/low_tokens', 'eval/mid_loss', 'eval/mid_tokens',
                'eval/high_loss', 'eval/high_tokens', 'eval/tokens', 'elapsed_seconds']
        writer = csv.DictWriter(f, keys, extrasaction='ignore')
        writer.writeheader()
        for label, events in branches.items():
            for r in events:
                if r['kind'] in ('eval', 'loop_added', 'end'):
                    writer.writerow({'branch': label, **r})
    if complete:
        terminal = json.loads((root / 'receipts/completed.json').read_text())
        end = terminal['paired_target_step']
        chosen = {b: next(r for r in rows if r['step'] == end and r['kind'] == 'eval')
                  for b, rows in branches.items()}
        common = ('eval/loss', 'eval/low_loss', 'eval/mid_loss', 'eval/high_loss')
        diff = {key: chosen['Fixed R=1'][key] - chosen['Adaptive loop'][key]
                for key in common if key in chosen['Fixed R=1'] and key in chosen['Adaptive loop']}
        (output / 'paired_endpoint.json').write_text(json.dumps({'endpoint_step': end, 'rows': chosen,
                                                                'fixed_minus_adaptive': diff}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    draw(args.root, args.output or args.root / 'artifacts')
