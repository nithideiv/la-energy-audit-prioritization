"""Paired before/after MAE bars for the type-exclusion experiment."""
from pathlib import Path
import textwrap

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'outputs/type_exclusion'
FIGURES = ROOT / 'outputs/figures'


def draw(summary, types, filename):
    labels = {
        'Multifamily Housing': 'Multifamily housing',
        'Non-Refrigerated Warehouse': 'Non-refrigerated warehouse',
        'Manufacturing/Industrial Plant': 'Manufacturing / industrial',
        'Distribution Center': 'Distribution center',
        'Self-Storage Facility': 'Self-storage facility',
    }
    n = len(types)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 14,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(13, max(7.4, n * .45 + 2)), sharey=True)
    y = np.arange(n)
    for ax, model, title in zip(axes, ['rf_weather', 'linear_weather'],
                                ['Random forest with weather', 'Linear regression with weather']):
        data = summary[summary.model.eq(model)].set_index('omitted_type').loc[types]
        ax.barh(y - .18, data.before_MAE, height=.31, color='#284d68', label='Original model')
        ax.barh(y + .18, data.after_MAE, height=.31, color='#f9e2bd', edgecolor='#ae6313',
                linewidth=.85, hatch='////', label='Retrained without this type')
        ax.set_title(title, loc='left', fontweight='bold', pad=17, fontsize=15)
        ax.set_xlim(0, 48)
        ax.set_xticks([0, 10, 20, 30, 40])
        ax.set_xlabel('MAE (kBtu/ft²/year)', labelpad=10)
        ax.set_yticks(y, [textwrap.fill(labels.get(t, t), 29) for t in types])
        ax.tick_params(axis='y', length=0, pad=10)
        ax.spines['left'].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x', color='#e6eaed', linewidth=.7)
        ax.text(45, -.82, 'Δ MAE', fontsize=13, ha='center', fontweight='bold', color='#46535c')
        for i, row in enumerate(data.itertuples()):
            ax.text(45, i, f'{row.delta_MAE:+.3f}', ha='center', va='center', fontsize=13,
                    color='#146c60' if row.delta_MAE < 0 else '#87481d')
    axes[0].invert_yaxis()
    fig.suptitle('Does excluding a building type improve predictions for the others?',
                 x=.02, y=.98, ha='left', fontsize=18, fontweight='bold')
    fig.legend(handles=[Patch(facecolor='#284d68', label='Original model'),
                        Patch(facecolor='#f9e2bd', edgecolor='#ae6313', hatch='////', label='Retrained without this type')],
               loc='upper left', bbox_to_anchor=(.015, .935), frameon=False, ncol=2, fontsize=14)
    fig.text(.02, .035, 'Δ MAE = retrained − original; negative values improve prediction. Compare each pair within its row.',
             fontsize=12, color='#46535c')
    fig.text(.02, .008, 'Same retained test buildings within each pair · Existing 20% building-held-out split · Weather features included',
             fontsize=10, color='#65717b')
    fig.subplots_adjust(left=.24, right=.985, top=.80, bottom=.14, wspace=.14)
    for extension in ['png', 'svg']:
        fig.savefig(FIGURES / f'{filename}.{extension}', dpi=300, facecolor='white')
    plt.close(fig)


def main():
    assert (RESULTS / 'COMPLETE').exists(), 'Finish all exclusion experiments first.'
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(RESULTS / 'summary.csv')
    common = summary.drop_duplicates('omitted_type').nlargest(10, 'omitted_type_rows').omitted_type.tolist()
    assert len(summary) == 72 * 3
    draw(summary, common, 'report_fig6_type_exclusion')
    # Full result overview, using the same paired bars for every type.
    all_types = summary.drop_duplicates('omitted_type').sort_values('omitted_type_rows', ascending=False).omitted_type.tolist()
    draw(summary, all_types, 'type_exclusion_all_types')
    print('Created paired-bar figures for the 10 most common types and all 72 types.')


if __name__ == '__main__':
    main()
