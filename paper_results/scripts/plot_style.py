"""Shared matplotlib styling for paper figures."""
import matplotlib.pyplot as plt
from matplotlib import rcParams


# Consistent palette
COLORS = {
    'BT':       'black',
    'method':   'tab:blue',
    'subset':   'tab:gray',
    'proxy':    'tab:orange',
    'proj':     'tab:green',
}

LINESTYLES = {
    'BT':       '--',
    'method':   '-',
    'proj':     ':',
}


def apply_paper_style():
    rcParams.update({
        'font.family': 'serif',
        'font.size': 10,
        'axes.labelsize': 11,
        'axes.titlesize': 11,
        'legend.fontsize': 9,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'axes.grid': True,
        'grid.alpha': 0.3,
        'axes.linewidth': 0.8,
        'lines.linewidth': 1.5,
        'savefig.dpi': 150,
        'savefig.bbox': 'tight',
        'figure.autolayout': False,
    })


def save_fig(fig, path):
    fig.savefig(path, dpi=150, bbox_inches='tight')
    # Also save PDF for camera-ready
    pdf_path = path.replace('.png', '.pdf')
    fig.savefig(pdf_path, bbox_inches='tight')


apply_paper_style()
