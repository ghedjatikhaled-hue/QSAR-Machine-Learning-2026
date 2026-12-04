"""Shared helpers for the private 05A editorial manuscript."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'outputs'
FIGURES = ROOT / 'figures'
OUTPUT.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelcolor':'black','text.color':'black','axes.edgecolor':'black','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'none'})
def savefig(fig, name):
    for ext in ('png','svg'):
        fig.savefig(FIGURES / f'{name}.{ext}', dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)
def write_json(name, obj):
    (OUTPUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
