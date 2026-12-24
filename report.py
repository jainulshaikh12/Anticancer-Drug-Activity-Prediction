"""Build the portable dashboard and README figure from out-of-fold results."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def render(pred, stats):
    root = Path(__file__).resolve().parent
    html = (root/'template.html').read_text()
    cols = ['compound','fold','pIC50','Mean','Ridge','Forest']
    (root/'index.html').write_text(html.replace('__ROWS__',pred[cols].to_json(orient='records')))
    fig, axes = plt.subplots(1,3,figsize=(12,4.45),sharex=True,sharey=True)
    for ax, row, color in zip(axes,stats.itertuples(),['#697889','#b96331','#00887e']):
        ax.plot([3,11],[3,11],'--',color='#8da1ac',lw=1)
        ax.scatter(pred.pIC50,pred[row.model],s=20,alpha=.68,c=color,edgecolors='white',linewidths=.3)
        ax.set(xlim=(3,11),ylim=(3,11),xlabel='Observed pIC50')
        ax.set_title(f'{row.model}   /   MAE {row.MAE:.3f}',loc='left',weight='bold',color=color)
        ax.spines[['top','right']].set_visible(False)
        ax.set_aspect('equal')
    axes[0].set_ylabel('Held-out prediction')
    fig.suptitle('EGFR   /   Predictions on unseen scaffolds',fontsize=17,weight='bold',x=.06,ha='left')
    fig.tight_layout()
    fig.savefig(root/'assets/benchmark.png',dpi=160,bbox_inches='tight')
    plt.close(fig)
