"""
Shared matplotlib plot settings for this project.

Import at the top of a plotting script to apply the repo-wide style:

    import plot_settings
"""
from matplotlib import rcParams
from matplotlib import font_manager

rcParams['mathtext.rm'] = 'Times New Roman'
rcParams['text.usetex'] = True
rcParams['font.family'] = 'times'
font_manager.findfont('serif', rebuild_if_missing=True)

# Figure sizes [inch] and the width at which to include each in the draft (\textwidth = 510 pt, one column):
#   FIGSIZE_1       one panel                               width=0.5\textwidth
#   FIGSIZE_2_WIDE  two panels side by side, full width     width=\textwidth
#   FIGSIZE_2       two panels in the width of one panel    width=0.5\textwidth
# All three are then shrunk by the same factor (about 0.32), so the same font sizes print the same: 28 pt here is
# 9 pt on the page, the size of the figure captions of the draft.
FIGSIZE_1 = (11, 8)
FIGSIZE_2_WIDE = (22, 8)
FIGSIZE_2 = (11, 4.5)
FONT_SIZE = 28       # all the text of the figures

rcParams['figure.figsize'] = FIGSIZE_1
rcParams.update(dict.fromkeys(('font.size', 'xtick.labelsize', 'ytick.labelsize', 'legend.fontsize',
                               'legend.title_fontsize', 'axes.labelsize', 'axes.titlesize', 'figure.titlesize',
                               'figure.labelsize'), FONT_SIZE))
# compact legends: spacings in units of the legend font size
rcParams.update({'legend.handlelength': 1.2, 'legend.handletextpad': 0.4, 'legend.columnspacing': 0.8,
                 'legend.labelspacing': 0.15, 'legend.borderpad': 0.2, 'legend.borderaxespad': 0.1})
