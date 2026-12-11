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
rcParams.update({'font.size': 18})
rcParams.update({'axes.labelsize': 20})
rcParams.update({'axes.titlesize': 20})
