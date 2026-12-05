"""From HAR to Mamba: how much is selectivity worth in crypto volatility timing.

Code for a related project; only data.py, stats.py and ssm.py are included in this package.

Modules: ``data`` (daily features from 1-minute bars, point-in-time universe),
``baselines`` (naive, HAR family, GARCH family), ``ssm`` (the L0-L4 nested
state-space ladder), ``train`` (walk-forward panel training), ``stats``
(QLIKE, Diebold-Mariano, Clark-West, Driscoll-Kraay, MCS), ``portfolio``
(volatility-managed exposure strategy, CER, Lo decomposition), ``power``
(power simulation) and ``run`` (command line).

Data after 2026-08-31 is the sealed holdout and is never read here.
"""

LAST_DAY = '2026-08-31'
