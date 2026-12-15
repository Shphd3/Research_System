"""Only a deterministic gradient-flow diagnostic of the sign under kappa_V removal."""
from register_overlaps import *
registry['feedback']=(4,'analysis','E08 分块重叠与位置梯度的反馈',[ident('small_kappa')],'vFeedback1',
    'value_feedback.py analytic.py overlap_only.py register_feedback.py',
    'Ablate kappa_V in the copied-margin proxies. Compare adaptive integration and one-cluster integration, then hybrid readout at first hit. Post hoc.','overlap-only.md')
if __name__=='__main__':make('feedback')
