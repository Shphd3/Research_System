"""Link the descriptive map across E06 and E08, with its full two-order example."""
from register_followup import *
registry['choice']=(2,'analysis','E06 预测损失与换证据的行为',[ident('rate_test'),'analysis_e08_dynamics_v5_20261214',A],
  'choiceMap choiceCase2','choice_precision.py choice_example.py register_choice.py match_stats.py mixed_stats.py',
  'Held out 80 facts with 2 orders and 3 contexts. 8 by 4 correlated readouts per fact. Exact binary lower boundary from E08. Post hoc.','same-rate.md')
if __name__=='__main__':make('choice')
