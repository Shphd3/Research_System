"""The two matched-dose controls and their independent status checks."""
from asset_outputs import *
registry.update({
 'equal':(2,'checkpoint','E06 同步长 2×2 与单支全部应答的反事实',[ident('extension'),D],'matchCheck1 matchFit1 matchRecover1 matchFit2',
   'mixed_resume.py run_resume.sh mixed_match.py run_match.sh mixed.py paired.py register_followup.py','0.6B L19 native. 7 arms, 8 streams, each 160 x 16 targets. The tail-only serving variant reuses the QKV tail arm.','same-rate.md'),
 'blocks':(3,'checkpoint','E07 两种长尾剂量与分支的因子检验',[ident('fixed'),CW,DW],'wordMatCheck1 wordMatch1',
   'word_match.py word_fit.py word_task.py run_word_match.sh register_followup.py','Chinese fixed fields. Each 2000 x 256. 9 matched conditions, counter-based random draws. See checkpoint lr_rule field.','same-rate.md')})
registry.update({
 'rate_test':(2,'analysis','E06 各个门槛和同批达标的复核',[ident('equal'),ident('mixed'),ident('extension')],'qa_C1 qa_C2 qa_C3',
  'assemble_match.py match_stats.py mixed_stats.py register_followup.py','Matched 80 facts, 66 copy rows, 512 held out next tokens. Per-seed aggregate, paired doc and stream bootstrap.','same-rate.md'),
 'block_test':(3,'analysis','E07 公共预算敏感性与分支复核',[ident('blocks')],'word_match_stats',
 'word_match_stats.py word_stats.py register_followup.py','Risk and pass counts under three public budgets. Trial is a stream. No language model pretraining.','same-rate.md')})
if __name__=='__main__':
    for k in sys.argv[1:]:make(k)
