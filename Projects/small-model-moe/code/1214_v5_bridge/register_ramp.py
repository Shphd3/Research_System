from register_followup import *
registry['warm']=(3,'checkpoint','E07 先小后大的共享更新',[ident('blocks'),CW,DW],'rampCheck1 rampFit1 codeLocal1 codeFull1',
    'word_ramp.py ramp_and_verify.sh recover_codes.py word_task.py word_fit.py code_events.py run_ramp.sh register_ramp.py','Four conditions, eight independent streams. Step 100, 500 and 1000 saved. Schedule changes on update 101.','ramp.md')
registry['warm_test']=(3,'analysis','E07 早期风险和步长比较',[ident('blocks'),ident('warm')],'word_timing ramp_results',
    'transient.py ramp_stats.py word_stats.py register_ramp.py','Temporary increase under the matched update. Confirmation time under the scheduled update. Same held data, independent streams.','ramp.md')
make('warm')
make('warm_test')
