from asset_outputs import *
registry['long']=(5,'checkpoint','E09 同剂量分支及长时间对照',[DC,ident('cards')],'longCheck1 longFit1',
    'cards_data.py cards_fit.py cards_long.py run_long.sh paired.py local_records.py register_long.py','Qwen3 0.6B L27 GQA group 7. 6000x8192 sampled binary labels per condition + expectation, 12 matched arms. Reload by seed + step, see cards_long.py.','longer.md')
make('long')
