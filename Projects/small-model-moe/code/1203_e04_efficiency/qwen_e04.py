import argparse
import os
def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--stage',choices=['course','repair','single','signpost','auto','clean_course','qualify','fit','select','test','aggregate'],required=True)
    cli.add_argument('--version',choices=('repair','single','signpost','unhinted','auto','clean'),default='repair')
    cli.add_argument('--seed',type=int,choices=(17,29,43),default=17)
    cli.add_argument('--data-dir');cli.add_argument('--out-dir')
    a=cli.parse_args()
    if a.data_dir:os.environ['E04_QWEN_DATA_DIR']=a.data_dir
    if a.out_dir:os.environ['E04_QWEN_OUT_DIR']=a.out_dir
    from qwen_common import init
    if a.stage in ('course','repair','single','signpost','auto','clean_course','fit','test'):init(a.seed)
    if a.stage=='course':
        from qwen_course import course
        course(a.seed)
    elif a.stage=='repair':
        from qwen_repair import repair
        repair(a.seed)
    elif a.stage=='qualify':
        from qwen_common import qualify
        qualify(a.version)
    elif a.stage=='single':
        from qwen_single import train
        train(a.seed)
    elif a.stage=='signpost':
        from qwen_signpost import train
        train(a.seed)
    elif a.stage=='auto':
        from qwen_auto import train
        train(a.seed)
    elif a.stage=='clean_course':
        from qwen_clean_course import train
        train(a.seed)
    elif a.stage=='fit':
        from qwen_fit import fit
        fit(a.seed)
    elif a.stage=='test':
        from qwen_evaluate import confirm
        confirm(a.seed)
    else:
        from qwen_aggregate import select,aggregate
        (select if a.stage=='select' else aggregate)()
if __name__=='__main__':main()
