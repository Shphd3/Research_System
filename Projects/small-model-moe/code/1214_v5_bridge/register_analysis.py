"""Finalize the machine-readable reduction families only after each upstream run completes."""
from asset_outputs import *
registry.update({
    'behaviour':(2,'analysis','E06 留出数据上独立写入、来源分解与配对训练门槛',[ident('replay'),ident('mixed'),ident('extension')],'replay_results cuts1 extra2 mixed_results mixed2_results','paired.py replay_stats.py mixed_stats.py cuts.py extra.py register_analysis.py','Four disjoint document relations. Trials tied within a random stream. Primary and recalibrated dev thresholds shown separately.','mixed-extension.md'),
    'fields':(3,'analysis','E07 句中和固定字段的反事实及迁移核验',[ident('span'),ident('fixed')],'wordsFit1_stats wordsFixed1_stats wordsFit1_transfer wordsFixed1_transfer wordsGeo1 wordsGeo2','word_task.py word_stats.py word_grad.py word_transfer.py register_analysis.py','Per-stream 8000 x 256 retrieval sequences and held-out transfer. First geometry attempt aborted. Only wordsGeo2 ranks are valid.','fixed-sensitivity.md'),
    'dynamics':(4,'analysis','E08 后期分项与 A0 代入复核',[ident('finite'),A,ident('raw'),ident('local')],'analytic3 aggregated1 attr1','aggregate.py flow_readout.py analytic.py attribution.cpp attribution.py run_attr.sh register_analysis.py','Analytic scenario sensitivity with 90 assumed clusters. 32 finite streams after warmup. Includes E05 public summaries used in this counterfactual.','replay-protocol.md'),
    'redblue':(5,'analysis','E09 两种时长的红蓝徽章达标与预算',[ident('cards'),'checkpoint_e09_long_v5_20261214',ident('geometry')],'cards_results long_results','cards_long.py cards_fit.py cards_stats.py cards_long_stats.py register_analysis.py','8 streams and exact expectations per setting, test templates reused. End-of-run rolling mean and sustained gates are distinct.','longer.md')})
if __name__=='__main__':
    for k in sys.argv[1:]:make(k)
