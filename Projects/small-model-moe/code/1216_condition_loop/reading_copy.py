"""Create only the per-world tables needed for the meeting from the formal rescores."""
from measure import *
import shutil
MAP={
'horizon_replay':['e07_confirm_r01','check.csv'],
'p0':['e11_confirm_r01','raw.csv'],'p0_dev':['e11_dev_r03','raw.csv'],
'p0_checks':['e11_confirm_r01','freeze_scores.json'],'p0_trajectory':['e11_confirm_r01','curve.csv'],
'p1':['e11_paths_confirm_r01','cross.csv'],'p1_guards':['e11_paths_confirm_r01','guards.csv'],
'p1_paths':['e11_paths_confirm_r01','paths.csv'],'p1_loops':['e11_paths_confirm_r01','loops.csv'],
'p1_mask':['e11_paths_confirm_r01','extra.csv'],'p1_rounds':['e11_paths_confirm_r01','round_contributions.csv'],
'p1_factorial':['e11_paths_confirm_r01','rounds.csv'],'p1_roundcheck':['e11_paths_confirm_r01','round_decisions.json'],
'p2':['e05_confirm_r01','p2.csv'],'p2_replay':['e05_confirm_r01','p2_replay.csv'],
'p3':['e05_confirm_r01','p3.csv'],'p3_checks':['e05_confirm_r01','decisions.json'],
'p3_gate':['e05_confirm_r01','gate_audit.csv'],'p3_basis':['e05_confirm_r01','projection.csv'],
'p3_dev':['e05_dev_r01','p3.csv'],'p3_rates':['e05_dev_r01','rates.csv'],
'p3_comparisons':['e05_confirm_r01','comparisons.csv'],'p3_groups':['e05_confirm_r01','gates.csv'],
'p0_transfer':['e12_confirm_r01','raw.csv'],'execution_jobs':['execution','jobs.csv'],'p0_estimates':['e12_confirm_r01','estimates.csv'],
'p0_transfer_check':['e12_confirm_r01','decisions.json']}
for tag,d,files in [
    ('timing','timing_all_confirm_r01','worlds tests singles'),
    ('ties','e15_ties_confirm_r01','base contrasts ties'),
    ('step','e09_steps_confirm_r02','mix timeline batches verified tokens token_checks'),
    ('health','e09_health_confirm_r01','epochs worlds checks replays'),
    ('write','e09_confirm_r01','raw cells matching dose checks curve worlds affected tests'),
    ('neighbors','e08_neighbors_confirm_r01','assignments matched worlds tests'),
    ('prefix','e08_confirm_r01','raw meta cells curves ablation gates worlds tests extras'),

    ('position8','e08_positions_confirm_r01','tokens contributions validation comparisons leaveout assignments'),
    ('equal','e08_equal_confirm_r01','samples worlds tests checks'),

    ('same','e06_coanswer_confirm_r01','eligible worlds by_policy tests curves pairs'),
    ('unmarked','e08_coanswer_confirm_r01','eligible worlds by_policy tests curves pairs'),
    ('scope','e15_confirm_r01','raw read training curve matching endpoints paths rounds crossed checks tests native_replay'),

    ('p0','e11_confirm_r01','fit_check snapshot_design gates'),
    ('p1','e11_paths_confirm_r01','alias checks endpoint native_replay'),
    ('p1dev','e11_paths_dev_r01','round_contributions loops'),
    ('p23','e05_confirm_r01','forms position position_support position_check through through_cells p2_curves p3_curves p3_replay weight_check updates gate_effect models jobs by_cell'),
    ('p3dev','e05_dev_r01','p2 p2_replay gate_audit'),
    ('repeat','e12_confirm_r01','audits curve'),
    ('repeat_dev','e12_dev_r01','raw estimates'),
    ('shared','e13_shared_confirm_r01','shared effects restored'),
    ('shareddev','e13_shared_dev_r01','shared effects restored'),
    ('syntax','e13_word_confirm_r01','read effects restored'),
    ('syntaxdev','e13_word_dev_r01','read effects restored'),
    ('location','e13_position_confirm_r01','read effects restored'),
    ('locationdev','e13_position_dev_r01','read effects restored'),
    ('late','e13_late_confirm_r01','read restored effects'),
    ('latedev','e13_late_dev_r01','read restored effects'),
    ('repeat','e12_confirm_r01','fit_check snapshot_design'),
    ('joint','e14_confirm_r01','roles matching effects training'),
    ('isolated','e12_role_confirm_r01','paths restored'),
    ('jointpath','e14_role_confirm_r01','paths restored'),
    ('isolated_dev','e12_role_dev_r01','paths restored'),
    ('horizon','e07_confirm_r01','long times cells'),
    ('bind','e13_confirm_r01','read effects curve matching raw training'),
    ('binddev','e13_dev_r01','read'),
    ('bind','e13_swap_confirm_r01','withdrawal round_contributions endpoints rounds native_replay crossed crossed_checks'),
    ('pair','e06_pair_confirm_r01','cross connected verification lookup'),
    ('online','e06_confirm_r01','forms position position_support position_check through through_cells online online_curves loads metadata rates tests ablation online_cells'),
    ('ondev','e06_dev_r01','rates online')]:
    for f in files.split():MAP[tag+'_'+f]=[d,f+'.csv']
for slug,trial,note in [
    ('timing_check','timing_all_confirm_r01','decisions'),
    ('ties_check','e15_ties_confirm_r01','decisions'),
    ('health_changed','e09_health_confirm_r01','mismatch'),
    ('write_check','e09_confirm_r01','decisions'),
    ('scope_check','e15_confirm_r01','decisions'),
    ('same_check','e06_coanswer_confirm_r01','decision'),
    ('unmarked_check','e08_coanswer_confirm_r01','decision'),

    ('prefix_check','e08_confirm_r01','decisions'),

    ('position8_replay','e08_positions_confirm_r01','replay'),
    ('position8_changed','e08_positions_confirm_r01','mismatches'),
    ('equal_check','e08_equal_confirm_r01','decisions'),

    ('crossed_check','e13_swap_confirm_r01','crossed'),
    ('shared_check','e13_shared_confirm_r01','common'),
    ('syntax_check','e13_word_confirm_r01','decisions'),
    ('location_check','e13_position_confirm_r01','decisions'),
    ('late_check','e13_late_confirm_r01','decisions'),
    ('joint_check','e14_confirm_r01','decisions'),
    ('isolated_check','e12_role_confirm_r01','H30'),
    ('jointpath_check','e14_role_confirm_r01','H30'),
    ('horizon_check','e07_confirm_r01','decisions'),
    ('pair_check','e06_pair_confirm_r01','decisions'),
    ('p1_rate','e11_paths_confirm_r01','H2'),('bind_check','e13_confirm_r01','decisions'),
    ('bind_round_check','e13_swap_confirm_r01','decisions'),('online_check','e06_confirm_r01','decisions')]:
    MAP[slug]=[trial,note+'.json']
def export(dest,allow=False):
    data=dest/'data'; data.mkdir(exist_ok=True,parents=True)
    m=[]
    for name,(base,entry) in MAP.items():
        f=OUT/base/entry
        if allow and not f.exists():continue
        target=data/(name+f.suffix)
        shutil.copyfile(f,target)
        assert target.read_bytes()==f.read_bytes()
        m.append(dict(relative=str(target.relative_to(dest)),analysis=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    store(data,'lineage',m)
if __name__=='__main__':export(Path(sys.argv[1]),'--partial' in sys.argv)
