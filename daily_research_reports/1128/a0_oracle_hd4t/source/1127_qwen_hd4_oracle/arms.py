from hd4_model import HD4LM
from moe_baseline.model import DenseAlignedMoE

ORACLE='Qwen-HD4-Oracle'
class Student(HD4LM):
    def __init__(self,c,arm):
        assert arm==ORACLE
        super().__init__(c)
        self.target=None

    def set_targets(self,t):
        self.target=t

    def forward_features(self,input_ids,attention_mask=None,segment_ids=None,load_mask=None):
        assert attention_mask is None and segment_ids is None
        t=self.target if self.training else self.eval_teacher(input_ids)
        assert t.shape==(*input_ids.shape,16)
        h,_=super().forward_features(input_ids,load_mask=load_mask,teacher_deltas=t[...,:15].reshape(-1,15))
        return None,h

    forward=DenseAlignedMoE.forward

    def end_load_step(self):
        counts=super().end_load_step()
        self.update_load_bias(counts)
        logs={k:{'router':v['expert_counts']} for k,v in self.last_native_load.items()}
        for i,c in enumerate(counts):
            c=c.flatten()
            logs[f'layer_{i+4}']={f'level{d}':part.tolist() for d,part in enumerate(c.split([2,4,8,16]),1)}
        return logs
