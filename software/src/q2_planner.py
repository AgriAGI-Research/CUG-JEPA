"""Read-only logging around the original planner; no update/RNG/clock changes."""
import hashlib,json,os,time
from pathlib import Path
import torch
from planning.adajepa_mpc import AdaJEPAMPCPlanner
from planning.mpc import _cuda_sync

def tensor_bytes(t):return t.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes()
def model_hash(model):
    h=hashlib.sha256()
    for name,tensor in model.state_dict().items():h.update(name.encode());h.update(tensor_bytes(tensor))
    return h.hexdigest()
def distance(trainer):
    return sum(float((p.detach()-saved).square().sum()) for p,saved in trainer._param_snapshot)**.5

class FinishMixin:
    def __init__(self,q2_method,**kwargs):
        super().__init__(**kwargs);self.q2_method=q2_method
    def plan(self,obs_0,obs_g,actions=None):
        source=model_hash(self.wm)
        actions,lens=super().plan(obs_0,obs_g,actions)
        Path('planner_result.json').write_text(json.dumps({'method':self.q2_method,
            'source_model_sha256':source,'final_model_sha256':model_hash(self.wm),
            'planned_actions_sha256':hashlib.sha256(tensor_bytes(actions)).hexdigest(),
            'final_parameter_distance':distance(self.adajepa_trainer)},indent=2),encoding='utf-8')
        return actions,lens

class ReferencePlanner(FinishMixin,AdaJEPAMPCPlanner):
    pass

class LoggedPlanner(FinishMixin,AdaJEPAMPCPlanner):
    def _post_env_feedback(self,taken_actions,e_obses):
        before=distance(self.adajepa_trainer);_cuda_sync();start=time.perf_counter()
        extra=super()._post_env_feedback(taken_actions,e_obses)
        _cuda_sync();total=time.perf_counter()-start
        rec=self._records[-1]
        rec.update(parameter_distance_before=before,parameter_distance_after=distance(self.adajepa_trainer),
                   feedback_total_s=total,actions_sha256=hashlib.sha256(tensor_bytes(taken_actions)).hexdigest(),
                   peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        with Path('progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(rec)+'\n')
        return extra
