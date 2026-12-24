import hashlib,json,time
from pathlib import Path
import torch
from planning.adajepa_mpc import AdaJEPAMPCPlanner
from planning.mpc import _cuda_sync
from q2_planner import tensor_bytes,model_hash,distance
from cotta_wm import CoTTAWorldModelTrainer

class CoTTAPlanner(AdaJEPAMPCPlanner):
    def __init__(self,q8_logging=True,**kwargs):
        super().__init__(**kwargs)
        self.student=self.wm;self.adajepa_trainer=CoTTAWorldModelTrainer(self.adajepa_trainer)
        self.wm=self.adajepa_trainer.teacher
        self.sub_planner.wm=self.wm;self.evaluator.wm=self.wm
        self.q8_logging=q8_logging
        assert self.continual_ada and not self.ug_enabled and not self.kp_reset_enabled and self.drift_detector is None

    def _post_env_feedback(self,taken_actions,e_obses):
        _cuda_sync();start=time.perf_counter()
        logs=super()._post_env_feedback(taken_actions,e_obses)
        _cuda_sync();duration=time.perf_counter()-start
        rec=self._records[-1]
        rec.update(self.adajepa_trainer.last_metrics)
        if self.q8_logging:
            rec.update(feedback_total_s=duration,student_parameter_distance=distance(self.adajepa_trainer),
                actions_sha256=hashlib.sha256(tensor_bytes(taken_actions)).hexdigest(),
                peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        with Path('progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(rec)+'\n')
        return logs

    def plan(self,obs_0,obs_g,actions=None):
        source=model_hash(self.student)
        actions,lens=super().plan(obs_0,obs_g,actions)
        t=self.adajepa_trainer
        assert self.sub_planner.wm is t.teacher and self.evaluator.wm is t.teacher
        assert t.update_count==len(self._records)
        # Persistent optimizer must contain one step for every observed update.
        steps=[int(s['step']) for s in t.optimizer.state.values() if 'step' in s]
        assert steps and all(v==t.update_count for v in steps)
        t.qa.update(teacher_used_for_planning=True,optimizer_steps_verified=t.update_count,
                    finite_parameters=all(torch.isfinite(p).all().item() for p in self.student.parameters()))
        Path('planner_result.json').write_text(json.dumps({'source_model_sha256':source,
            'student_model_sha256':model_hash(self.student),'teacher_model_sha256':model_hash(t.teacher),
            'planned_actions_sha256':hashlib.sha256(tensor_bytes(actions)).hexdigest(),
            'qa':t.qa,'updates':t.update_count},indent=2),encoding='utf-8')
        return actions,lens
