"""Audited CoTTA-style world-model migration, NOT official task reproduction.

Independent EMA teacher is used for MPC. Student minimizes observed-transition
MSE + augmentation-averaged teacher-prediction consistency MSE. Classification
confidence gating is omitted (always average); geometry-changing transforms are
omitted. 32 photometric views, EMA .999, element restore .01, persistent Adam.
No hyperparameter selection on these evaluation streams.
"""
import copy
import torch
from planning.adajepa import AdaJEPATrainer

class CoTTAWorldModelTrainer(AdaJEPATrainer):
    def __init__(self,base):
        self.__dict__.update(base.__dict__)
        self.teacher=copy.deepcopy(self.wm)
        self.teacher.eval()
        for p in self.teacher.parameters():p.requires_grad_(False)
        ids={id(p) for p in self._ada_params}
        td=dict(self.teacher.named_parameters())
        self.teacher_pairs=[(n,p,td[n]) for n,p in self.wm.named_parameters() if id(p) in ids]
        self.teacher_buffer_pairs=[(b,dict(self.teacher.named_buffers())[n]) for n,b in self.wm.named_buffers()]
        self.optimizer=self._make_optimizer()
        self.n_views=32;self.mt=.999;self.rst=.01;self.update_count=0
        self.qa={};self.last_metrics={}

    def predictions(self,wm,z):
        window=min(wm.num_hist,z.shape[1]-1)
        pp=[wm.predict(z[:,t:t+window]) for t in range(z.shape[1]-window)]
        if wm.concat_dim==0:return torch.cat([p[:,:,:-1,:].flatten(1) for p in pp],dim=1)
        return torch.cat([p[:,:,:,:-wm.action_dim].flatten(1) for p in pp],dim=1)

    @torch.no_grad()
    def augmented_target(self,obs,act):
        # Frozen datasets/img_transforms.py uses mean=.5, std=.5 in all channels.
        x=obs['visual'];mean=x.new_full((1,1,3,1,1),.5)
        std=x.new_full((1,1,3,1,1),.5)
        raw=(x*std+mean).clamp(0,1);total=None
        # Consistent photometric transform across a segment; no crop/flip/rotation.
        for _ in range(self.n_views):
            gain=torch.empty((),device=x.device).uniform_(.6,1.4)
            contrast=torch.empty((),device=x.device).uniform_(.7,1.3)
            aug=(raw-raw.mean((-2,-1),keepdim=True))*contrast+raw.mean((-2,-1),keepdim=True)
            aug=(aug*gain+torch.randn_like(aug)*.005).clamp(0,1)
            oo=dict(obs,visual=(aug-mean)/std)
            p=self.predictions(self.teacher,self.teacher.encode(oo,act))
            total=p if total is None else total+p
        return total/self.n_views

    def finetune(self,obs_seqs,act_seqs,merge=True,sample_weights=None):
        if not obs_seqs or self.steps<=0:return []
        assert sample_weights is None
        if merge and len(obs_seqs)>1:obs_seqs,act_seqs=self._merge_segments(obs_seqs,act_seqs)
        segments=[self._prepare_segment(o,a) for o,a in zip(obs_seqs,act_seqs)]
        self._set_requires_grad(self.wm.predictor,self._ada_predictor_params,True)
        self._set_requires_grad(self.wm.encoder,self._ada_encoder_params,True)
        self.wm.predictor.train();self.wm.encoder.train()
        if hasattr(self.wm.encoder,'base_model'):self.wm.encoder.base_model.eval()
        self.teacher.eval();self.optimizer.zero_grad(set_to_none=True)
        transition=[];consistency=[]
        for o,a in segments:
            with torch.no_grad():target=self.augmented_target(o,a)
            z=self.wm.encode(o,a)
            transition.append(self._prediction_loss(z,detach_src=False,detach_tgt=True))
            consistency.append(torch.nn.functional.mse_loss(self.predictions(self.wm,z),target))
        transition=torch.stack(transition).mean();consistency=torch.stack(consistency).mean()
        loss=transition+consistency
        if not torch.isfinite(loss):raise RuntimeError('Non-finite CoTTA-WM loss')
        loss.backward();self.optimizer.step()
        with torch.no_grad():
            # Verify real update order at the first adaptation, not just a mock.
            if self.update_count==0:
                n,p,t=self.teacher_pairs[0];expected=t*self.mt+p*(1-self.mt)
            for _,p,t in self.teacher_pairs:t.mul_(self.mt).add_(p,alpha=1-self.mt)
            for b,t in self.teacher_buffer_pairs:t.copy_(b)
            if self.update_count==0:
                error=float((self.teacher_pairs[0][2]-expected).abs().max())
                self.qa['ema_max_abs_error']=error
                assert error<1e-6
            teacher_before=[t.clone() for _,_,t in self.teacher_pairs] if self.update_count==0 else None
            changed=0;numel=0
            for p,(_,source) in zip(self._ada_params,self._param_snapshot):
                mask=torch.rand_like(p)<self.rst
                if self.update_count==0:changed+=int(mask.sum());numel+=mask.numel()
                p.mul_(~mask).add_(source*mask)
                if self.update_count==0:assert torch.equal(p[mask],source[mask])
            if self.update_count==0:
                assert all(torch.equal(t,b) for (_,_,t),b in zip(self.teacher_pairs,teacher_before))
                self.qa.update(independent_teacher=all(p.data_ptr()!=t.data_ptr() for _,p,t in self.teacher_pairs),
                    restore_fraction=changed/numel,restore_does_not_modify_teacher=True,
                    teacher_has_no_grad=all(p.grad is None for p in self.teacher.parameters()),views=self.n_views,
                    optimizer_persists=True)
                assert self.qa['independent_teacher'] and self.qa['teacher_has_no_grad']
        self.update_count+=1
        self.last_metrics={'cotta/transition_mse':float(transition.detach()),'cotta/consistency_mse':float(consistency.detach()),
                           'cotta/updates':self.update_count,'cotta/views':self.n_views}
        self.wm.eval()
        self._set_requires_grad(self.wm.predictor,self._ada_predictor_params,False)
        self._set_requires_grad(self.wm.encoder,self._ada_encoder_params,False)
        return [float(loss.detach())]
