# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The router copy the plugin installs on HCU routes as the installed upstream router does.

``hcu_sglang/layers/moe/routing.py`` puts twelve attributes of ``topk_source.py`` and
``hash_topk_source.py`` over the upstream router module. The copy is rebuilt from upstream v1.0.0;
this is the numerical check of that rebuild. The upstream attributes are taken from the installed
module before the plugin's hooks go over them. The same inputs then go through the hooked module
and through the upstream function with the upstream attributes put back in place, and the selected
experts must be the same with the same weights. Upstream code whose kernel path cannot run on this
platform leaves nothing to compare with: that case is skipped naming the error, not passed.

Run it on an HCU node inside the release image: ``pytest -rs tests/runtime/topk_differential_gpu.py``
(``-rs`` prints the reason of every skipped case with the upstream error).
"""

from __future__ import annotations
import ast
import inspect
import os
os.environ.setdefault('SGLANG_USE_LIGHTOP','1')  # the HCU gates the copy adds
os.environ.setdefault('SGLANG_USE_FUSED_TOPK_SOFTMAX','1')
from contextlib import ExitStack,contextmanager
from types import SimpleNamespace as S
import unittest
from unittest.mock import patch
import torch
from hcu_sglang.compat.aiter import bootstrap_aiter_compat
bootstrap_aiter_compat()
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.moe import hash_topk as NH,topk as N,utils as U  # the upstream router as installed
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.plugins.hook_registry import HookRegistry

from hcu_sglang import register
from hcu_sglang.environ import register_envs
register_envs()  # the copy reads envs.SGLANG_SIMULATED_EXPERT_BALANCE at import
from hcu_sglang.layers.moe import hash_topk_source as H,routing as R,topk_source as T

MODULES={'sglang.srt.layers.moe.topk':N,'sglang.srt.layers.moe.hash_topk':NH}
TOPK='sglang.srt.layers.moe.topk.'
HASH_TOPK='sglang.srt.layers.moe.hash_topk.'


def owner_and_name(target):
    """the object a hook target names, and the attribute of it the hook replaces"""
    module=next(m for m in MODULES if target.startswith(m+'.'))
    *parents,name=target[len(module)+1:].split('.')
    owner=MODULES[module]
    for parent in parents:owner=getattr(owner,parent)
    return owner,name


def declared_targets():
    """every router hook target routing.py declares, in order, read from its source"""
    tree=ast.parse(inspect.getsource(R.register_hooks))
    return [node.value for node in ast.walk(tree) if isinstance(node,ast.Constant) and isinstance(node.value,str)
            and any(node.value.startswith(m+'.') for m in MODULES)]


TARGETS=declared_targets()
# Taken before any hook is applied and kept in a dict: apply_hooks() rewrites every module attribute
# that still holds a replaced function (hook_registry._propagate_patch) and reset() does not undo it.
UPSTREAM={target:getattr(*owner_and_name(target)) for target in TARGETS}


def as_installed(name):
    """the upstream function as installed, by the attribute routing.py replaces"""
    return UPSTREAM[(HASH_TOPK if name.startswith('HashTopK.') else TOPK)+name]


@contextmanager
def upstream_module():
    """the upstream attributes back in place while the reference runs"""
    installed=[(owner_and_name(target),getattr(*owner_and_name(target))) for target in TARGETS]
    for target,original in UPSTREAM.items():setattr(*owner_and_name(target),original)
    try:yield
    finally:
        for (owner,name),hooked in installed:setattr(owner,name,hooked)


class UpstreamTopK(N.TopK):
    """the router class as installed: constructor and device forwards are the upstream ones"""
    __init__=as_installed('TopK.__init__')
    forward_cuda=as_installed('TopK.forward_cuda')
    forward_npu=as_installed('TopK.forward_npu')


class UpstreamHashTopK(NH.HashTopK):
    __init__=as_installed('HashTopK.__init__')
    forward=as_installed('HashTopK.forward')


def by_id(ids,weights):
    """experts of each row in id order, with their weights: the per-row order is the router's choice"""
    ids=ids.long()
    order=ids.sort(dim=1).indices
    return ids.gather(1,order),weights.gather(1,order)


class RouterCopyDifferentialTests(unittest.TestCase):
    """same inputs, the hooked module against the upstream function"""

    @classmethod
    def setUpClass(cls):
        HookRegistry.reset();register();HookRegistry.apply_hooks()

    # what the routers read from the server context
    CONTEXT=('get_exec','get_model','get_global_expert_distribution_recorder','get_parallel','get_moe_a2a_backend',
             'get_moe_runner_backend','get_deepep_mode','is_allocation_symmetric')

    def fixture(self,a2a=U.MoeA2ABackend.NONE,runner=U.MoeRunnerBackend.TRITON,shared=0,deepep_mode=U.DeepEPMode.LOW_LATENCY):
        """the server-side context both sides read: no EPLB, no waterfill, the given backends"""
        stack=ExitStack()
        exec_config=S(moe=S(ep_num_redundant_experts=0,enable_eplb=False,init_expert_location='trivial'))
        model=S(shared_experts=SharedExpertsConfig(num_fused_shared_experts=shared))
        recorder=S(on_select_experts=lambda **kwargs:None,get_current_pass_count_buffer=lambda:None)
        context=dict(get_exec=exec_config,get_model=model,get_global_expert_distribution_recorder=recorder,
                     get_parallel=S(moe_ep_size=1,moe_ep_rank=0,tp_group=None),get_moe_a2a_backend=a2a,
                     get_moe_runner_backend=runner,get_deepep_mode=deepep_mode,is_allocation_symmetric=False)
        for name,value in context.items():  # the copy's gates read all of them
            stack.enter_context(patch.object(T,name,return_value=value))
        for module in (H,N,NH):  # each of the others reads whichever of them it imports
            for name,value in context.items():
                if hasattr(module,name):stack.enter_context(patch.object(module,name,return_value=value))
        stack.enter_context(patch.object(U,'get_moe_a2a_backend',return_value=a2a))
        # outside the server there is no expert placement
        stack.enter_context(patch.object(ExpertLocationDispatchInfo,'init_new',classmethod(lambda cls,*args,**kwargs:None)))
        return stack

    def inputs(self,rows,experts,seed=0):
        generator=torch.Generator(device='cuda').manual_seed(seed)
        logits=torch.randn(rows,experts,device='cuda',generator=generator)
        hidden=torch.randn(rows,128,device='cuda',generator=generator).to(torch.bfloat16)
        bias=torch.randn(experts,device='cuda',generator=generator)*0.1
        return hidden,logits,bias

    def reference(self,call):
        """the upstream function with the upstream module in place; when its own kernel path cannot
        run here there is nothing to compare with, so the case is skipped naming the error"""
        with upstream_module():
            try:return call()
            except Exception as error:self.skipTest('the upstream reference cannot run here: %r'%(error,))

    def assert_same_routing(self,upstream,copy,valid):
        """the first `valid` rows select the same experts with the same weights"""
        upstream_ids,upstream_weights=by_id(upstream.topk_ids[:valid],upstream.topk_weights[:valid])
        copy_ids,copy_weights=by_id(copy.topk_ids[:valid],copy.topk_weights[:valid])
        torch.testing.assert_close(copy_ids,upstream_ids,rtol=0,atol=0)
        torch.testing.assert_close(copy_weights,upstream_weights,rtol=1e-4,atol=1e-6)

    def assert_padded_rows_inert(self,output,valid):
        """a padded row either is masked out of the dispatch (-1) or carries no weight"""
        ids,weights=output.topk_ids[valid:].long(),output.topk_weights[valid:]
        inert=(ids==-1).all(dim=1)|(weights==0).all(dim=1)
        self.assertTrue(bool(inert.all()),'%d padded rows are neither masked nor weightless'%int((~inert).sum()))

    def test_the_hooks_are_over_the_module(self):
        """the differential is only meaningful if the reference is upstream code and the module now
        routes through the copy"""
        self.assertEqual(len(UPSTREAM),12)
        for target,original in UPSTREAM.items():
            # a hook is a closure of hook_registry._wrap_fn; torch.compile wrappers keep their own file
            self.assertFalse(original.__code__.co_filename.replace('\\','/').endswith('/plugins/hook_registry.py'),
                             '%s was taken after the hooks went over it'%target)
            owner,name=owner_and_name(target)
            self.assertIsNot(getattr(owner,name),original,'%s is still the upstream attribute'%target)
        with self.fixture(),patch.object(T,'_simulated_expert_balance',True):
            with self.assertRaisesRegex(ValueError,'contiguous expert'):
                N.select_experts(torch.empty(4,128,device='cuda'),torch.empty(4,64,device='cuda'),N.TopKConfig(top_k=4),expert_location_dispatch_info=object())

    def test_softmax_topk_matches_upstream(self):
        hidden,logits,_=self.inputs(17,256)
        for renormalize in (True,False):
            cfg=N.TopKConfig(top_k=8,renormalize=renormalize,allow_routed_experts_capture=False)
            with self.fixture():
                copy=N.select_experts(hidden,logits,cfg)
                upstream=self.reference(lambda:as_installed('select_experts')(hidden,logits,cfg))
            torch.cuda.synchronize()
            self.assert_same_routing(upstream,copy,17)

    def test_grouped_sigmoid_with_bias_matches_upstream(self):
        hidden,logits,bias=self.inputs(17,256)
        cfg=N.TopKConfig(top_k=8,use_grouped_topk=True,num_expert_group=8,topk_group=4,scoring_func='sigmoid',
                         correction_bias=bias,routed_scaling_factor=2.5,allow_routed_experts_capture=False)
        with self.fixture():
            copy=N.select_experts(hidden,logits,cfg)
            upstream=self.reference(lambda:as_installed('select_experts')(hidden,logits,cfg))
        torch.cuda.synchronize()
        self.assert_same_routing(upstream,copy,17)

    def test_sqrtsoftplus_with_bias_matches_upstream(self):
        hidden,logits,bias=self.inputs(17,384)
        for log1p in (False,True):
            cfg=N.TopKConfig(top_k=6,scoring_func='sqrtsoftplus',correction_bias=bias,routed_scaling_factor=2.5,
                             sqrtsoftplus_log1p=log1p,allow_routed_experts_capture=False)
            with self.fixture():
                copy=N.select_experts(hidden,logits,cfg)
                upstream=self.reference(lambda:as_installed('select_experts')(hidden,logits,cfg))
            torch.cuda.synchronize()
            self.assert_same_routing(upstream,copy,17)

    def test_padded_rows_match_upstream_on_the_valid_rows(self):
        hidden,logits,_=self.inputs(17,256)
        count=torch.tensor(11,device='cuda',dtype=torch.int32)
        cfg=N.TopKConfig(top_k=8,allow_routed_experts_capture=False)
        with self.fixture():
            copy=N.select_experts(hidden,logits,cfg,layer_id=2,num_token_non_padded=count)
            upstream=self.reference(lambda:as_installed('select_experts')(hidden,logits,cfg,layer_id=2,num_token_non_padded=count))
        torch.cuda.synchronize()
        self.assert_same_routing(upstream,copy,11)
        self.assert_padded_rows_inert(copy,11)

    def test_fused_shared_slot_matches_upstream(self):
        hidden,logits,_=self.inputs(17,256)
        # since SGLang 1.0 top_k counts the shared slot behind the 8 routed experts
        cfg=N.TopKConfig(top_k=9,shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),allow_routed_experts_capture=False)
        with self.fixture(shared=1):
            copy=N.select_experts(hidden,logits,cfg)
            upstream=self.reference(lambda:as_installed('select_experts')(hidden,logits,cfg))
        torch.cuda.synchronize()
        self.assert_same_routing(upstream,copy,17)

    def test_topk_class_matches_upstream_class(self):
        hidden,logits,bias=self.inputs(17,256)
        for options in ({'scoring_func':'softmax'},{'scoring_func':'sigmoid','use_grouped_topk':True,'num_expert_group':8,'topk_group':4,
                        'correction_bias':bias,'routed_scaling_factor':2.5}):
            with self.fixture():
                copy=N.TopK(8,layer_id=2,is_draft=False,output_format=N.TopKOutputFormat.STANDARD,allow_routed_experts_capture=False,**options)
                reference=UpstreamTopK(8,layer_id=2,is_draft=False,output_format=N.TopKOutputFormat.STANDARD,allow_routed_experts_capture=False,**options)
                self.assertEqual(copy.topk_config.top_k,reference.topk_config.top_k)
                self.assertEqual(copy.topk_config.num_shared_topk_slots,reference.topk_config.num_shared_topk_slots)
                self.assertEqual((copy.layer_id,copy.is_draft),(reference.layer_id,reference.is_draft))
                copy_out=copy(hidden,logits)
                reference_out=self.reference(lambda:reference(hidden,logits))
            torch.cuda.synchronize()
            self.assert_same_routing(reference_out,copy_out,17)

    def test_hash_topk_class_matches_upstream_class(self):
        hidden,logits,_=self.inputs(17,256)
        input_ids=torch.arange(17,device='cuda',dtype=torch.int64)
        count=torch.tensor(11,device='cuda',dtype=torch.int32)
        with self.fixture(),torch.device('cuda'):
            copy=NH.HashTopK(8,256,vocab_size=64,routed_scaling_factor=2.5,layer_id=2,is_draft=False)
            reference=UpstreamHashTopK(8,256,vocab_size=64,routed_scaling_factor=2.5,layer_id=2,is_draft=False)
            table=(torch.arange(64*8,device='cuda').reshape(64,8)*7%256).int()
            reference.tid2eid.copy_(table)
            copy.tid2eid.copy_(table)
            copy_out=copy(hidden,logits,input_ids,num_token_non_padded=count)
            reference_out=self.reference(lambda:reference(hidden,logits,input_ids,num_token_non_padded=count))
        torch.cuda.synchronize()
        self.assert_same_routing(reference_out,copy_out,11)
        self.assert_padded_rows_inert(copy_out,11)


if __name__=='__main__':
    unittest.main()
