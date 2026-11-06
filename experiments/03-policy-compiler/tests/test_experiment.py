from weight_space_demo.compiler import compare, compile_goal_seeker, patch_for_pressure_switch
from weight_space_demo.network import TinyPolicy
from weight_space_demo.world import run_episode


def test_zero_policy_contains_only_zeroes():
    policy = TinyPolicy.zeros()
    assert all(not array.any() for array in policy.arrays())


def test_compiled_policy_stalls_at_closed_gate():
    world = run_episode(compile_goal_seeker(TinyPolicy.zeros()))
    assert not world.succeeded
    assert not world.gate_open


def test_sparse_patch_opens_gate_and_reaches_goal():
    compiled = compile_goal_seeker(TinyPolicy.zeros())
    patched = patch_for_pressure_switch(compiled)
    world = run_episode(patched)
    assert world.succeeded
    assert world.gate_open
    assert compare(compiled, patched).changed == 16


def test_patch_is_inactive_after_gate_opens():
    compiled = compile_goal_seeker(TinyPolicy.zeros())
    patched = patch_for_pressure_switch(compiled)
    observation = run_episode(patched).observation()
    assert compiled.act(observation) == patched.act(observation)

