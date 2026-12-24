"""The learner: policy, value network, rollout, advantages and PPO updates.

Input: world observations and rewards *already* computed by the environment.
Output: a trained policy and its optimizer state. PPO does not set reward
weights or decide which experiment branch wins.

Evaluation kernels stay here for now to reuse the identical JAX policy
inference path; their scoring and experiment selection live elsewhere.
"""
from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np

from .contracts import (ACTION_DIM, OBS_DIM, BASE_OBS_FIELDS, HISTORY_LEN,
                        OBS_NORMALIZED_FIELDS, OBS_SCHEMA_TERRAIN,
                        TERRAIN_RANGE_FIELDS, TERRAIN_VALID_FIELDS,
                        actor_observation_fields)
from .environment import T
from .directional import contact_pair_mask
from .directional import heading_rate_request
from .contracts import CONTROL_DT, P


def _contact_arrays(data):
    """The padded MJX contact arrays, without deprecated Data.contact access.

    Modern MJX stores its contact buffer in Data._impl; older Data objects
    expose contact directly. This accessor is read-only and does not change
    the collision masks, the physics or the frozen examiner's scoring.
    """
    return getattr(data, '_impl', data).contact


def hip_roll_action_saturation(xp, raw_action, academy_active):
    """Read-only sampled hip-roll command saturation, Academy vs other roles.

    Columns 0 and 3 are right/left HIP ROLL in the six-servo action contract.
    Clip means a sampled network command exceeded the [-1,1] action range;
    it does NOT measure actual physical motor torque or prove cause of drift.
    Record raw signed means to distinguish a preferred saturated direction
    from symmetric high exploration. Unknown cohorts report -1.
    """
    active = academy_active > .5
    out = {}
    for cohort, mask in (('academy', active), ('other', ~active)):
        count = xp.sum(mask.astype(raw_action.dtype))
        denom = xp.maximum(count, 1.)
        out[f'hip_roll_frames_{cohort}'] = count
        for idx, side in ((0, 'right'), (3, 'left')):
            v = raw_action[..., idx]
            clip = xp.abs(v) > 1.
            out[f'hip_roll_clip_{side}_{cohort}'] = xp.where(
                count > 0., xp.sum(xp.where(mask, clip, False)) / denom, -1.)
            out[f'hip_roll_raw_{side}_{cohort}'] = xp.where(
                count > 0., xp.sum(xp.where(mask, v, 0.)) / denom, -1.)
    return out


def stair_terminal_credit_stats(xp, advantage, reward, value, finished):
    """Pre-update PPO credit at genuine short-climb terminal transitions.

    The actor is optimised with BATCH-NORMALISED advantages, not reward alone.
    A positive +8 completion payment can still produce a negative advantage
    when the critic values the continuing per-frame reward more highly.
    This diagnostic uses the SAME pre-update GAE and normalisation as PPO;
    it changes neither optimisation nor the environment. A -1 measurement
    means no completed stair event in this rollout, not a negative score.
    """
    matched = finished > .5
    count = xp.sum(matched.astype(advantage.dtype))
    denom = xp.maximum(count, 1.)
    normalised = (advantage - xp.mean(advantage)) / (
        xp.std(advantage) + 1e-8)

    def conditional_mean(values):
        result = xp.sum(xp.where(matched, values, 0.)) / denom
        return xp.where(count > 0., result, -1.)

    return {
        'stair_credit_finish_events': count,
        'stair_credit_finish_reward': conditional_mean(reward),
        'stair_credit_finish_value': conditional_mean(value),
        # On a genuine absorbing terminal, delta = reward - V(s).
        'stair_credit_finish_td': conditional_mean(reward - value),
        'stair_credit_finish_adv_raw': conditional_mean(advantage),
        'stair_credit_finish_adv_normalised': conditional_mean(normalised),
        'stair_credit_finish_negative_fraction': conditional_mean(
            (normalised < 0.).astype(advantage.dtype)),
    }


# Fixed current PPO doctrine. These are not experiment knobs in modern EMU;
# training_config records them with each run, while this module owns their use.
PPO_GAMMA = 0.99
PPO_GAE_LAMBDA = 0.95
PPO_CLIP_EPS = 0.20
PPO_MAX_GRAD_NORM = 1.0
PPO_HIDDEN_SIZES = (256, 256)
PPO_LOG_STD_INIT = -1.55
PPO_STD_MIN = 0.10
PPO_STD_MAX = 0.60
PPO_MAX_CONSECUTIVE_NONFINITE = 100
PPO_KL_HARD_STOP = 1.0
PPO_VALUE_HUBER_DELTA = 10.0

PPO_DOCTRINE = {
    'PPO_GAMMA': PPO_GAMMA,
    'PPO_GAE_LAMBDA': PPO_GAE_LAMBDA,
    'PPO_CLIP_EPS': PPO_CLIP_EPS,
    'PPO_MAX_GRAD_NORM': PPO_MAX_GRAD_NORM,
    'PPO_HIDDEN_SIZES': PPO_HIDDEN_SIZES,
    'PPO_LOG_STD_INIT': PPO_LOG_STD_INIT,
    'PPO_STD_MIN': PPO_STD_MIN,
    'PPO_STD_MAX': PPO_STD_MAX,
    'PPO_MAX_CONSECUTIVE_NONFINITE': PPO_MAX_CONSECUTIVE_NONFINITE,
    'PPO_KL_HARD_STOP': PPO_KL_HARD_STOP,
    'PPO_VALUE_HUBER_DELTA': PPO_VALUE_HUBER_DELTA,
}

# ---------------------------------------------------------------------------
# Observation normalization.
#
# Observations mix quantities with very different physical scales. Running
# mean/variance statistics therefore live beside PPOState and are checkpointed
# explicitly. Keeping them outside PPOState makes the JIT/state plumbing simpler
# and lets recovery restore the representation independently of network weights.

def update_running_stats(mean, var, count, batch):
    """Chan et al. parallel variance algorithm — a batch update of a running
    mean/var estimate. Standard, well-documented, numerically stable."""
    import jax.numpy as jnp
    batch_mean = jnp.mean(batch, axis=0)
    batch_var = jnp.var(batch, axis=0)
    batch_count = batch.shape[0]
    delta = batch_mean - mean
    tot_count = count + batch_count
    new_mean = mean + delta * batch_count / tot_count
    m_a = var * count
    m_b = batch_var * batch_count
    m2 = m_a + m_b + delta ** 2 * count * batch_count / tot_count
    new_var = m2 / tot_count
    return new_mean, new_var, tot_count


def normalize_obs(obs, obs_mean, obs_std, obs_norm_mask=None):
    import jax.numpy as jnp
    z = jnp.clip((obs - obs_mean) / obs_std, -10.0, 10.0)
    if obs_norm_mask is None:
        return z
    # Keep bounded/categorical channels in their natural coordinates when
    # requested. This prevents curriculum-driven frequency changes (notably
    # regime one-hots) from moving the policy's coordinate system.
    return jnp.where(obs_norm_mask > 0.5, z, obs)


def build_obs_norm_mask(observation_schema: str = OBS_SCHEMA_TERRAIN):
    """The ONE 360-input actor: normalize physical scales, not valid bits."""
    import numpy as _np
    fields=actor_observation_fields(observation_schema)
    normalised=(OBS_NORMALIZED_FIELDS |
                {'ground_forward_grade_rad','ground_sideways_grade_rad'} |
                set(TERRAIN_RANGE_FIELDS))
    base=_np.asarray(
        [1.0 if name in normalised else 0.0 for name in fields],
        dtype=_np.float32)
    return _np.tile(base,HISTORY_LEN)


# ---------------------------------------------------------------------------
# PPO implementation.
# ---------------------------------------------------------------------------

class PPOState(NamedTuple):
    params: Any
    opt_state: Any
    env_state: Any
    obs: Any
    key: Any
    memory: Any = None


def parameter_group_labels(_params):
    """Prefix labels consumed by optax.partition.

    Optax explicitly permits this tree to be a prefix of the parameter tree,
    so the labels apply recursively to every leaf below ``pi`` and ``vf``.
    """
    labels={'pi': 'policy', 'vf': 'value', 'log_std': 'policy'}
    if 'gru' in _params:
        labels['gru']='policy'
    return labels


def expected_param_shapes(obs_dim: int = OBS_DIM, action_dim: int = ACTION_DIM):
    """Pure-Python shape contract for the current policy/value parameter tree."""
    def mlp(out_dim: int):
        sizes = (int(obs_dim),) + tuple(PPO_HIDDEN_SIZES) + (int(out_dim),)
        return [
            {'w': (fan_in, fan_out), 'b': (fan_out,)}
            for fan_in, fan_out in zip(sizes[:-1], sizes[1:])
        ]
    return {'pi': mlp(action_dim), 'vf': mlp(1), 'log_std': (int(action_dim),)}


def make_trainer(env, *, seed: int, lr: float, rollout: int, epochs: int, minibatches: int,
                 entropy_cost: float = 0.002, value_cost: float = 0.5,
                 exploration_floor: float = PPO_STD_MIN, lab_replay=None, recurrent=False):
    import jax
    import jax.numpy as jnp
    import optax

    if recurrent:
        from . import gen3
        if lab_replay is not None or env.num_envs % minibatches:
            raise ValueError("Sequence PPO requires whole worlds and no replay")
    if not PPO_STD_MIN<=exploration_floor<=PPO_STD_MAX:
        raise ValueError('Invalid lab exploration floor')
    replay = None if lab_replay is None else tuple(jnp.asarray(v,dtype=jnp.float32) for v in lab_replay)
    if replay is not None and (len(replay)!=3 or replay[0].ndim!=2 or replay[0].shape[1]!=360 or replay[1].shape!=(len(replay[0]),6) or replay[2].shape!=(len(replay[0]),) or not len(replay[0])):
        raise ValueError('Invalid lab replay arrays')
    obs_norm_mask = jnp.asarray(build_obs_norm_mask(getattr(env, 'observation_schema', OBS_SCHEMA_TERRAIN)), dtype=jnp.float32)

    _tmp_state, _tmp_obs = env.reset({})
    obs_dim = int(_tmp_obs.shape[-1])
    action_dim = ACTION_DIM
    rollout = int(rollout)
    epochs = int(epochs)
    minibatches = int(max(1, minibatches))
    batch_size = rollout * env.num_envs
    if batch_size % minibatches != 0:
        # Keep the implementation simple/predictable. The CLI chooses sane defaults.
        raise ValueError(f'rollout*envs={batch_size} must be divisible by minibatches={minibatches}')
    mb_size = batch_size // minibatches

    def init_layer(k, fan_in, fan_out, scale=1.0):
        w = jax.random.normal(k, (fan_in, fan_out), dtype=jnp.float32) * (scale / jnp.sqrt(float(fan_in)))
        b = jnp.zeros((fan_out,), dtype=jnp.float32)
        return {'w': w, 'b': b}

    def init_mlp(k, out_dim, out_scale=1.0):
        sizes = (int(obs_dim),) + PPO_HIDDEN_SIZES + (int(out_dim),)
        keys = jax.random.split(k, len(sizes)-1)
        layers = []
        for i, (ki, fan_in, fan_out) in enumerate(zip(keys, sizes[:-1], sizes[1:])):
            scale = out_scale if i == len(sizes)-2 else np.sqrt(2.0)
            layers.append(init_layer(ki, fan_in, fan_out, scale=scale))
        return layers

    def init_params(k):
        k1,k2,k3 = jax.random.split(k, 3)
        return {
            **({'gru':gen3.init(jax.random.fold_in(k,301),PPO_HIDDEN_SIZES[0])} if recurrent else {}),
            'pi': init_mlp(k1, action_dim, out_scale=0.01),
            'vf': init_mlp(k2, 1, out_scale=1.0),
            'log_std': jnp.full((action_dim,), PPO_LOG_STD_INIT, dtype=jnp.float32),
        }

    def mlp(layers, x):
        for layer in layers[:-1]:
            x = jnp.tanh(x @ layer['w'] + layer['b'])
        return x @ layers[-1]['w'] + layers[-1]['b']

    def apply(params, obs):
        mean = mlp(params['pi'], obs)
        value = jnp.squeeze(mlp(params['vf'], obs), axis=-1)
        return mean, value

    # Exploration-std floor/ceiling, applied in the forward pass (so the
    # stored parameter can wander but the *behavioural* std can't leave
    # this band). Two reasons, one defensive and one mechanical.
    #   Defensive: `log_std` is a plain trainable parameter with no
    #   stop_gradient, no annealing and only entropy_cost=0.002 pushing back.
    #   A real run drifted from sigma=0.212 at birth to 0.126 by 50M steps
    #   and was still trending down; there is nothing in the code that
    #   would stop it reaching ~0 given enough steps.
    #   Mechanical: KL between two Gaussians with the same std scales as
    #   (delta_mu)^2 / (2*sigma^2). Every factor-of-2 shrink in sigma makes
    #   the SAME parameter step cost 4x the KL, which can turn a KL guard
    #   that fires occasionally early in a run into one that fires on
    #   every update later, even with nothing else about the configuration
    #   changing. A floor keeps the trust region a fixed-ish size in
    #   behaviour space instead of quietly collapsing.
    # 0.10 is chosen as insurance, not as a tuned value: comfortably below
    # where exploration std has been observed to settle on a healthy run,
    # so it should never bind in practice and only engages if std really
    # is running away to zero.
    def eff_log_std(params):
        return jnp.clip(params['log_std'], float(np.log(exploration_floor)), float(np.log(PPO_STD_MAX)))

    def log_prob(params, mean, action):
        log_std = eff_log_std(params)
        std = jnp.exp(log_std)
        z = (action - mean) / std
        return -0.5 * jnp.sum(z*z + 2.0*log_std + jnp.log(2.0*jnp.pi), axis=-1)

    def entropy(params):
        log_std = eff_log_std(params)
        return jnp.sum(log_std + 0.5 * jnp.log(2.0 * jnp.pi * jnp.e), axis=-1)

    # clip_by_global_norm alone does NOT protect against a NaN gradient --
    # if any element is NaN, the global norm is NaN too, so the clip's
    # scale factor is NaN and it passes the NaN straight through. That is
    # exactly how one bad transition (e.g. an undetected physics
    # divergence -- see environment.py's physics_diverged guard) can turn
    # into a permanently-poisoned network: the optimizer writes that NaN
    # gradient into every weight, forever, with nothing to catch it.
    # apply_if_finite wraps the whole chain: a non-finite update is skipped
    # (params/opt_state held at their last good value) instead of applied,
    # and only forces the update through after max_consecutive_errors
    # skips in a row, so a real, sustained problem still surfaces instead
    # of silently stalling forever.
    # SEPARATE clipping budgets for policy vs value parameters. This
    # matters because right after a sudden reward-regime shift (e.g. the
    # moment of a collapse), the value function's prediction necessarily
    # lags -- it hasn't seen the new regime yet -- producing a value-loss
    # error that can be enormous (squared error against a return that just
    # swung by dozens of points). Under a SHARED clip_by_global_norm across
    # the whole params tree, that spike dominates the combined norm and the
    # clip scale factor collapses -- which shrinks the POLICY's own
    # gradient by the SAME factor, even though pi and vf share zero
    # parameters and the policy gradient (built from normalized advantages)
    # was perfectly well-scaled on its own. Measured directly: a realistic
    # post-collapse scenario suppressed the policy's effective applied
    # gradient to ~2% of what it would get clipped to independently --
    # the exact shape of "a correct, well-scaled corrective signal gets
    # silently neutralized by an unrelated value-function shock". This is
    # a plausible root-cause candidate for why gradient descent alone
    # doesn't self-correct a collapse even with curriculum retreated back
    # to the easiest possible task: the value function's own necessary
    # re-calibration can crowd out the policy's ability to learn from a
    # correctly-computed reward signal, every single update, for as long
    # as returns keep swinging.
    #
    # Also: value_loss now uses Huber (see PPO_VALUE_HUBER_DELTA below)
    # instead of raw MSE, which caps each individual sample's contribution
    # to the value gradient -- reduces how large a spike can even become
    # in the first place, independent of and complementary to the
    # separate-clipping fix below.
    optimiser = optax.apply_if_finite(
        optax.partition(
            {
                'policy': optax.chain(optax.clip_by_global_norm(PPO_MAX_GRAD_NORM), optax.adam(float(lr))),
                'value': optax.chain(optax.clip_by_global_norm(PPO_MAX_GRAD_NORM), optax.adam(float(lr))),
            },
            parameter_group_labels,
        ),
        max_consecutive_errors=PPO_MAX_CONSECUTIVE_NONFINITE,
    )

    def fresh_weights(run_seed):
        key = jax.random.PRNGKey(int(run_seed))
        key, pk, ek = jax.random.split(key, 3)
        params = init_params(pk)
        opt_state = optimiser.init(params)
        return params,opt_state,ek

    def make_initial_state(curriculum_params):
        params,opt_state,ek=fresh_weights(seed)
        env_state, obs = env.reset(curriculum_params)
        memory=(jnp.zeros((env.num_envs,gen3.WIDTH)),jnp.float32(1),jnp.zeros(env.num_envs)) if recurrent else None
        return PPOState(params, opt_state, env_state, obs, ek,memory)

    def policy_sample(params, obs, key, obs_mean, obs_std,memory):
        norm_obs = normalize_obs(obs, obs_mean, obs_std, obs_norm_mask)
        if recurrent:
            mean,h=gen3.actor(params,norm_obs,*memory)
            value=mlp(params['vf'],norm_obs)[...,0]
        else:
            mean,value=apply(params,norm_obs)
            h=None
        std = jnp.exp(eff_log_std(params))
        raw = mean + std * jax.random.normal(key, mean.shape, dtype=jnp.float32)
        action = jnp.clip(raw, -1.0, 1.0)
        # PPO likelihoods use the actual pre-clip Gaussian sample by default,
        # while only the action handed to the simulator is clipped. This keeps
        # old/new log-probabilities attached to the same random variable.
        # `ppo_action_clip_frac` is logged so late-run saturation remains visible.
        lp = log_prob(params, mean, raw)
        return action, raw, lp, value,h

    def rollout_once(state: PPOState, curriculum_params, obs_mean, obs_std):
        def one_step(carry, _):
            s, key = carry
            key, ak = jax.random.split(key)
            policy_obs=gen3.compass(s.obs,s.memory[2]) if recurrent else s.obs
            action, raw_action, lp, value,h = policy_sample(
                s.params, policy_obs, ak, obs_mean, obs_std,s.memory[:2] if recurrent else None)
            out = env.step(s.env_state, action, curriculum_params)
            bootstrap=out.bootstrap_obs
            if recurrent:
                angle=gen3.integrate(s.memory[2],s.obs,bootstrap,0.)
                bootstrap=gen3.compass(bootstrap,angle)
            trans = {
                'obs': policy_obs,
                'action': action,
                'raw_action': raw_action,
                'logp': lp,
                'value': value,
                'reward': out.reward,
                'done': out.done,
                # True physical falls AND task-goal completions are
                # absorbing terminals (bootstrap V=0). Ordinary timeout
                # remains a truncation, retaining exact value bootstrap.
                'terminal': jnp.maximum(
                    jnp.maximum(out.metrics['episode_fell'], out.metrics.get('crossing_deadline',0.)),
                    jnp.maximum(out.metrics['academy_goal_complete_new'],
                                out.metrics['academy_finish_new'])),
                'bootstrap_obs': bootstrap,
                'metrics': out.metrics,
            }
            memory=(gen3.clear(h,out.done),s.memory[1],jnp.where(out.done>0,0.,angle)) if recurrent else None
            s2 = PPOState(s.params, s.opt_state, out.state, out.obs, key,memory)
            return (s2, key), trans
        (s2, key2), traj = jax.lax.scan(one_step, (state, state.key), None, length=rollout)
        # Value every transition's true physical next state BEFORE the vec-env
        # auto-reset. This makes timeout bootstrapping exact instead of using
        # V(reset_state), while true physical failures still zero bootstrap.
        _, next_values = apply(s2.params, normalize_obs(traj['bootstrap_obs'], obs_mean, obs_std, obs_norm_mask))
        s2 = s2._replace(key=key2)
        return s2, traj, next_values

    def compute_gae(traj, next_values):
        """GAE with exact time-limit bootstrapping. `next_values[t]` is
        V(s_{t+1}) from the pre-reset physical state exposed by environment.py.
        A true fall zeros bootstrap; a timeout does not. Any episode boundary
        still resets the eligibility trace so advantages never bleed across
        auto-reset episodes."""
        rewards = traj['reward']
        dones = traj['done']
        terminals = traj['terminal']
        values = traj['value']
        deltas = rewards + PPO_GAMMA * next_values * (1.0 - terminals) - values
        def rev_step(gae, x):
            delta, done = x
            gae = delta + PPO_GAMMA * PPO_GAE_LAMBDA * (1.0 - done) * gae
            return gae, gae
        _, adv_rev = jax.lax.scan(rev_step, jnp.zeros_like(deltas[0]), (deltas[::-1], dones[::-1]))
        adv = adv_rev[::-1]
        return adv, adv + values

    def flatten_rollout(traj, adv, ret):
        flat = {
            'obs': traj['obs'].reshape((batch_size, obs_dim)),
            'action': traj['raw_action'].reshape((batch_size, action_dim)),
            'old_logp': traj['logp'].reshape((batch_size,)),
            'old_value': traj['value'].reshape((batch_size,)),
            'adv': adv.reshape((batch_size,)),
            'ret': ret.reshape((batch_size,)),
        }
        flat['adv'] = (flat['adv'] - jnp.mean(flat['adv'])) / (jnp.std(flat['adv']) + 1e-8)
        return flat

    def loss_fn(params, batch):
        if recurrent:
            _,mean=gen3.sequence(params,batch['obs'],batch['h'],batch['done'],batch['remember'])
            value=mlp(params['vf'],batch['obs'])[...,0]
        else:
            mean, value = apply(params, batch['obs'])
        new_logp = log_prob(params, mean, batch['action'])
        # `jnp.exp(new_logp - old_logp)` is unbounded. Once the policy is
        # under enough stress that new_logp drifts far from old_logp for
        # even one sample in a batch, exp() overflows to inf; multiplied by
        # a negative advantage that becomes -inf, and a single -inf in the
        # batch mean poisons the whole loss. The clipped surrogate (pg2)
        # already makes extreme ratios irrelevant to the actual PPO update
        # once inside jnp.minimum -- clipping the log-ratio before
        # exponentiating changes no optimization semantics, it just keeps
        # the intermediate values finite. Standard practice in most PPO
        # implementations.
        log_ratio = jnp.clip(new_logp - batch['old_logp'], -20.0, 20.0)
        ratio = jnp.exp(log_ratio)
        # Defense in depth: also guard the advantage itself against ever
        # carrying a stray inf/nan into the loss from further upstream
        # (GAE/returns), independent of the ratio fix above.
        adv = jnp.clip(jnp.nan_to_num(batch['adv']), -50.0, 50.0)
        pg1 = ratio * adv
        pg2 = jnp.clip(ratio, 1.0 - PPO_CLIP_EPS, 1.0 + PPO_CLIP_EPS) * adv
        policy_loss = -jnp.mean(jnp.minimum(pg1, pg2))
        value_loss = jnp.mean(optax.huber_loss(value, batch['ret'], delta=PPO_VALUE_HUBER_DELTA))
        ent = entropy(params)
        approx_kl = 0.5 * jnp.mean(log_ratio ** 2)
        clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > PPO_CLIP_EPS).astype(jnp.float32))
        loss = policy_loss + value_cost * value_loss - entropy_cost * ent
        if replay is not None:
            pred=mlp(params['pi'],batch['lab_obs'])
            from .movement_search import weighted_replay_loss
            replay_loss=weighted_replay_loss(jnp,pred,batch['lab_action'],batch['lab_weight'])
            loss=loss+replay_loss
        aux = {'policy_loss': policy_loss, 'value_loss': value_loss, 'entropy': ent, 'approx_kl': approx_kl, 'clip_frac': clip_frac,
               # Cheap per-term finite flags -- if a future run ever skips
               # gradients, these say which term to look at first instead
               # of starting the investigation from zero.
               'policy_loss_finite': jnp.isfinite(policy_loss).astype(jnp.float32),
               'value_loss_finite': jnp.isfinite(value_loss).astype(jnp.float32)}
        if replay is not None: aux['lab_replay_loss']=replay_loss
        return loss, aux

    # clip_by_global_norm bounds a step's magnitude, not its direction, so a
    # norm-bounded step can still walk fully in an already-diverged
    # direction. This is a standard PPO KL early-stop (as in SB3): once a
    # minibatch's approx_kl exceeds PPO_KL_HARD_STOP, stop applying further
    # updates for the rest of this call.
    #
    # PPO_KL_HARD_STOP=1.0 is a safety net, not the trust region itself (PPO's
    # trust region is the clipped surrogate, clip_eps=0.2) -- set high
    # enough that a healthy run essentially never touches it, low enough to
    # still catch a genuine runaway before it does real damage. A much
    # lower hard stop (e.g. 0.03) can saturate instead -- pinning most
    # minibatches to a single applied gradient step per update and feeding
    # the curriculum governor a permanently-saturated stress signal, which
    # is worse than the problem it's meant to prevent. Step-size control is
    # handled separately by LR_TARGET_UPDATE_KL below, a soft continuous
    # controller instead of a cliff.
    # Huber delta for the value loss -- errors up to this magnitude are
    # treated quadratically (same as ordinary MSE, preserving normal
    # fine-grained value learning), errors beyond it are treated linearly,
    # capping how large a single sample's contribution to the value
    # gradient can get. 10.0 is sized against this codebase's typical
    # per-step reward scale (a few points), not against the terminal fall
    # penalty specifically -- ordinary TD errors during healthy learning
    # should mostly stay well inside it.

    def update_minibatch(carry, mb_idx):
        params, opt_state, flat, perm, stopped, lr_scale = carry
        size=mb_size//rollout if recurrent else mb_size
        ids=jax.lax.dynamic_slice(perm,(mb_idx*size,),(size,))
        if recurrent:
            batch={k:v[:,ids] for k,v in flat.items() if k not in ('h','remember')}
            batch.update(h=flat['h'][ids],remember=flat['remember'])
        else:
            batch = {k: v[ids] for k, v in flat.items() if not k.startswith('lab_')}
        if replay is not None:
            demo_ids=ids[:min(256,mb_size)]
            demo_ids=demo_ids%len(replay[0])
            weights=replay[2][demo_ids]
            batch.update(lab_obs=flat['lab_obs'][demo_ids],lab_action=replay[1][demo_ids],lab_weight=weights)
        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch)
        def tree_l2(tree):
            leaves = jax.tree_util.tree_leaves(tree)
            return jnp.sqrt(jnp.sum(jnp.stack([jnp.sum(jnp.square(x)) for x in leaves])))
        grad_policy = {'pi': grads['pi'], 'log_std': grads['log_std']}
        grad_value = {'vf': grads['vf']}
        aux = {**aux,
               'grad_norm_policy_preclip': tree_l2(grad_policy),
               'grad_norm_value_preclip': tree_l2(grad_value)}
        new_updates, new_opt_state = optimiser.update(grads, opt_state, params)
        # `lr_scale` is a traced scalar supplied per update by the
        # KL-adaptive controller in train() -- effective lr = args.lr *
        # lr_scale. Applied to the optimiser's OUTPUT rather than by
        # rebuilding the optimiser, so Adam's moment estimates keep tracking
        # the raw gradients (rescaling them would make the controller fight
        # Adam's own normalization) and nothing re-jits when the lr moves.
        new_updates = jax.tree_util.tree_map(lambda u: u * lr_scale, new_updates)
        aux = {**aux,
               'update_norm_policy': tree_l2({'pi': new_updates['pi'], 'log_std': new_updates['log_std']}),
               'update_norm_value': tree_l2({'vf': new_updates['vf']})}
        new_params = optax.apply_updates(params, new_updates)
        apply_this = jnp.logical_not(stopped)
        params = jax.tree_util.tree_map(lambda new, old: jnp.where(apply_this, new, old), new_params, params)
        opt_state = jax.tree_util.tree_map(lambda new, old: jnp.where(apply_this, new, old), new_opt_state, opt_state)
        stopped = jnp.logical_or(stopped, aux['approx_kl'] > PPO_KL_HARD_STOP)
        aux = {**aux, 'loss': loss, 'kl_stopped': stopped.astype(jnp.float32)}
        return (params, opt_state, flat, perm, stopped, lr_scale), aux

    def update_epoch(carry, _):
        params, opt_state, flat, key, stopped, lr_scale = carry
        key, pk = jax.random.split(key)
        perm = jax.random.permutation(pk, env.num_envs if recurrent else batch_size)
        (params, opt_state, _, _, stopped, _), aux = jax.lax.scan(
            update_minibatch, (params, opt_state, flat, perm, stopped, lr_scale), jnp.arange(minibatches))
        aux_mean = {k: jnp.mean(v) for k, v in aux.items()}
        # The LAST minibatch's approx_kl, kept unaveraged. Every minibatch
        # measures divergence from the same fixed rollout policy, so this
        # one is "how far has this update walked in total" -- the quantity
        # a trust region is actually about. The mean over all minibatches
        # is a much weaker signal, dominated by the early, still-small
        # steps.
        aux_mean['approx_kl_final'] = aux['approx_kl'][-1]
        return (params, opt_state, flat, key, stopped, lr_scale), aux_mean

    @jax.jit
    def train_update(state: PPOState, curriculum_params, obs_mean, obs_std, lr_scale):
        initial_memory=state.memory
        state, traj, next_values = rollout_once(state, curriculum_params, obs_mean, obs_std)
        # This is the exact policy/optimizer state that GENERATED `traj`.
        # Health/checkpoint decisions made from this rollout must save THIS
        # state, not the post-gradient policy produced below.
        rollout_policy_state = state
        raw_obs_batch = traj['obs'].reshape((batch_size, obs_dim))
        adv, ret = compute_gae(traj, next_values)
        traj = {**traj, 'obs': normalize_obs(traj['obs'], obs_mean, obs_std, obs_norm_mask)}
        flat = flatten_rollout(traj, adv, ret)
        if recurrent:
            flat={k:v.reshape(rollout,env.num_envs,*v.shape[1:]) for k,v in flat.items()}
            flat.update(h=initial_memory[0],remember=initial_memory[1],done=traj['done'])
        if replay is not None:
            flat['lab_obs']=normalize_obs(replay[0],obs_mean,obs_std,obs_norm_mask)
        # explained_variance = 1 - Var[ret-value]/Var[ret], the standard
        # PPO value-function-health diagnostic (logged by Stable-
        # Baselines3, OpenAI Baselines, CleanRL, etc). Computed from
        # ROLLOUT-TIME predictions (old_value) against the actual GAE
        # returns, before this update's gradient steps touch anything --
        # "was the value function tracking reality coming into this
        # update". ~1.0 means well-calibrated; near 0 or negative means
        # it's not tracking at all, which is exactly the scenario the
        # separate policy/value gradient-clipping budgets above guard
        # against. Kept as a pre-update diagnostic deliberately, not
        # recomputed post-update, so it reflects the same "how well was
        # the value function doing" question every time, uncoupled from
        # how many epochs/minibatches happened this call.
        ret_var = jnp.var(flat['ret'])
        explained_variance = 1.0 - jnp.var(flat['ret'] - flat['old_value']) / jnp.maximum(ret_var, 1e-8)
        init_stopped = jnp.asarray(False)
        lr_scale = jnp.asarray(lr_scale, dtype=jnp.float32)
        (params, opt_state, _, key, _, _), aux = jax.lax.scan(
            update_epoch, (state.params, state.opt_state, flat, state.key, init_stopped, lr_scale), None, length=epochs)
        aux_mean = {k: jnp.mean(v) for k, v in aux.items()}
        # end of the last epoch's last minibatch = total divergence this update
        aux_mean['approx_kl_final'] = aux['approx_kl_final'][-1]
        aux_mean['lr_scale'] = lr_scale
        # Two cheap diagnostics:
        #  - action_clip_frac: what fraction of sampled components hit
        #    the +/-1 action bound. PPO correctly evaluates the RAW sampled
        #    Gaussian action's likelihood; the robot receives its clipped
        #    version. Rising action saturation can remove control authority
        #    without any optimizer KL warning. Log the actual joint/cohort.
        #  - adv_tail_frac: fraction of normalized advantages beyond 5 sigma.
        #    The terminal fall penalty is -65 to -110 against a per-step
        #    reward of ~+2.5, so the advantage distribution is expected to be
        #    heavy-tailed; this says how heavy, which bears directly on how
        #    coherent (and therefore how large in KL) a single step is.
        action_clip_mask = jnp.abs(traj['raw_action']) > 1.0
        action_clip_frac = jnp.mean(action_clip_mask.astype(jnp.float32))
        adv_tail_frac = jnp.mean((jnp.abs(flat['adv']) > 5.0).astype(jnp.float32))
        aux_mean['action_clip_frac'] = action_clip_frac
        aux_mean['adv_tail_frac'] = adv_tail_frac
        for ji in range(action_dim):
            aux_mean[f'action_clip_j{ji}'] = jnp.mean(action_clip_mask[..., ji].astype(jnp.float32))
        # Audit the increasing LEFT hip-roll saturation against cohort
        # identity, without touching the actor or the PPO loss.
        aux_mean.update(hip_roll_action_saturation(
            jnp, traj['raw_action'], traj['metrics']['academy_active']))
        # Per-regime credit/value diagnostics: a mixed-policy collapse can be
        # hidden by global advantage normalisation or a healthy global EV.
        raw_adv = adv.reshape((batch_size,))
        raw_ret = ret.reshape((batch_size,))
        raw_val = traj['value'].reshape((batch_size,))
        for rn in ('steady', 'transition', 'resilience'):
            mask = traj['metrics'][f'regime_{rn}_frontier'].reshape((batch_size,)) > 0.5
            n = jnp.maximum(1.0, jnp.sum(mask.astype(jnp.float32)))
            def masked_mean_x(x):
                return jnp.sum(jnp.where(mask, x, 0.0)) / n
            a_mu = masked_mean_x(raw_adv)
            a_var = masked_mean_x((raw_adv - a_mu) ** 2)
            r_mu = masked_mean_x(raw_ret)
            rv = masked_mean_x((raw_ret - r_mu) ** 2)
            err_mu = masked_mean_x(raw_ret - raw_val)
            err_var = masked_mean_x(((raw_ret - raw_val) - err_mu) ** 2)
            aux_mean[f'adv_mean_{rn}'] = a_mu
            aux_mean[f'adv_std_{rn}'] = jnp.sqrt(jnp.maximum(a_var, 0.0))
            aux_mean[f'value_ev_{rn}'] = 1.0 - err_var / jnp.maximum(rv, 1e-8)
        # Source-grounded reward-versus-continuation audit. A single
        # completed nursery climb is measured BEFORE advantage normalisation
        # and after it, using the exact batch PPO will optimise on.
        aux_mean.update(stair_terminal_credit_stats(
            jnp, raw_adv, traj['reward'].reshape((batch_size,)), raw_val,
            traj['metrics']['academy_finish_new'].reshape((batch_size,))))
        new_state = PPOState(params, opt_state, state.env_state, state.obs, key,state.memory)
        rollout_metrics = traj['metrics']
        if getattr(env,'transfer_school',False):
            rollout_metrics = {**rollout_metrics, 'transfer_action':traj['action']}
        # Mean exploration std, so a run can show directly whether
        # entropy is shrinking through a collapse (a real, literature-
        # documented risk in policy-gradient methods -- see LOG_STD_MIN's
        # own comment above) rather than that staying purely theoretical.
        # Taken post-update (this call's new params) since the point is
        # "where did exploration end up", not where it started.
        exploration_std_mean = jnp.mean(jnp.exp(eff_log_std(params)))
        aux_mean = {**aux_mean, 'rollout_reward_mean': jnp.mean(traj['reward']), 'rollout_done_rate': jnp.mean(traj['done']),
                    'explained_variance': explained_variance, 'exploration_std_mean': exploration_std_mean}
        return new_state, rollout_metrics, aux_mean, raw_obs_batch, rollout_policy_state

    def evaluate_summary(params, curriculum_params, obs_mean, obs_std, eval_key, horizon):
        """Same fixed evaluator semantics, but aggregate on-device.

        Keep only current environment state, first-fall status, and running
        sums on device, returning the compact summary consumed by held-out
        evaluation rather than transferring per-step histories to the host.

        Output order:
          survival, first_fall_step_mean, vx_mae, vy_mae, yaw_mae,
          gravity_z, foot_mid_cone, step_evidence, support,
          pitch_mae, height_shortfall_m
        """
        keys = jax.random.split(eval_key, env.num_envs)
        env_state = env._reset_with_keys(keys, curriculum_params)
        obs = env.obs(env_state)
        first_fall0 = jnp.full((env.num_envs,), -1, dtype=jnp.int32)
        sums0 = jnp.zeros((9,), dtype=jnp.float32)

        def one_step(i, carry):
            es, ob, first_fall, sums = carry
            mean, _ = apply(params, normalize_obs(ob, obs_mean, obs_std, obs_norm_mask))
            action = jnp.clip(mean, -1.0, 1.0)
            out = env.step(es, action, curriculum_params)
            m = out.metrics
            fell = m['episode_fell'] > 0.5
            first_fall = jnp.where(jnp.logical_and(first_fall < 0, fell), i + 1, first_fall)
            sums = sums + jnp.stack((
                jnp.sum(jnp.abs(m['vx'] - m['cmd_vx'])),
                jnp.sum(jnp.abs(m['vy'] - m['cmd_vy'])),
                jnp.sum(jnp.abs(m['yaw_rate'] - m['cmd_yaw'])),
                jnp.sum(m['gravity_z']),
                jnp.sum(m['foot_mid_cone']),
                jnp.sum(m['step_evidence']),
                jnp.sum(m['support']),
                jnp.sum(jnp.abs(m['body_pitch'] - m['cmd_pitch'])),
                jnp.sum(jnp.maximum(0.0, -m['height_error'])),
            ))
            return out.state, out.obs, first_fall, sums

        _, _, first_fall, sums = jax.lax.fori_loop(
            0, horizon, one_step, (env_state, obs, first_fall0, sums0))
        failed = first_fall >= 0
        failed_count = jnp.sum(failed.astype(jnp.float32))
        survival = 1.0 - failed_count / float(env.num_envs)
        first_fall_sum = jnp.sum(jnp.where(failed, first_fall, 0).astype(jnp.float32))
        first_fall_mean = jnp.where(
            failed_count > 0.0,
            first_fall_sum / jnp.maximum(failed_count, 1.0),
            jnp.asarray(float(horizon), dtype=jnp.float32),
        )
        denom = jnp.asarray(float(env.num_envs * horizon), dtype=jnp.float32)
        means = sums / denom
        return jnp.concatenate((jnp.stack((survival, first_fall_mean)), means))

    evaluate_summary = jax.jit(evaluate_summary, static_argnums=(5,))

    def evaluate_trace(params, curriculum_params, obs_mean, obs_std, eval_key,
                       horizon, heading_kp=0.0, operator_command=None,
                       command_schedule=None, gyro_bias=0., gyro_noise=0.,
                       gyro_delay_frames=0, phase_probe="normal", tof_probe="normal"):
        """Read-only matched course exam with explicit time-varying commands.

        The operator schedule drives reset, policy observation and the
        environment's own command ramp state. A controller may correct only
        yaw requests, and the independent examiner sees ORIGINAL requests.
        Controller yaw uses integrated noisy/delayed body gyro, never true
        simulator world yaw. Reset aftermath is truncated by gait_exam.py.
        """
        if phase_probe not in ("normal","hold","invert","random"):
            raise ValueError("invalid frozen-actor phase probe")
        if tof_probe not in ("normal","mask"):
            raise ValueError("invalid frozen-actor ToF probe")
        kp = float(heading_kp)
        delay = int(gyro_delay_frames)
        if not 0. <= kp <= 2. or not 0 <= delay <= 5:
            raise ValueError('invalid heading gain or sensor delay')
        if command_schedule is not None:
            schedule = jnp.asarray(command_schedule, dtype=jnp.float32)
            if schedule.shape != (horizon, 3):
                raise ValueError('command schedule must have shape (horizon,3)')
        elif operator_command is not None:
            schedule = jnp.broadcast_to(
                jnp.asarray(operator_command, dtype=jnp.float32), (horizon, 3))
        else:
            schedule = None
        keys = jax.random.split(eval_key, env.num_envs)
        reset_params = curriculum_params
        if schedule is not None:
            reset_params = (curriculum_params
                .at[P.probe_cmd_vx].set(schedule[0,0])
                .at[P.probe_cmd_vy].set(schedule[0,1])
                .at[P.probe_cmd_yaw].set(schedule[0,2]))
        initial = env._reset_with_keys(keys, reset_params)
        obs = env.obs(initial)
        if schedule is None:
            first = jnp.stack((initial.task[:, T.vx], initial.task[:, T.vy],
                               initial.task[:, T.yaw]),axis=-1)
            schedule = jnp.broadcast_to(first[None,:,:], (horizon, env.num_envs, 3))
        else:
            schedule = jnp.broadcast_to(schedule[:,None,:], (horizon,env.num_envs,3))
        command_idx = [BASE_OBS_FIELDS.index('cmd_vx'),
                       BASE_OBS_FIELDS.index('cmd_vy'),
                       BASE_OBS_FIELDS.index('cmd_yaw')]
        sensor_key = jax.random.fold_in(eval_key, 5016)
        noise = jax.random.normal(sensor_key,(horizon,env.num_envs))*jnp.asarray(gyro_noise)
        phase_noise=jax.random.uniform(
            jax.random.fold_in(eval_key,5051),
            (horizon,env.num_envs,HISTORY_LEN),minval=0.,
            maxval=2.*jnp.pi)
        phase_cols=(BASE_OBS_FIELDS.index("phase_sin"),
                    BASE_OBS_FIELDS.index("phase_cos"))
        tof_range_cols=tuple(actor_observation_fields(
            OBS_SCHEMA_TERRAIN).index(name) for name in TERRAIN_RANGE_FIELDS)
        tof_valid_cols=tuple(actor_observation_fields(
            OBS_SCHEMA_TERRAIN).index(name) for name in TERRAIN_VALID_FIELDS)
        bias = jnp.asarray(gyro_bias,dtype=jnp.float32)
        limit = env.yaw_max_rad_s
        # The live H40 world is a 2x2 window of 1m tiles, NOT the
        # retired nine 50cm slabs. Share this single terrain ownership
        # contract with the physical independent scorer.
        from .terrain_carpet_mjx import (
            TILE_M, TILE_COUNT, TILE_WINDOW_SIDE, TILE_SIZE_Z_M)

        def record_state(es):
            data=es.data
            rotation=env._rotation_body_to_world(data)
            yaw=jnp.arctan2(rotation[:,1,0],rotation[:,0,0])
            foot_geoms=tuple(int(x) for x in env.ids['foot_geoms'])
            # A non-planar square has TWO real support normals. Select
            # the triangle under this root, never the retired 9 boxes.
            prisms=tuple(int(g) for g in env.carpet_prism_geom_ids)
            contact=_contact_arrays(data)
            contacts=jnp.any(jnp.stack(tuple(
                contact_pair_mask(jnp,contact.geom1,
                                  contact.geom2,contact.dist,
                                  int(g),foot_geoms)
                for g in prisms),axis=1),axis=1)
            tile=jnp.floor(data.qpos[:,:2]/TILE_M).astype(jnp.int32)
            slot=(jnp.mod(tile[:,0],TILE_WINDOW_SIDE)
                  +TILE_WINDOW_SIDE*jnp.mod(tile[:,1],TILE_WINDOW_SIDE))
            h=es.carpet_hfields.reshape((env.num_envs,TILE_COUNT,4))
            chosen=jnp.take_along_axis(
                h,slot[:,None,None],axis=1)[:,0,:]
            u=(data.qpos[:,0]/TILE_M-tile[:,0].astype(jnp.float32))
            v=(data.qpos[:,1]/TILE_M-tile[:,1].astype(jnp.float32))
            gx=jnp.where(u+v<=1.,chosen[:,1]-chosen[:,0],
                                    chosen[:,3]-chosen[:,2])
            gy=jnp.where(u+v<=1.,chosen[:,2]-chosen[:,0],
                                    chosen[:,3]-chosen[:,1])
            # hfield samples are scaled by 0.50m on the actual prism
            # surface. Divide that real rise by the current 1m tile width:
            # normalized hfield deltas alone would double the grade.
            gradient_scale=TILE_SIZE_Z_M/TILE_M
            normal=jnp.stack((-gx*gradient_scale,-gy*gradient_scale,
                              jnp.ones_like(gx)),axis=1)
            floor_normal=normal/jnp.linalg.norm(normal,axis=1,keepdims=True)
            top=env._carpet_real_top_height(
                data,data.qpos[:,:3][:,None,:],es.carpet_hfields)[:,0]
            floor_origin=jnp.stack((
                data.qpos[:,0],data.qpos[:,1],
                jnp.where(jnp.isfinite(top),top,0.)),axis=1)
            return (data.qpos[:,:2],yaw,data.xpos[:,env.foot_bodies,:],
                    contacts,floor_normal,floor_origin)

        def step(carry, inputs):
            es, ob, target, estimate, history_gyro = carry
            cmd, sensor_noise, phase_draws = inputs
            xy,yaw,foot_xyz,contacts,floor_normal,floor_origin=record_state(es)
            raw_gyro=env._body_packets(es.data)[2][:,2]
            sampled_gyro=raw_gyro+bias+sensor_noise
            # Preserve an initial sample across the sensor's latency window.
            if delay:
                delayed_gyro=history_gyro[0]
                next_history=jnp.concatenate((history_gyro[1:],sampled_gyro[None,:]),axis=0)
            else:
                delayed_gyro=sampled_gyro
                next_history=history_gyro
            next_target=target+cmd[:,2]*CONTROL_DT
            next_estimate=estimate+delayed_gyro*CONTROL_DT
            corrected,error=heading_rate_request(
                jnp,cmd[:,2],next_target,next_estimate,kp=kp,max_rate=limit)
            # An assisted actor must receive the same effective command it
            # receives in training, but the examiner reports OPERATOR cmd.
            # The env already computed its next controller demand on the
            # previous step; don't integrate it a second time in this loop.
            xy_policy=cmd[:,:2]
            if env.velocity_i_multiplier>1.:
                old_raw=es.raw_velocity_command
                changed=jnp.any(jnp.abs(xy_policy-old_raw)>.005,axis=1)
                xy_policy=jnp.where(changed[:,None],xy_policy,
                                    es.task[:,[T.vx,T.vy]])
            actual_cmd=jnp.concatenate((xy_policy,corrected[:,None]),axis=1)
            # CRITICAL: env.step computes cmd_now from cmd_ramp_from/target.
            # Update BOTH this internal ramp and what the policy observed;
            # changing only the task vector is silently undone in env.step.
            # Keep raw operator vx/vy in the lesson's command ramp;
            # only the actor's request and observation are I-boosted.
            # Otherwise the boosted request becomes tomorrow's 'raw' goal.
            raw_ramp_cmd=jnp.stack((cmd[:,0],cmd[:,1],corrected),axis=-1)
            target_cmd=es.cmd_target.at[:,:3].set(raw_ramp_cmd)
            from_cmd=es.cmd_ramp_from.at[:,:3].set(raw_ramp_cmd)
            task=(es.task.at[:,T.vx].set(actual_cmd[:,0])
                         .at[:,T.vy].set(actual_cmd[:,1])
                         .at[:,T.yaw].set(corrected))
            hist=(es.hist.at[:,-1,command_idx[0]].set(actual_cmd[:,0])
                         .at[:,-1,command_idx[1]].set(actual_cmd[:,1])
                         .at[:,-1,command_idx[2]].set(corrected))
            staged=es._replace(
                task=task, hist=hist,
                raw_velocity_command=cmd[:,:2],cmd_target=target_cmd,
                cmd_ramp_from=from_cmd,
                cmd_ramp_frac=jnp.ones_like(es.cmd_ramp_frac),
                cmd_ramp_speed=jnp.zeros_like(es.cmd_ramp_speed),
                cmd_hold_left=jnp.full_like(es.cmd_hold_left,1000000000))
            # Frozen-policy INPUT-ONLY intervention. Keep env phase,
            # reward, sensor acquisition and source normalizer unchanged.
            # Both channels always form a valid point on the unit circle.
            if phase_probe=="hold":
                hist=hist.at[:,:,phase_cols[0]].set(0.)
                hist=hist.at[:,:,phase_cols[1]].set(1.)
            elif phase_probe=="invert":
                hist=hist.at[:,:,phase_cols[0]].set(-hist[:,:,phase_cols[0]])
                hist=hist.at[:,:,phase_cols[1]].set(-hist[:,:,phase_cols[1]])
            elif phase_probe=="random":
                hist=hist.at[:,:,phase_cols[0]].set(jnp.sin(phase_draws))
                hist=hist.at[:,:,phase_cols[1]].set(jnp.cos(phase_draws))
            if tof_probe=="mask":
                hist=hist.at[:,:,tof_range_cols].set(1.5)
                hist=hist.at[:,:,tof_valid_cols].set(0.)
            policy_obs=hist.reshape((env.num_envs, obs_dim))
            # Frozen exams need only the actor, never a value network or
            # optimiser. This permits identical evaluation of exported .emupolicy
            # actors and full schema-7 checkpoints through ONE MJX trace path.
            mean=mlp(params['pi'], normalize_obs(policy_obs,obs_mean,obs_std,obs_norm_mask))
            out=env.step(staged,jnp.clip(mean,-1.,1.),curriculum_params)
            sample=dict(
                position_xy=xy,heading_rad=yaw,
                policy_phase_rad=es.phase,
                foot_xyz=foot_xyz,floor_contact=contacts,
                actor_action=jnp.clip(mean,-1.,1.),
                stance_slip_proxy=out.metrics['exam_stance_slip_proxy'],
                floor_normal_world=floor_normal,floor_origin_world=floor_origin,
                command=cmd,
                policy_cmd_vx=actual_cmd[:,0],policy_cmd_vy=actual_cmd[:,1],
                issued_yaw_rate=corrected,
                delivered_task_yaw_rate=staged.task[:,T.yaw],
                next_task_yaw_rate=out.state.task[:,T.yaw],
                estimated_heading_rad=next_estimate,
                requested_heading_rad=next_target,
                controller_heading_error_rad=error,
                gyro_sample_rad_s=sampled_gyro,
                gyro_delayed_rad_s=delayed_gyro,
                root_qvel=es.data.qvel[:,:6],
                # Pre-step arrays are the *post-physics* state of the preceding
                # control frame. The host examiner shifts them one frame and
                # truncates at the first done, avoiding reset-contaminated data.
                servo_torque_nm=es.data.actuator_force[:,:ACTION_DIM],
                servo_joint_rate_rad_s=es.data.qvel[:,env.act_qvel],
                # Eight explicit spring joints: six motor-supporting hinges,
                # then right/left passive shin flex. Sample PRE-step poses
                # so energy differences align with signed course displacement.
                spring_joint_qpos_rad=es.data.qpos[:,env.spring_qpos],
                # These scalar diagnostics come from this step's pre-reset
                # physical result, not from the reset state in out.state.
                servo_shaft_abs_power_w=out.metrics['servo_shaft_abs_power_w'],
                servo_shaft_drive_power_w=out.metrics['servo_shaft_drive_power_w'],
                servo_shaft_brake_power_w=out.metrics['servo_shaft_brake_power_w'],
                spring_potential_energy_j=out.metrics['spring_potential_energy_j'],
                shin_spring_energy_j=out.metrics['shin_spring_energy_j'],
                done=out.done,fell=out.metrics['episode_fell'],
                # Read-only physical diagnostics, using the same pre-reset
                # reward measurements as the actual training environment.
                terrain_support=out.metrics['support'],
                terrain_bad_contact=out.metrics['bad_contact'],
                # Independent goal certification uses raw poststep pose,
                # matched with the poststep physical contact health below.
                # It never reads the teacher's goal-completion reward flag.
                physical_position_xy_after_step=out.metrics[
                    'physical_position_xy_after_step'],
                physical_heading_rad_after_step=out.metrics[
                    'physical_heading_rad_after_step'],
                terrain_vx=out.metrics['vx'],
                terrain_height=out.metrics['height'],
                terrain_gravity_z=out.metrics['gravity_z'],
                terrain_fall_height=out.metrics['fall_height'],
                terrain_fall_tilt=out.metrics['fall_tilt'],
                terrain_fall_roll_rate=out.metrics['fall_roll_rate'],
                terrain_fall_pitch_rate=out.metrics['fall_pitch_rate'],
                terrain_timeout=out.metrics['episode_timeout'],
                # Actual disturbance delivered in the previous MJX step;
                # recorded only for frozen recovery assessment.
                applied_push_force_n=jnp.linalg.norm(es.push_force,axis=1))
            if env.terrain_carpet:
                # Raw pre-step MJX contact pairs and full physical solid
                # transforms for a separate NUMPY trajectory scorer. These
                # are independent of the teacher's academy_cross_new credit:
                # the operator can check sustained new-tile top support,
                # approach direction and signed actual lip geometry.
                solids=tuple(int(g) for g in env.carpet_prism_geom_ids)
                foot_geoms=tuple(int(g) for g in env.ids['foot_geoms'])
                c=_contact_arrays(es.data)
                carpet_pairs=jnp.stack(tuple(
                    contact_pair_mask(
                        jnp,c.geom1,c.geom2,c.dist,g,foot_geoms)
                    for g in solids),axis=1)
                contact_vertical=[]
                for g in solids:
                    foot_vertical=[]
                    for foot in foot_geoms:
                        matching=((c.geom1==g)&(c.geom2==foot))|(
                                  (c.geom1==foot)&(c.geom2==g))
                        # A real top-support face has a near-vertical
                        # normal; side contacts (even at a box corner)
                        # cannot satisfy this criterion alone.
                        vertical=jnp.max(jnp.where(
                            matching&(c.dist<=.003),
                            jnp.abs(c.frame[:,:,0,2]),0.),axis=1)
                        foot_vertical.append(vertical)
                    contact_vertical.append(jnp.stack(foot_vertical,axis=1))
                sample.update({
                    "carpet_raw_contact_pairs":carpet_pairs,
                    "carpet_contact_vertical":jnp.stack(contact_vertical,axis=1),
                    "carpet_root_cell":jnp.floor(
                        es.data.qpos[:,:2]/TILE_M).astype(jnp.int32),
                    "carpet_solid_geom_xpos":es.data.geom_xpos[:,solids,:],
                    "carpet_solid_geom_xmat":es.data.geom_xmat[:,solids,:].reshape(
                        (env.num_envs,len(solids),3,3)),
                })
                # PRE-step world-space vertex evidence for the independent
                # prism scorer, time-aligned with raw MJX contact pairs.
                corner=es.carpet_hfields.reshape((env.num_envs,TILE_COUNT,4))
                tile_z=es.data.mocap_pos[:,list(env.carpet_mocap_ids),2]
                sample["carpet_prism_corner_z"]=tile_z[:,:,None]+.5*corner
            if env.academy_stream:
                # Read-only per-lip physical measurements from the same
                # step function as training; never the policy reward alone.
                sample.update({
                    "academy_active":out.metrics['academy_active'],
                    "academy_lip_index":out.metrics['academy_lip_index'],
                    "academy_cross_new":out.metrics['academy_cross_new'],
                    "academy_finish_new":out.metrics['academy_finish_new'],
                    "academy_verdict_lip_height_m":out.metrics['academy_verdict_lip_height_m'],
                    "academy_lip_attempt_new":out.metrics['academy_lip_attempt_new'],
                    "academy_course_new":out.metrics['academy_course_new'],
                    "academy_cross_up":out.metrics['academy_cross_up'],
                    "academy_cross_down":out.metrics['academy_cross_down'],
                    "academy_clearance_new":out.metrics['academy_clearance_new'],
                    "academy_foothold_new":out.metrics['academy_foothold_new'],
                    "academy_transfer_new":out.metrics['academy_transfer_new'],
                    "academy_lip_height_m":out.metrics['academy_lip_height_m'],
                })
            return (out.state,out.obs,next_target,next_estimate,next_history),sample

        zeros=jnp.zeros((env.num_envs,),dtype=jnp.float32)
        gyro0=env._body_packets(initial.data)[2][:,2]+bias
        queue=jnp.broadcast_to(gyro0[None,:],(max(1,delay),env.num_envs))
        (last,_,_,_,_),frames=jax.lax.scan(
            step,(initial,obs,zeros,zeros,queue),(schedule,noise,phase_noise))
        last_xy,last_yaw,last_foot,last_contacts,_,_=record_state(last)
        if env.terrain_carpet:
            from .terrain_carpet_mjx import slot_indices
            cx,cy=slot_indices(jnp,initial.carpet_center[:,0],
                               initial.carpet_center[:,1])
            solids=tuple(int(g) for g in env.carpet_prism_geom_ids)
            return dict(
                **frames,
                # Actual live collision surfaces, NOT inactive heightfields.
                initial_carpet_solid_geom_xpos=initial.data.geom_xpos[:,solids,:],
                initial_carpet_solid_geom_xmat=initial.data.geom_xmat[
                    :,solids,:].reshape((env.num_envs,len(solids),3,3)),
                initial_carpet_solid_half_sizes=jnp.asarray(
                    env.mj_model.geom_size[list(solids),:3]),
                initial_carpet_cells=jnp.stack((cx,cy),axis=-1),
                initial_carpet_source_hfields=initial.carpet_hfields,
                initial_foot_radii_m=jnp.asarray(
                    env.mj_model.geom_size[list(env.ids['foot_geoms']),0]),
                initial_root_quat=initial.data.qpos[:,3:7],
                last_position_xy=last_xy,
                last_heading_rad=last_yaw,last_foot_xyz=last_foot,
                last_floor_contact=last_contacts,
                last_servo_torque_nm=last.data.actuator_force[:,:ACTION_DIM],
                last_servo_joint_rate_rad_s=last.data.qvel[:,env.act_qvel],
                last_spring_joint_qpos_rad=last.data.qpos[:,env.spring_qpos],
                spring_reference_rad=env.spring_reference,
                spring_stiffness_nm_rad=env.spring_stiffness,
                servo_peak_limit_nm=env.servo_actuator_torque_limit_nm)
        return dict(**frames,last_position_xy=last_xy,
                    last_heading_rad=last_yaw,last_foot_xyz=last_foot,
                    last_floor_contact=last_contacts,
                    last_servo_torque_nm=last.data.actuator_force[:,:ACTION_DIM],
                    last_servo_joint_rate_rad_s=last.data.qvel[:,env.act_qvel],
                    last_spring_joint_qpos_rad=last.data.qpos[:,env.spring_qpos],
                    spring_reference_rad=env.spring_reference,
                    spring_stiffness_nm_rad=env.spring_stiffness,
                    servo_peak_limit_nm=env.servo_actuator_torque_limit_nm)


    def evaluate_matrix(params, curriculum_params, obs_mean, obs_std,
                        world_commands, target_mask, eval_key, horizon,
                        program_codes=None, snapshot_frame=None, mechanical_trace=False,
                        lab_residuals=None, lab_reset_groups=None, lab_lifts=None, lab_trace=False,
                        lab_birth_keys=None, lab_capture_frames=None, *, course=None, adapter=None):
        """Read-only heterogeneous 2048-world physical capability screen.

        One shared REAL eight-prism MJX batch / frozen actor. Each world
        receives its own fixed velocity/yaw command and exact terrain fixture
        from the exam-only environment constructor. All returns are [world]
        scalars; no [time,world,contacts] arrays leave the GPU. First-life
        measurement excludes automatic-reset contamination. The physical
        stair verifier never reads Academy reward, crossing or success flags.

        Optional snapshot_frame captures early first-life gates from the
        VERY SAME JAX rollout as the full horizon, avoiding unjustified
        equality assumptions between separately compiled physics programs.
        It affects frozen diagnostics only, never actor, PPO or curriculum.
        """
        from .terrain_carpet_mjx import (
            TILE_M, TILE_COUNT, TILE_SIZE_Z_M, supported_tile_foot_pairs)
        if snapshot_frame is not None and (
                type(snapshot_frame) is not int or
                not 0 < snapshot_frame < horizon):
            raise ValueError("Snapshot must be a frame strictly inside horizon")
        if mechanical_trace and (snapshot_frame is not None or env.num_envs>128 or horizon>350):
            raise ValueError('Bounded mechanical trace only')
        lab=lab_residuals is not None
        if lab:
            if snapshot_frame is not None or lab_residuals.shape!=(env.num_envs,9,ACTION_DIM) or lab_reset_groups is None or lab_reset_groups.shape!=(env.num_envs,) or lab_lifts is None or lab_lifts.shape!=(env.num_envs,):
                raise ValueError('Invalid registered movement search inputs')
        elif lab_trace or lab_reset_groups is not None or lab_lifts is not None or lab_birth_keys is not None or lab_capture_frames is not None:
            raise ValueError('Incomplete movement search inputs')
        if lab_birth_keys is not None and lab_birth_keys.shape!=(env.num_envs,2):
            raise ValueError('Invalid per-world birth keys')
        if lab_capture_frames is not None and (mechanical_trace or env.num_envs>128 or lab_capture_frames.shape!=(env.num_envs,)):
            raise ValueError('Full-state capture requires bounded non-traced lab evaluation')
        if lab_trace and not mechanical_trace:
            raise ValueError('Movement trace requires bounded mechanical trace')
        commands=jnp.asarray(world_commands,dtype=jnp.float32)
        if commands.shape!=(env.num_envs,3):
            raise ValueError("matrix commands require [worlds,3]")
        target_mask=jnp.asarray(target_mask,dtype=jnp.bool_)
        if target_mask.shape!=(env.num_envs,):
            raise ValueError("matrix target mask requires [worlds]")
        if env.exam_fixture_steps is None:
            raise ValueError("matrix evaluator requires an exact physical fixture")
        programs=(jnp.zeros((env.num_envs,),dtype=jnp.int32)
                  if program_codes is None else
                  jnp.asarray(program_codes,dtype=jnp.int32))
        if programs.shape!=(env.num_envs,):
            raise ValueError("exam programs require [worlds]")
        a_end=horizon//3
        b_end=(2*horizon)//3
        tail_start=max(0,horizon-100)  # Last 2s, only on-device sums
        recovery_gravity_limit=jnp.cos(jnp.deg2rad(20.))
        keys=jax.random.split(eval_key,env.num_envs)
        trail=getattr(env,"trail",None) if course is None else course
        if adapter is not None:
            from . import gen3
            if course is None or lab or mechanical_trace or snapshot_frame is not None:
                raise ValueError("Gen3 requires an independent trail rollout")
        if trail is not None:
            keys=jax.vmap(lambda group:jax.random.fold_in(eval_key,group))(trail["group"])
        if lab:
            keys=jax.vmap(lambda group:jax.random.fold_in(eval_key,group))(lab_reset_groups) if lab_birth_keys is None else lab_birth_keys
        es0=env._reset_with_keys(keys,curriculum_params,course=course)
        initial_xy=es0.data.qpos[:,:2]
        # Long approaches may target the second seam. Keep the legacy first
        # seam for every other examiner and use the same contact test.
        walk_edge=(course["walk_edge"] if course is not None and "walk_edge" in course
                   else jnp.full((env.num_envs,),TILE_M))
        measured_birth_vx=es0.data.qvel[:,0]
        # Independently check the actual eight-mesh topology's two tile
        # *source* surfaces AT the exact shared boundary before evaluation.
        hv=es0.carpet_hfields.reshape((env.num_envs,TILE_COUNT,4))
        z=es0.data.mocap_pos[:,jnp.asarray(env.carpet_mocap_ids),2]
        edge_old=z[:,0]+.5*TILE_SIZE_Z_M*(hv[:,0,1]+hv[:,0,3])
        edge_new=z[:,1]+.5*TILE_SIZE_Z_M*(hv[:,1,0]+hv[:,1,2])
        measured_lip=edge_new-edge_old
        grade_dx=(hv[:,0,1]-hv[:,0,0])*TILE_SIZE_Z_M/TILE_M
        measured_grade=jnp.rad2deg(jnp.arctan(grade_dx))

        n=env.num_envs
        zero=jnp.zeros((n,),jnp.float32)
        false=jnp.zeros((n,),jnp.bool_)
        zero_i=jnp.zeros((n,),jnp.int32)
        zeros_feet=jnp.zeros((n,2),jnp.int32)
        false_feet=jnp.zeros((n,2),jnp.bool_)
        # [2,3] are the two real mesh geometries of target cell [1,0].
        target_geoms=tuple(env.carpet_prism_geom_ids[2:4])
        foot_geoms=tuple(int(i) for i in env.ids['foot_geoms'])
        foot_radii=jnp.asarray(env.mj_model.geom_size[list(foot_geoms),0])
        cmd_idx=(BASE_OBS_FIELDS.index('cmd_vx'),
                 BASE_OBS_FIELDS.index('cmd_vy'),
                 BASE_OBS_FIELDS.index('cmd_yaw'))

        def frame_step(i,carry):
            if adapter is not None:
                carry,memory,angle=carry
            (es,live,fall_frame,lead_seen,foot_streak,feet_seen,
             stable_streak,complete,best_progress,valid_frames,
             speed_error,yaw_error,support_sum,gravity_sum,
             lateral_sum,still_motion,traverse_streak,traversed,
             goal_line,goal_line_both,goal_window_both,
             goal_window_heading,goal_window_safe,goal_window_all,
             x_window_any,x_window_both,first_both_frame,first_both_x,
             open_streak,lane_streak,open_cross,lane_cross,
             motion_sum,abs_yaw_sum,bad_sum,min_gravity,
             slip_sum,energy_sum,tail_motion,tail_yaw,tail_frames,
             quiet_streak,quiet_max,transition_a,transition_b,
             transition_c,near_streak,near_pass,relaxed_streak,relaxed_pass,max_goal_streak,walk)=carry
            # Each world can run its own signed forward / stop / reverse
            # command without a separate GPU compile or long trace.
            cmd_now=jnp.where(
                (programs==1)[:,None],
                jnp.stack((
                    jnp.where(i<a_end,commands[:,0],
                              jnp.where(i<b_end,0.,-.8*commands[:,0])),
                    jnp.zeros((n,)),jnp.zeros((n,))),axis=1),
                commands)
            if course is not None:
                middle=(i>=a_end) & (i<b_end)
                cmd_now=jnp.where(middle,course["middle"],
                                  jnp.where(i>=b_end,course["final"],commands))
                desired_heading=CONTROL_DT*(
                    jnp.clip(i+1-a_end,0,b_end-a_end)*course["middle"][:,2] +
                    jnp.maximum(i+1-b_end,0)*course["final"][:,2])
            # Maintain *different* operator instructions in the same
            # JAX program; bypass random command resampling without
            # changing the actual deployable observation format.
            # Preserve the source actor's optional velocity-I control:
            # operator commands stay fixed, while the actor sees the
            # effective I-corrected demand from the previous MJX step.
            if env.velocity_i_multiplier>1.:
                change=jnp.any(jnp.abs(
                    es.raw_velocity_command-cmd_now[:,:2])>.005,axis=1)
                xy_policy=jnp.where(
                    change[:,None],cmd_now[:,:2],
                    es.task[:,[T.vx,T.vy]])
            else:
                xy_policy=cmd_now[:,:2]
            task=(es.task.at[:,T.vx].set(xy_policy[:,0])
                         .at[:,T.vy].set(xy_policy[:,1])
                         .at[:,T.yaw].set(cmd_now[:,2]))
            hist=(es.hist.at[:,-1,cmd_idx[0]].set(xy_policy[:,0])
                         .at[:,-1,cmd_idx[1]].set(xy_policy[:,1])
                         .at[:,-1,cmd_idx[2]].set(cmd_now[:,2]))
            if lab:
                task=task.at[:,T.step_height].set(lab_lifts)
                hist=hist.at[:,-1,BASE_OBS_FIELDS.index('cmd_step_height')].set(lab_lifts)
            current=es._replace(
                task=task,hist=hist,
                cmd_target=es.cmd_target.at[:,:3].set(cmd_now),
                cmd_ramp_from=es.cmd_ramp_from.at[:,:3].set(cmd_now),
                cmd_ramp_frac=jnp.ones_like(es.cmd_ramp_frac),
                cmd_ramp_speed=jnp.zeros_like(es.cmd_ramp_speed),
                cmd_hold_left=jnp.full_like(es.cmd_hold_left,1000000000),
                raw_velocity_command=cmd_now[:,:2])
            ob=hist.reshape((n,obs_dim))
            if adapter is not None:
                ob=gen3.compass(ob,angle,jnp.any(adapter!=0))
            normalized=normalize_obs(ob,obs_mean,obs_std,obs_norm_mask)
            if adapter is not None:
                action,memory=gen3.actor(params,normalized,memory,adapter)
                action=jnp.clip(action,-1.,1.)
            else:
                action=jnp.clip(mlp(params['pi'],normalized),-1.,1.)
            if lab:
                from .movement_search import residual_at
                action=jnp.clip(action+residual_at(jnp,lab_residuals,i),-1.,1.)
            if trail is not None:
                from .trails import force
                out=env.step_jit(current,action,curriculum_params,force(jnp,trail,i,live))
            else:
                out=env.step(current,action,curriculum_params)
            m=out.metrics
            healthy=live & (m['episode_fell']<.5) & (m['episode_done']<.5)
            first_fall=(live & (m['episode_fell']>.5) & (fall_frame<0))
            fall_frame=jnp.where(first_fall,i+1,fall_frame)
            xy=m['physical_position_xy_after_step']
            progress=xy[:,0]-initial_xy[:,0]
            best_progress=jnp.maximum(best_progress,
                jnp.where(live,progress,0.))
            # Read *actual physical prism-foot contact pairs* from the
            # post-integration state. Ignore out.state for terminal
            # worlds (it is then an already reset new robot).
            data=out.state.data
            c=_contact_arrays(data)
            feet=data.geom_xpos[:,jnp.asarray(foot_geoms),:]
            bottom=feet[:,:,2]-foot_radii[None,:]
            top=env._carpet_real_top_height(
                data,feet,out.state.carpet_hfields,out.state.relief)
            top_feet=jnp.any(jnp.stack(tuple(
                supported_tile_foot_pairs(
                    jnp,c.geom1,c.geom2,c.dist,c.frame,g,
                    foot_geoms,bottom,top)
                for g in target_geoms),axis=1),axis=1)
            in_target=((feet[:,:,0]>=TILE_M) &
                       (feet[:,:,0] < 2.*TILE_M) &
                       (feet[:,:,1]>=0.) & (feet[:,:,1]<TILE_M))
            valid_feet=top_feet & in_target & healthy[:,None]
            if course is not None:
                # Recycled tile IDs change with lateral travel. Check physical
                # support on any prism over the first plateau in world X.
                grounded=jnp.any(jnp.stack(tuple(
                    supported_tile_foot_pairs(jnp,c.geom1,c.geom2,c.dist,c.frame,
                        g,foot_geoms,bottom,top) for g in env.carpet_prism_geom_ids)),axis=0)
                from .edges import project
                grid_x=project(jnp,feet,out.state.relief)[:,:,0]
                valid_feet=grounded & (grid_x>=walk_edge[:,None]) & (
                    grid_x<walk_edge[:,None]+TILE_M) & healthy[:,None]
            lead_seen=lead_seen | (target_mask & jnp.any(
                valid_feet,axis=1))
            foot_streak=jnp.where(valid_feet,foot_streak+1,0)
            feet_seen=feet_seen | (
                (foot_streak>=5) & target_mask[:,None])
            # Two feet must EACH be independently confirmed; no requirement
            # that a tippy-tap biped ever achieves simultaneous double stance.
            aligned=jnp.abs(jnp.arctan2(
                jnp.sin(m['physical_heading_rad_after_step']),
                jnp.cos(m['physical_heading_rad_after_step'])))<=.35
            y_near=jnp.abs(xy[:,1]-.5*TILE_M)<=.12
            beyond=xy[:,0]>=(TILE_M+.60)
            near_goal=(jnp.abs(xy[:,0]-(TILE_M+.60))<=.07)&y_near
            upright=(m['gravity_z']>=.80)
            clean_contact=(m['bad_contact']<.5)
            supported=(m['support']>=.5)
            low_slip=(m['exam_stance_slip_proxy']<=.08)
            feet_ready=healthy & target_mask & jnp.all(feet_seen,axis=1)
            # Secondary diagnostic only. Keep strict mission logic independent.
            counts,turned,age,start_x,support_count,passed=walk
            counts=counts+valid_feet.astype(jnp.int32)
            turned=turned | (healthy & (jnp.cos(m['physical_heading_rad_after_step'])<=0))
            in_lane=True if course is not None else (jnp.abs(xy[:,1]-.5*TILE_M)<=.35)
            from .edges import past
            eligible=(healthy & target_mask & jnp.all(counts>=2,axis=1) &
                      (past(jnp,xy,walk_edge,out.state.relief)>=.45) & in_lane &
                      (m['gravity_z']>=.85) & clean_contact)
            # Non-overlapping 51-sample windows bound memory on the broad panel.
            start_x=jnp.where(age==0,xy[:,0],start_x)
            support_count=jnp.where(age==0,0,support_count)+supported.astype(jnp.int32)
            passed=passed | (eligible & (age==50) & (xy[:,0]-start_x>=.075) & (support_count>=21))
            age=jnp.where(eligible & (age<50),age+1,0)
            walk=(counts,turned,age,start_x,support_count,passed)
            # Is failure caused by a late trailing foot or by leaving
            # the lane? Keep x-only and x+y evidence independent.
            x_in_window=jnp.abs(xy[:,0]-(TILE_M+.60))<=.07
            x_window_any=x_window_any | (healthy & target_mask & x_in_window)
            x_window_both=x_window_both | (feet_ready & x_in_window)
            first_both_new=feet_ready & (first_both_frame<0)
            first_both_frame=jnp.where(first_both_new,i+1,first_both_frame)
            first_both_x=jnp.where(first_both_new,xy[:,0],first_both_x)
            # Nested post-line 5-frame gates: genuine physical crossing,
            # lateral discipline, then heading. Only the last one is
            # the previously published controlled-traversal definition.
            open_ok=feet_ready & beyond & upright & clean_contact
            lane_ok=open_ok & y_near
            open_streak=jnp.where(open_ok,open_streak+1,0)
            lane_streak=jnp.where(lane_ok,lane_streak+1,0)
            open_cross=open_cross | (open_streak>=5)
            lane_cross=lane_cross | (lane_streak>=5)
            # Ordered same-frame gates; an ongoing gait need not stop
            # within the narrow strict destination window.
            goal_line=goal_line | (healthy & target_mask & beyond)
            goal_line_both=goal_line_both | (feet_ready & beyond)
            window=feet_ready & near_goal
            goal_window_both=goal_window_both | window
            headed=window & aligned
            goal_window_heading=goal_window_heading | headed
            safe_without_slip=headed & upright & supported & clean_contact
            goal_window_safe=goal_window_safe | safe_without_slip
            qualified=safe_without_slip & low_slip
            goal_window_all=goal_window_all | qualified
            stable_streak=jnp.where(qualified,stable_streak+1,0)
            complete=complete | (stable_streak>=5)
            if snapshot_frame is not None or lab:
                # Diagnostic nursery-like gate, using real exam contacts.
                # Keep official traversal and completion predicates intact.
                near_ok=(feet_ready & (xy[:,0]>=TILE_M+.10) &
                         (xy[:,0]<2*TILE_M) & (jnp.abs(xy[:,1]-.5*TILE_M)<=.25) &
                         (jnp.abs(jnp.arctan2(jnp.sin(m['physical_heading_rad_after_step']),
                            jnp.cos(m['physical_heading_rad_after_step'])))<=.55) &
                         upright & supported & clean_contact & jnp.any(valid_feet,axis=1))
                near_streak=jnp.where(near_ok,near_streak+1,0)
                near_pass=near_pass | (near_streak>=5)
                relaxed_streak=jnp.where(safe_without_slip,relaxed_streak+1,0)
                relaxed_pass=relaxed_pass | (relaxed_streak>=5)
                max_goal_streak=jnp.maximum(max_goal_streak,stable_streak)
            # Traversal: genuine sustained top contact on EACH foot,
            # followed by 5 frames beyond +60cm, upright and aligned.
            # Dynamic stance slip is allowed; this is not a stop test.
            traverse_ok=feet_ready & beyond & y_near & aligned & (
                upright & clean_contact)
            traverse_streak=jnp.where(traverse_ok,traverse_streak+1,0)
            traversed=traversed | (traverse_streak>=5)
            live_next=live & ~(out.done>.5)
            valid_frames=valid_frames+live.astype(jnp.int32)
            w=live.astype(jnp.float32)
            speed_error=speed_error+w*jnp.abs(m['vx']-cmd_now[:,0])
            yaw_error=yaw_error+w*jnp.abs(m['yaw_rate']-cmd_now[:,2])
            support_sum=support_sum+w*m['support']
            gravity_sum=gravity_sum+w*m['gravity_z']
            lateral_sum=lateral_sum+w*jnp.abs(
                m['vy']-cmd_now[:,1])
            still_motion=still_motion+w*jnp.abs(m['vx'])
            # Compact first-life resilience, grace and energy evidence.
            # Never accumulate the internally auto-reset second life.
            body_speed=jnp.hypot(m['vx'],m['vy'])
            abs_yaw=jnp.abs(m['yaw_rate'])
            motion_sum=motion_sum+w*body_speed
            abs_yaw_sum=abs_yaw_sum+w*abs_yaw
            bad_sum=bad_sum+w*(m['bad_contact']>.5).astype(jnp.float32)
            min_gravity=jnp.minimum(
                min_gravity,jnp.where(live,m['gravity_z'],1.))
            slip_sum=slip_sum+w*m['exam_stance_slip_proxy']
            energy_sum=energy_sum+w*jnp.maximum(
                m['servo_shaft_drive_power_w'],0.)*CONTROL_DT
            last_w=w*(i>=tail_start)
            tail_motion=tail_motion+last_w*body_speed
            tail_yaw=tail_yaw+last_w*abs_yaw
            tail_frames=tail_frames+last_w
            settled=(healthy&(body_speed<=.10)&(abs_yaw<=.15)&
                     (m['gravity_z']>=recovery_gravity_limit)&
                     (m['support']>=.5)&(m['bad_contact']<.5))
            quiet_streak=jnp.where(settled,quiet_streak+1,0)
            quiet_max=jnp.maximum(quiet_max,quiet_streak)
            transition_a=transition_a+w*jnp.where(
                i<a_end,m['vx'],0.)
            transition_b=transition_b+w*jnp.where(
                (i>=a_end)&(i<b_end),body_speed,0.)
            transition_c=transition_c+w*jnp.where(
                i>=b_end,m['vx'],0.)
            next_carry=(out.state,live_next,fall_frame,lead_seen,
                    foot_streak,feet_seen,stable_streak,complete,
                    best_progress,valid_frames,speed_error,yaw_error,
                    support_sum,gravity_sum,lateral_sum,still_motion,
                    traverse_streak,traversed,goal_line,goal_line_both,
                    goal_window_both,goal_window_heading,
                    goal_window_safe,goal_window_all,
                    x_window_any,x_window_both,first_both_frame,first_both_x,
                    open_streak,lane_streak,open_cross,lane_cross,
                    motion_sum,abs_yaw_sum,bad_sum,min_gravity,
                    slip_sum,energy_sum,tail_motion,tail_yaw,tail_frames,
                    quiet_streak,quiet_max,transition_a,transition_b,
                    transition_c,near_streak,near_pass,relaxed_streak,relaxed_pass,max_goal_streak,walk)
            if adapter is not None:
                error=m["physical_heading_rad_after_step"]-desired_heading
                angle=gen3.integrate(angle,ob,out.bootstrap_obs,out.done)
                audit={}
                if "viewer_start" in course:
                    audit=dict(raw=hist.reshape((n,obs_dim)),motor=action,root=current.data.qpos[:,:3],
                               slope=m["gravity_z"],bad=m["bad_contact"],support=m["support"])
                return (next_carry,memory,angle),dict(live=live,**audit,
                    pose=jnp.stack([xy[:,0],xy[:,1],m["physical_heading_rad_after_step"],
                        desired_heading,angle,valid_feet[:,0],valid_feet[:,1]],axis=1),
                    heading_error=jnp.abs(jnp.arctan2(jnp.sin(error),jnp.cos(error))),
                    yaw_rate=m["yaw_rate"])
            if lab_capture_frames is not None: return next_carry,current
            if not mechanical_trace: return next_carry
            # Record the actual post-integration state only on healthy
            # first-life frames. Terminal out.state is already a reset.
            # Requests and delayed sensor inputs describe the preceding
            # decision, forces and positions the resulting control frame.
            tf=HISTORY_LEN-1-env.tof_delay_frames
            raw=current.sensor_state.samples
            limit=jnp.broadcast_to(env.servo_actuator_torque_limit_nm,(n,ACTION_DIM))
            tr=dict(valid=healthy,live_before=live,fall=first_fall,
                root_xyz=data.qpos[:,:3],root_quat=data.qpos[:,3:7],
                foot_xyz=feet,foot_bottom_m=bottom,foot_surface_m=top,
                target_contact=valid_feet,root_vx=m['vx'],gravity_z=m['gravity_z'],
                support_proxy=m['support'],bad_contact=m['bad_contact'],
                joint_rad=data.qpos[:,env.act_qpos],joint_rate=data.qvel[:,env.act_qvel],
                shin_rad=data.qpos[:,env.shin_qpos],requested_rad=action*env.target_span+env.home_target,
                delivered_rad=data.ctrl[:,:ACTION_DIM],torque_nm=data.actuator_force[:,:ACTION_DIM],
                torque_limit_nm=limit,passive_joint_nm=data.qfrc_passive[:,env.act_qvel],
                knee_strut_length_m=data.ten_length[:,env.knee_strut_ids],
                knee_strut_force_n=jnp.maximum(0.,env.knee_strut_rest_m-data.ten_length[:,env.knee_strut_ids])*env.knee_strut_k,
                tof_range_m=raw.terrain_ranges_m[:,tf,:],tof_valid=raw.terrain_valid[:,tf,:])
            if lab_trace:
                tr.update(actor_obs=ob,actor_action=action,pre_qpos=current.data.qpos,
                    pre_qvel=current.data.qvel,post_qpos=data.qpos,post_qvel=data.qvel,
                    heading_rad=m['physical_heading_rad_after_step'],
                    actual_wrench=data.xfrc_applied[:,env.torso_id,:])
            return next_carry,tr

        beginning=(
            es0,jnp.ones((n,),dtype=jnp.bool_),
            jnp.full((n,),-1,jnp.int32),false,zeros_feet,false_feet,
            zero_i,false,zero,zero_i,zero,zero,zero,zero,zero,zero,
            zero_i,false,false,false,false,false,false,false,
            false,false,jnp.full((n,),-1,jnp.int32),zero,
            zero_i,zero_i,false,false,
            zero,zero,zero,jnp.ones((n,),jnp.float32),
            zero,zero,zero,zero,zero,zero_i,zero_i,
            zero,zero,zero,zero_i,false,zero_i,false,zero_i,
            (zeros_feet,false,zero_i,zero,zero_i,false))
        snapshot=None
        trace=None
        captured=None
        if adapter is not None:
            hidden=jnp.zeros((n,gen3.WIDTH),jnp.float32)
            (finished,_,_),samples=jax.lax.scan(
                lambda c,i:frame_step(i,c),(beginning,hidden,zero),jnp.arange(horizon))
        elif lab_capture_frames is not None:
            def capture_step(i,carry):
                old,bank,valid=carry
                new,current=frame_step(i,old)
                take=(i==lab_capture_frames)
                def choose(a,b):
                    if hasattr(a,'shape') and a.ndim and a.shape[0]==n:
                        return jnp.where(take.reshape((n,)+(1,)*(a.ndim-1)),b,a)
                    return a
                bank=jax.tree_util.tree_map(choose,bank,current)
                return new,bank,valid | (take & old[1])
            finished,captured,captured_live=jax.lax.fori_loop(0,horizon,capture_step,(beginning,es0,false))
        elif mechanical_trace:
            finished,trace=jax.lax.scan(lambda c,i:frame_step(i,c),beginning,jnp.arange(horizon))
        elif snapshot_frame is not None:
            # One physical trajectory, two observation windows. The first
            # segment's exact live/foot/contact state feeds the second one.
            # No extra reset, no replay and no second compiled horizon.
            snapshot=jax.lax.fori_loop(
                0,snapshot_frame,frame_step,beginning)
            finished=jax.lax.fori_loop(
                snapshot_frame,horizon,frame_step,snapshot)
        else:
            finished=jax.lax.fori_loop(0,horizon,frame_step,beginning)
        (_,live,fall,lead,streak,seen,arrival,complete,progress,
         frames,speed_err,yaw_err,support,gravity,lateral,still,
         traverse_streak,traversed,goal_line,goal_line_both,
         goal_window_both,goal_window_heading,
         goal_window_safe,goal_window_all,x_window_any,x_window_both,
         first_both_frame,first_both_x,open_streak,lane_streak,
         open_cross,lane_cross,
         motion_sum,abs_yaw_sum,bad_sum,min_gravity,
         slip_sum,energy_sum,tail_motion,tail_yaw,tail_frames,
         quiet_streak,quiet_max,transition_a,transition_b,
         transition_c,near_streak,near_pass,relaxed_streak,relaxed_pass,max_goal_streak,walk)=finished
        denom=jnp.maximum(frames,1).astype(jnp.float32)
        result=dict(
            actual_lip_m=measured_lip,actual_grade_deg=measured_grade,
            fall_frame=fall,first_life_frames=frames,
            walkaway_supported=live & ~walk[1] & walk[5],
            survived=live,lead_foot_top=lead,
            foot0_top_five=seen[:,0],foot1_top_five=seen[:,1],
            both_feet_top_five=jnp.all(seen,axis=1),
            completed_destination=complete,
            traversed_5frame=traversed,
            goal_line_crossed=goal_line,
            goal_line_after_both=goal_line_both,
            goal_window_after_both=goal_window_both,
            goal_window_aligned=goal_window_heading,
            goal_window_safe_except_slip=goal_window_safe,
            goal_window_all_gates=goal_window_all,
            goal_x_window_seen=x_window_any,
            goal_x_window_after_both=x_window_both,
            first_both_foot_frame=first_both_frame,
            first_both_foot_body_x_m=first_both_x,
            traversed_upright_5frame=open_cross,
            traversed_in_lane_5frame=lane_cross,
            best_forward_progress_m=progress,
            speed_mae_mps=speed_err/denom,
            lateral_mae_mps=lateral/denom,
            yaw_mae_rad_s=yaw_err/denom,
            mean_support=support/denom,
            mean_gravity_z=gravity/denom,
            still_motion_mps=still/denom,
            mean_horizontal_speed_mps=motion_sum/denom,
            mean_abs_yaw_rate_rad_s=abs_yaw_sum/denom,
            bad_contact_fraction=bad_sum/denom,
            minimum_gravity_z=min_gravity,
            mean_stance_slip_proxy=slip_sum/denom,
            positive_servo_shaft_work_j=energy_sum,
            final2s_horizontal_speed_mps=tail_motion/jnp.maximum(tail_frames,1.),
            final2s_abs_yaw_rate_rad_s=tail_yaw/jnp.maximum(tail_frames,1.),
            longest_stable_streak_frames=quiet_max,
            initial_world_x_velocity_mps=measured_birth_vx,
            transition_initial_vx_mps=transition_a/max(a_end,1),
            transition_stop_speed_mps=transition_b/max(b_end-a_end,1),
            transition_final_vx_mps=transition_c/max(horizon-b_end,1),
        )
        if snapshot is not None:
            # Exact carry positions from frame_step. These event facts
            # remain monotonic by construction WITHIN the same first life.
            result.update(
                snapshot_lead_foot_top=snapshot[3],
                snapshot_both_feet_top_five=jnp.all(snapshot[5],axis=1),
                snapshot_traversed_5frame=snapshot[17],
                snapshot_survived=snapshot[1],
                near_traversed_5frame=near_pass,
                destination_without_slip_5frame=relaxed_pass,
                max_destination_streak_frames=max_goal_streak,
                snapshot_near_traversed_5frame=snapshot[-4],
                snapshot_destination_without_slip_5frame=snapshot[-2],
                snapshot_max_destination_streak_frames=snapshot[-1],
                snapshot_completed_destination=snapshot[7])
        if captured is not None:
            result['captured_state']=captured
            result['captured_live']=captured_live
        if trail is not None:
            if adapter is not None:
                if "viewer_start" in course:
                    result["audit"]=dict(qpos=es0.data.qpos,qvel=es0.data.qvel,
                        phase=es0.phase,hz=es0.task[:,T.phase_rate],
                        **{k:samples.pop(k) for k in ("raw","motor","root","slope","bad","support")})
                result["pose"]=samples.pop("pose")
                result["heading_mae"]=jnp.where(samples["live"],samples.pop("heading_error"),0.).sum(0)/denom
                # A straight walk can have small average heading error on a
                # shallow bend. Require a measured response to each turn.
                yaw=samples.pop("yaw_rate")
                result["turn_response"]=jnp.mean(yaw[a_end:b_end],axis=0)*jnp.sign(course["middle"][:,2])
                result["return_response"]=jnp.mean(yaw[b_end:],axis=0)*jnp.sign(course["final"][:,2])

            end=finished[0].data.qpos
            result.update(trail_x=jnp.where(live,end[:,0],0.),trail_y=jnp.where(live,end[:,1]-.5,0.),
                          trail_turn=walk[1],trail_grade_y=jnp.rad2deg(jnp.arctan(
                              (hv[:,0,2]-hv[:,0,0])*TILE_SIZE_Z_M/TILE_M)))
        if lab: result['lab_near_traversal']=near_pass
        if mechanical_trace: result['mechanical_trace']=trace
        return result

    evaluate_matrix=jax.jit(
        evaluate_matrix,static_argnums=(7,),
        static_argnames=("snapshot_frame","mechanical_trace","lab_trace"))

    # Trace length, heading gain and sensor-delay queue have fixed JAX
    # specializations. Bias/noise are dynamic data and cannot stale-cache.
    evaluate_trace = jax.jit(evaluate_trace, static_argnums=(5,6,11,12,13))

    return {
        'make_initial_state': make_initial_state,
        'fresh_weights': fresh_weights,
        'train_update': train_update,
        # Only the opt-in full-GPU diagnostic compiles this entry point.
        # Exact actor/action/physics/sensors/telemetry and bootstrap
        # from the training rollout; no policy-gradient epochs.
        'benchmark_rollout': jax.jit(rollout_once),
        'evaluate_summary': evaluate_summary,
        'evaluate_trace': evaluate_trace,
        'evaluate_matrix': evaluate_matrix,
        'obs_dim': obs_dim,
    }


# JAX runtime configuration and performance counters for PPO and exam callers.
import os

from .contracts import VERSION

LOG_PREFIX = f'[emu_{VERSION}]'

class PerfBook:
    """Low-overhead wall-clock accounting for trainer performance.

    Timing is deliberately explicit and coarse.  The purpose is to identify
    whether wall time is being spent in compiled training, host-side curriculum
    bookkeeping, held-out evaluation, checkpoint device->host transfer, or disk
    I/O before attempting more invasive JAX changes.
    """
    def __init__(self, enabled: bool = False, known_names: tuple[str, ...] = ()):
        self.enabled = bool(enabled)
        self.total: dict[str, float] = {}
        self.count: dict[str, int] = {}
        self.last: dict[str, float] = {}
        self.register(*known_names)

    def register(self, *names: str) -> None:
        """Declare timer names without pretending they have fired.

        Metrics CSV has a strict schema, so event-driven timers (checkpoint,
        evaluation, cloud, log I/O) must exist as zero-valued columns from the
        first row instead of appearing only after their first event.
        """
        if not self.enabled:
            return
        for name in names:
            self.total.setdefault(str(name), 0.0)
            self.count.setdefault(str(name), 0)
            self.last.setdefault(str(name), 0.0)

    def add(self, name: str, seconds: float) -> float:
        x = float(seconds)
        if self.enabled:
            self.total[name] = self.total.get(name, 0.0) + x
            self.count[name] = self.count.get(name, 0) + 1
            self.last[name] = x
        return x

    def row(self, prefix: str = 'perf_') -> dict[str, float]:
        if not self.enabled:
            return {}
        out: dict[str, float] = {}
        for name, total in sorted(self.total.items()):
            n = max(1, self.count.get(name, 0))
            out[f'{prefix}{name}_total_s'] = float(total)
            out[f'{prefix}{name}_mean_s'] = float(total / n)
            out[f'{prefix}{name}_last_s'] = float(self.last.get(name, 0.0))
            out[f'{prefix}{name}_count'] = float(self.count.get(name, 0))
        return out


def configure_jax(device: str) -> None:
    if device == 'cpu':
        os.environ['JAX_PLATFORM_NAME'] = 'cpu'
    elif device in ('cuda', 'gpu'):
        os.environ['JAX_PLATFORM_NAME'] = 'gpu'
    # device=auto: don't set anything here -- but that does NOT mean
    # JAX_PLATFORM_NAME is unset. It may already be set in the calling
    # shell/environment for reasons unrelated to this process's own
    # --device flag, so the check below looks at the actual environment
    # state, not just what this function itself just set, and acts on it
    # regardless of how it got there.
    if os.environ.get('JAX_PLATFORM_NAME', '').lower() == 'gpu':
        # Forcing JAX_PLATFORM_NAME=gpu when no CUDA jaxlib is installed makes
        # jax.default_backend() raise a hard RuntimeError on first use instead
        # of gracefully falling back to cpu the way it does when nothing
        # forces a platform. And there's no recovering after the fact: jax
        # reads/caches the platform preference at *import* time, so popping
        # the env var or calling jax.clear_backends() after `import jax` has
        # already run doesn't help. So: remove the forcing *before* the
        # probe import, not after.
        forced = os.environ.pop('JAX_PLATFORM_NAME')
        import jax as _probe_jax
        real_backend = _probe_jax.default_backend()
        if real_backend == 'gpu':
            os.environ['JAX_PLATFORM_NAME'] = forced
        else:
            print(f"{LOG_PREFIX} GPU was requested (device={device!r}, or via an externally-set "
                  f"JAX_PLATFORM_NAME) but no CUDA-enabled jaxlib is installed (jax resolves to "
                  f"{real_backend!r} on its own) — continuing without forcing gpu, so it falls "
                  f"back to cpu instead of crashing. --allow-cpu-mjx still gates whether that's allowed.")


def require_backend(allow_cpu_mjx: bool) -> None:
    import jax
    backend = jax.default_backend()
    if backend != 'gpu' and not allow_cpu_mjx:
        raise SystemExit(f'{LOG_PREFIX} JAX backend is {backend!r}, not gpu. Refusing real MJX training. Use --allow-cpu-mjx only for smoke/debug.')
