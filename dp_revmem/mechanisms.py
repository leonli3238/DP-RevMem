"""两版记忆发布的纯标准库机制。

固定公开候选集 {0, ..., K-1}。私有 episode 为完整对 (a, b)，邻接关系是整段
episode 替换。每个机制给出两版可发布输出 (U, V) 的联合通道。

``pmf`` 给出理论分布，``begin``/``finish`` 对随机响应的赔率向下取整采样。
第一版在看不到 b 的前提下发布。
``read_dp`` 的通道只代表每一版各指定一次读取的边缘；其余读取仍计入预算。

研究范围将隐私预算限制在 ``[0, 20]``，避免 ``exp(ε)`` 溢出或命中率舍入成 1
后把未命中质量写成 0，从而泄露真值并破坏纯 DP。
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import lru_cache
from types import MappingProxyType
from typing import Any

# 研究复现的合理范围：K^2 条路径可穷举，reads 只影响预算分摊。
K_MIN = 2
K_MAX = 256
READS_MIN = 1
READS_MAX = 1024
EPSILON_MIN = 0.0
EPSILON_MAX = 20.0

METHODS = (
    "no_memory",
    "non_private",
    "cache",
    "last_only",
    "split",
    "delta",
    "joint",
    "revmem",
    "read_dp",
)

_SHARE_ACCEPT_METHODS = frozenset({"split", "delta"})


def _expm1_plus(epsilon: float, extra: float) -> float:
    """exp(ε) + extra = expm1(ε) + (extra + 1)，小预算时更稳。"""
    return math.expm1(epsilon) + (extra + 1.0)


def _grr_probs(k: int, epsilon: float) -> tuple[float, float]:
    """K 元 GRR：命中 E/(E+k-1)，未命中质量直接取 1/(E+k-1)。"""
    denom = _expm1_plus(epsilon, k - 1.0)
    miss = 1.0 / denom
    hit = (math.expm1(epsilon) + 1.0) / denom
    return hit, miss


def _grr_mass(k: int, epsilon: float, truth: int, observed: int) -> float:
    hit, miss = _grr_probs(k, epsilon)
    return hit if observed == truth else miss


_UNIT = 1 << 64


@lru_cache(maxsize=256)
def _extra_mass(epsilon: float) -> int:
    """给真值的额外整数票数；缓存键只含公开预算，不含输入标签。"""
    # 向下留出分配子预算时浮点乘除的舍入余量。用 exp 的下界换算票数，
    # 从而 1 + extra / UNIT <= exp(ε)，且 ε=0 时走严格均匀分支。
    budget = max(0.0, epsilon - 4 * math.ulp(epsilon))
    with localcontext(prec=60):
        lower = Decimal.from_float(budget).exp().next_minus()
    num, den = lower.as_integer_ratio()
    return max(0, (num - den) * _UNIT // den)


def _truth_branch(size: int, epsilon: float, rng: random.Random) -> bool:
    extra = _extra_mass(epsilon)
    return rng.randrange(size * _UNIT + extra) < extra


def _sample_grr(truth: int, k: int, epsilon: float, rng: random.Random) -> int:
    return truth if _truth_branch(k, epsilon, rng) else rng.randrange(k)


def _default_revmem_weight(k: int, epsilon: float, tau: float) -> float:
    denom = _expm1_plus(epsilon, float(k * k - 1))
    return min(1.0, tau * denom / (k * (k - 1)))


def _default_delta_share(k: int, epsilon: float, tau: float) -> float:
    """delta 缺省份额：ε1=clip(ε-log((k-1)(1-τ)/τ), 0, ε/2)，再除以 ε。"""
    if epsilon == 0.0:
        return 0.5
    if tau <= 0.0:
        # (1-τ)/τ → +∞，ε1 clip 到 0。
        return 0.0
    if tau >= 1.0:
        # (1-τ)/τ = 0，ε - log(0) 视为 +∞，clip 后取 ε/2。
        return 0.5
    ratio = (k - 1.0) * (1.0 - tau) / tau
    eps1 = epsilon - math.log(ratio)
    eps1 = max(eps1, 0.0)
    half = 0.5 * epsilon
    eps1 = min(eps1, half)
    return eps1 / epsilon


def _default_accept(method: str, k: int, epsilon: float, tau: float, share: float) -> float:
    if method == "split":
        p_hit, p_miss = _grr_probs(k, share * epsilon)
        q_hit, q_miss = _grr_probs(k, (1.0 - share) * epsilon)
        # a=b 时 P(U=V)=p q + (k-1) p_miss q_miss，F0 为其补。
        f0 = 1.0 - p_hit * q_hit - (k - 1) * p_miss * q_miss
    elif method == "delta":
        _q_hit, q_miss = _grr_probs(k, (1.0 - share) * epsilon)
        f0 = (k - 1) * q_miss
    else:
        raise ValueError(f"accept 仅用于 split/delta，收到 method={method!r}")
    if f0 <= 0.0:
        return 1.0
    return min(1.0, tau / f0)


def _require_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} 必须是 int，收到 {type(value).__name__}")
    return value


def _require_finite(value: object, name: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"{name} 必须是有限实数")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} 必须是有限实数")
    return number


def _require_unit_interval(value: object, name: str) -> float:
    number = _require_finite(value, name)
    if number < 0.0 or number > 1.0:
        raise ValueError(f"{name} 必须落在 [0, 1]")
    return number


def _require_label(value: object, k: int, name: str) -> int:
    label = _require_int(value, name)
    if label < 0 or label >= k:
        raise ValueError(f"{name} 必须落在 [0, {k})")
    return label


def _require_rng(rng: random.Random | None) -> random.Random:
    if rng is None:
        return random.SystemRandom()
    if not isinstance(rng, random.Random):
        raise TypeError("rng 必须是 random.Random 或其子类，缺省使用 SystemRandom")
    return rng


def _zero_pmf(k: int) -> dict[tuple[int, int], float]:
    return {(u, v): 0.0 for u in range(k) for v in range(k)}


def _reject_unused_override(
    method: str, name: str, value: float | None, allowed: frozenset[str] | set[str]
) -> None:
    if value is not None and method not in allowed:
        raise ValueError(f"{name} 仅用于 {sorted(allowed)}，method={method!r} 不能传入")


@dataclass(frozen=True)
class ChannelConfig:
    """构建通道时最终生效的只读配置。"""

    method: str
    k: int
    epsilon: float
    tau: float
    weight: float | None
    share: float | None
    accept: float | None
    reads: int
    default: int

    def as_mapping(self) -> Mapping[str, Any]:
        return MappingProxyType(
            {
                "method": self.method,
                "k": self.k,
                "epsilon": self.epsilon,
                "tau": self.tau,
                "weight": self.weight,
                "share": self.share,
                "accept": self.accept,
                "reads": self.reads,
                "default": self.default,
            }
        )


class Pending:
    """可信侧持有的一次发布过程。对外只暴露可发布的 ``first`` 与一次性 ``finish``。"""

    __slots__ = ("_a", "_channel", "_finished", "_first", "_rng", "_state")

    def __init__(
        self,
        channel: Channel,
        a: int | None,
        first: int,
        rng: random.Random,
        state: tuple[Any, ...],
    ) -> None:
        self._channel = channel
        self._a = a
        self._first = first
        self._rng = rng
        self._state = state
        self._finished = False

    @property
    def first(self) -> int:
        return self._first

    def finish(self, b: int) -> int:
        if self._finished:
            raise RuntimeError("finish 只能调用一次")
        channel = self._channel
        rng = self._rng
        if channel is None or rng is None:
            raise RuntimeError("finish 只能调用一次")
        b = _require_label(b, channel.k, "b")
        second = channel._finish(self._a, self._first, b, rng, self._state)
        self._finished = True
        self._a = None
        self._state = ()
        self._rng = None
        self._channel = None
        return second

    def __repr__(self) -> str:
        status = "finished" if self._finished else "open"
        return f"Pending(first={self._first}, status={status})"


class Channel:
    """只读通道：配置字段均为最终生效值。"""

    __slots__ = ("_config",)

    def __init__(self, config: ChannelConfig) -> None:
        self._config = config

    @property
    def config(self) -> ChannelConfig:
        return self._config

    @property
    def method(self) -> str:
        return self._config.method

    @property
    def k(self) -> int:
        return self._config.k

    @property
    def epsilon(self) -> float:
        return self._config.epsilon

    @property
    def tau(self) -> float:
        return self._config.tau

    @property
    def weight(self) -> float | None:
        return self._config.weight

    @property
    def share(self) -> float | None:
        return self._config.share

    @property
    def accept(self) -> float | None:
        return self._config.accept

    @property
    def reads(self) -> int:
        return self._config.reads

    @property
    def default(self) -> int:
        return self._config.default

    def pmf(self, a: int, b: int) -> dict[tuple[int, int], float]:
        """返回全部 K^2 条输出路径 (u, v) 的概率，含显式 0。"""
        a = _require_label(a, self.k, "a")
        b = _require_label(b, self.k, "b")
        return self._pmf(a, b)

    def begin(self, a: int, rng: random.Random | None = None) -> Pending:
        """发布第一版。``rng`` 缺省为 SystemRandom；实验可注入 ``random.Random``。"""
        a = _require_label(a, self.k, "a")
        rng = _require_rng(rng)
        first, state = self._begin(a, rng)
        held_a = a if self.method == "delta" else None
        return Pending(self, held_a, first, rng, state)

    def _pmf(self, a: int, b: int) -> dict[tuple[int, int], float]:
        method = self.method
        k = self.k
        out = _zero_pmf(k)
        if method == "no_memory":
            out[(self.default, self.default)] = 1.0
            return out
        if method == "non_private":
            out[(a, b)] = 1.0
            return out
        if method == "cache":
            for u in range(k):
                out[(u, u)] = _grr_mass(k, self.epsilon, a, u)
            return out
        if method == "last_only":
            for v in range(k):
                out[(self.default, v)] = _grr_mass(k, self.epsilon, b, v)
            return out
        if method in _SHARE_ACCEPT_METHODS:
            return self._pmf_two_step(a, b)
        if method == "joint":
            return self._pmf_joint(a, b)
        if method == "revmem":
            return self._pmf_revmem(a, b)
        if method == "read_dp":
            return self._pmf_read_dp(a, b)
        raise RuntimeError(f"未实现的 method: {method}")

    def _split_budgets(self) -> tuple[float, float, float]:
        share = self.share
        accept = self.accept
        if share is None or accept is None:
            raise RuntimeError("split/delta 缺少生效的 share/accept")
        return share * self.epsilon, (1.0 - share) * self.epsilon, accept

    def _pmf_two_step(self, a: int, b: int) -> dict[tuple[int, int], float]:
        k = self.k
        eps1, eps2, accept = self._split_budgets()
        delta = (b - a) % k
        out = _zero_pmf(k)
        for u in range(k):
            pu = _grr_mass(k, eps1, a, u)
            for v in range(k):
                if self.method == "split":
                    fresh = _grr_mass(k, eps2, b, v)
                else:
                    fresh = _grr_mass(k, eps2, delta, (v - u) % k)
                reuse = 1.0 if v == u else 0.0
                out[(u, v)] = pu * (accept * fresh + (1.0 - accept) * reuse)
        return out

    def _pmf_joint(self, a: int, b: int) -> dict[tuple[int, int], float]:
        truth, other = _grr_probs(self.k * self.k, self.epsilon)
        out = _zero_pmf(self.k)
        for u in range(self.k):
            for v in range(self.k):
                out[(u, v)] = truth if (u, v) == (a, b) else other
        return out

    def _pmf_revmem(self, a: int, b: int) -> dict[tuple[int, int], float]:
        weight = self.weight
        if weight is None:
            raise RuntimeError("revmem 缺少生效的 weight")
        joint = self._pmf_joint(a, b)
        out = _zero_pmf(self.k)
        for u in range(self.k):
            cache_row = _grr_mass(self.k, self.epsilon, a, u)
            for v in range(self.k):
                cache_p = cache_row if v == u else 0.0
                out[(u, v)] = weight * joint[(u, v)] + (1.0 - weight) * cache_p
        return out

    def _read_eps(self) -> float:
        return self.epsilon / (2.0 * self.reads)

    def _pmf_read_dp(self, a: int, b: int) -> dict[tuple[int, int], float]:
        """各版指定一次读取的边缘：两次独立 GRR，单次预算 ε/(2*reads)。"""
        k = self.k
        eps = self._read_eps()
        out = _zero_pmf(k)
        for u in range(k):
            pu = _grr_mass(k, eps, a, u)
            for v in range(k):
                out[(u, v)] = pu * _grr_mass(k, eps, b, v)
        return out

    def _begin(self, a: int, rng: random.Random) -> tuple[int, tuple[Any, ...]]:
        method = self.method
        k = self.k
        if method == "no_memory":
            return self.default, ()
        if method == "non_private":
            return a, ()
        if method == "cache":
            return _sample_grr(a, k, self.epsilon, rng), ()
        if method == "last_only":
            return self.default, ()
        if method in _SHARE_ACCEPT_METHODS:
            share = self.share
            if share is None:
                raise RuntimeError("split/delta 缺少生效的 share")
            return _sample_grr(a, k, share * self.epsilon, rng), ()
        if method == "joint":
            return self._begin_joint(a, rng)
        if method == "revmem":
            weight = self.weight
            if weight is None:
                raise RuntimeError("revmem 缺少生效的 weight")
            if rng.random() < weight:
                first, state = self._begin_joint(a, rng)
                return first, ("joint",) + state
            return _sample_grr(a, k, self.epsilon, rng), ("cache",)
        if method == "read_dp":
            return _sample_grr(a, k, self._read_eps(), rng), ()
        raise RuntimeError(f"未实现的 method: {method}")

    def _begin_joint(self, a: int, rng: random.Random) -> tuple[int, tuple[Any, ...]]:
        """第一版前秘密抽取：以 (E-1)/D 逐时点报真值，否则预取均匀路径。"""
        if _truth_branch(self.k * self.k, self.epsilon, rng):
            return a, ("truth",)
        first = rng.randrange(self.k)
        second = rng.randrange(self.k)
        return first, ("uniform", second)

    def _finish(
        self,
        a: int | None,
        first: int,
        b: int,
        rng: random.Random,
        state: tuple[Any, ...],
    ) -> int:
        method = self.method
        k = self.k
        if method == "no_memory":
            return self.default
        if method == "non_private":
            return b
        if method == "cache":
            return first
        if method == "last_only":
            return _sample_grr(b, k, self.epsilon, rng)
        if method in _SHARE_ACCEPT_METHODS:
            _eps1, eps2, accept = self._split_budgets()
            if rng.random() >= accept:
                return first
            if method == "split":
                return _sample_grr(b, k, eps2, rng)
            if a is None:
                raise RuntimeError("delta 的 finish 需要第一版标签")
            step = _sample_grr((b - a) % k, k, eps2, rng)
            return (first + step) % k
        if method == "joint":
            return self._finish_joint(b, state)
        if method == "revmem":
            if state[0] == "joint":
                return self._finish_joint(b, state[1:])
            return first
        if method == "read_dp":
            return _sample_grr(b, k, self._read_eps(), rng)
        raise RuntimeError(f"未实现的 method: {method}")

    def _finish_joint(self, b: int, state: tuple[Any, ...]) -> int:
        if state[0] == "truth":
            return b
        return int(state[1])


def build_channel(
    method: str,
    k: int,
    epsilon: float,
    tau: float,
    *,
    weight: float | None = None,
    share: float | None = None,
    accept: float | None = None,
    reads: int = 1,
    default: int = 0,
) -> Channel:
    """按精确 method 名构建通道。显式传入的 weight/share/accept 覆盖缺省公式。"""
    if type(method) is not str or method not in METHODS:
        raise ValueError(f"method 必须是 {METHODS} 之一，收到 {method!r}")

    k = _require_int(k, "k")
    if k < K_MIN or k > K_MAX:
        raise ValueError(f"k 必须是 [{K_MIN}, {K_MAX}] 内的整数")

    epsilon = _require_finite(epsilon, "epsilon")
    if epsilon < EPSILON_MIN or epsilon > EPSILON_MAX:
        raise ValueError(f"epsilon 必须落在研究范围 [{EPSILON_MIN}, {EPSILON_MAX}]")

    tau = _require_finite(tau, "tau")
    if tau < 0.0 or tau > 1.0:
        raise ValueError("tau 必须落在 [0, 1]")

    reads = _require_int(reads, "reads")
    if reads < READS_MIN or reads > READS_MAX:
        raise ValueError(f"reads 必须是 [{READS_MIN}, {READS_MAX}] 内的整数")

    default = _require_label(default, k, "default")

    if weight is not None:
        weight = _require_unit_interval(weight, "weight")
    if share is not None:
        share = _require_unit_interval(share, "share")
    if accept is not None:
        accept = _require_unit_interval(accept, "accept")

    _reject_unused_override(method, "weight", weight, {"revmem"})
    _reject_unused_override(method, "share", share, _SHARE_ACCEPT_METHODS)
    _reject_unused_override(method, "accept", accept, _SHARE_ACCEPT_METHODS)

    effective_weight = weight
    effective_share = share
    effective_accept = accept

    if method == "revmem" and effective_weight is None:
        effective_weight = _default_revmem_weight(k, epsilon, tau)
    if method in _SHARE_ACCEPT_METHODS:
        if effective_share is None:
            if method == "split":
                effective_share = 0.5
            else:
                effective_share = _default_delta_share(k, epsilon, tau)
        if effective_accept is None:
            effective_accept = _default_accept(method, k, epsilon, tau, effective_share)

    config = ChannelConfig(
        method=method,
        k=k,
        epsilon=epsilon,
        tau=tau,
        weight=effective_weight,
        share=effective_share,
        accept=effective_accept,
        reads=reads,
        default=default,
    )
    return Channel(config)
