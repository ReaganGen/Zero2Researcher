"""Week 18 check functions. Usage: from zero2researcher.checks import week18 as ck; ck.incremental_mean(incremental_mean)

For function exercises, pass the function itself (no parentheses), e.g. ck.reward_to_go(reward_to_go); for the other
checks, pass the numbers you computed. Results that involve randomness are checked against reasonable ranges, based
on measurements on the author's machine ± a margin:
- the 10-armed testbed (the setup of Sutton & Barto 2nd ed., chapter 2: 2000 tasks × 1000 steps, q*(a) ~ N(0, 1),
  reward ~ N(q*(a), 1));
- the Bernoulli 10-armed testbed (built for this course: q*(a) ~ U(0, 1), one pull gives 0/1; Thompson sampling's
  posterior is Beta(1 + successes, 1 + failures), written after Russo et al. 2017 Algorithm 3.2, our own code);
- tabular Q-learning on FrozenLake-v1 4×4 (hyperparameters of the HF Deep RL Course Unit 2), and value iteration on
  env.unwrapped.P (exact solution; first checked against the closed form on the course's own small "two rooms" MDP);
- REINFORCE on CartPole-v1 (policy network 4→16→2, Adam 1e-2, γ = 1.0; "solved" = the first time the average return
  over the last 100 episodes is ≥ 475, where 475 is CartPole-v1's reward_threshold in the Gymnasium registry);
  homework D's value-network baseline (4→16→1, output ×100, Adam 1e-2);
- three reward designs for discretized tabular Q-learning on MountainCar-v0 (the potential-based shaping function
  itself is compared numerically on constructed states).
Most checks in this module use only NumPy; they also work when a learner's function returns torch tensors
(converted with .detach()). Only bellman_optimal_values (needs FrozenLake's transition table) and fit_value (needs a
small network) import gymnasium / torch inside the function.
The learner's value-iteration function is called bellman_optimal_values(R, C, gamma, tol) and receives the arrays
produced by the lecture's model_arrays; we don't use the function names value_iteration / policy_iteration or the
(P, n_states, n_actions, γ) interface from the CS234 assignments.
"""
import numpy as np

from .. import tr
from . import report, safe_call

CARTPOLE_THRESHOLD = 475.0     # reward_threshold of CartPole-v1 in the Gymnasium 1.4 registry
CARTPOLE_MAX_RETURN = 500.0    # max_episode_steps of CartPole-v1
SOLVE_WINDOW = 100
REINFORCE_SETTINGS = ("A", "B", "C", "D")
N_SEEDS_RL = 5
# Exact solution for FrozenLake 4×4, γ = 0.95 (value iteration with tol 1e-10; differs from policy iteration's
# linear-system solution by < 2e-9; Gymnasium 1.4)
FROZENLAKE_V0 = {False: 0.95 ** 5, True: 0.180472}             # V* of the start state: non-slippery / slippery
FROZENLAKE_OPT_SUCCESS = {99: 0.728185, 100: 0.729766, 200: 0.778133, None: 0.780488}   # optimal policy's success rate within H steps on slippery ice


def _in_range(name, value, lo, hi, hint=None):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应传入一个数，实际是 {type(value).__name__}",
                                      f"expected a number, got {type(value).__name__}"))
    if not np.isfinite(v):
        return report(name, False, tr(f"数值不是有限数（{v}）", f"the value is not finite ({v})"), hint)
    return report(name, lo <= v <= hi, tr(f"期望落在 [{lo}, {hi}]，实际 {v:.4f}", f"expected a value in [{lo}, {hi}], got {v:.4f}"), hint)


def _np(x):
    """torch tensor / numpy array / list → float64 numpy array."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=float)


def _floats(name, values, n):
    try:
        vals = [float(v) for v in values]
    except (TypeError, ValueError):
        return None, report(name, False, tr(f"应传入 {n} 个数", f"expected {n} numbers"))
    if len(vals) != n or not all(np.isfinite(v) for v in vals):
        return None, report(name, False, tr(f"应传入 {n} 个有限的数，实际 {values}", f"expected {n} finite numbers, got {values}"))
    return vals, True


# ---------- S1 · Multi-armed bandits ----------
def _ref_incremental_mean(q, n, r):
    return q + (r - q) / n


def incremental_mean(fn):
    """fn(q, n, r): q is Q_n, the average of the first n−1 rewards, and r is the n-th reward R_n; returns Q_{n+1}
    (the average of the first n rewards)."""
    name = tr("增量均值更新", "Incremental mean update")
    rewards = [2.0, -1.0, 3.0, 0.5, 0.5, -2.25, 4.0]
    steps = []                                   # every step gets the "correct" old estimate, so errors don't accumulate
    for n, r in enumerate(rewards, start=1):
        q = float(np.mean(rewards[:n - 1])) if n > 1 else 0.0
        ok, got = safe_call(name, fn, q, n, r)
        if not ok:
            return False
        try:
            got = float(got)
        except (TypeError, ValueError):
            return report(name, False, tr(f"应返回一个数，实际是 {type(got).__name__}",
                                          f"expected a number to be returned, got {type(got).__name__}"),
                          tr("函数最后要 return 新的估计值", "the function should end with return <the new estimate>"))
        steps.append((q, n, r, got, _ref_incremental_mean(q, n, r)))   # = average of the first n rewards
    wrong = [st for st in steps if abs(st[3] - st[4]) > 1e-9]
    if not wrong:
        return report(name, True)
    # Common mistakes: give the matching hint only if it agrees with a wrong formula at **every** step
    mistakes = [
        (lambda q, n, r: q + (r - q) / (n + 1),
         tr("分母多了 1：r 已经是第 n 个奖励，步长是 1/n（S&B 式 2.3：Q_{n+1} = Q_n + (R_n − Q_n)/n）",
            "the denominator is 1 too large: r is already the n-th reward, so the step size is 1/n "
            "(S&B eq. 2.3: Q_{n+1} = Q_n + (R_n − Q_n)/n)")),
        (lambda q, n, r: q + (r - q) / max(n - 1, 1),
         tr("分母少了 1：步长是 1/n，n 是算上这个奖励之后的次数",
            "the denominator is 1 too small: the step size is 1/n, where n is the count including this reward")),
        (lambda q, n, r: (q + r) / 2,
         tr("(q + r) / 2 让最新的奖励永远占一半权重；样本平均里每个奖励的权重都是 1/n",
            "(q + r) / 2 always gives the latest reward half the weight; in a sample average every reward has weight 1/n")),
        (lambda q, n, r: r, tr("你直接返回了最新的奖励；要在旧估计上走一小步：q + (r − q) / n",
                               "you returned the latest reward itself; take a small step from the old estimate: q + (r − q) / n")),
        (lambda q, n, r: q + r, tr("忘了乘步长 1/n，而且括号里应是 (r − q)",
                                   "you forgot to multiply by the step size 1/n, and the parentheses should hold (r − q)")),
    ]
    hint = tr("新估计 = 旧估计 + 步长 × (新奖励 − 旧估计)，步长 = 1/n",
              "new estimate = old estimate + step size × (new reward − old estimate), step size = 1/n")
    for f, h in mistakes:
        if all(abs(got - f(q, n, r)) < 1e-9 for q, n, r, got, _ in steps):
            hint = h
            break
    q, n, r, got, want = wrong[0]
    return report(name, False,
                  tr(f"奖励序列 {rewards[:n]} 的第 {n} 步（旧估计 q = {q:.4f}）：期望 {want:.4f}（前 {n} 个奖励的平均），"
                     f"实际 {got:.4f}",
                     f"step {n} of the reward sequence {rewards[:n]} (old estimate q = {q:.4f}): expected {want:.4f} "
                     f"(the average of the first {n} rewards), got {got:.4f}"), hint)


def epsilon_greedy(fn):
    """fn(Q, epsilon, rng): Q is a 1-D array; with probability ε pick uniformly at random among all k actions,
    otherwise pick argmax(Q); return the action index."""
    name = tr("ε-greedy 选动作", "ε-greedy action selection")
    Q = np.array([0.1, 0.5, 0.2, 0.0])
    Q_before = Q.copy()
    k, best = len(Q), 1
    rng = np.random.default_rng(0)

    def counts(eps, n):
        c = np.zeros(k)
        for _ in range(n):
            ok, a = safe_call(name, fn, Q, eps, rng)
            if not ok:
                return None
            try:
                a = int(a)
            except (TypeError, ValueError):
                report(name, False, tr(f"应返回一个动作下标（整数），实际是 {type(a).__name__}",
                                       f"expected an action index (an integer) to be returned, got {type(a).__name__}"),
                       tr("探索时 int(rng.integers(len(Q)))，利用时 int(np.argmax(Q))",
                          "when exploring, int(rng.integers(len(Q))); when exploiting, int(np.argmax(Q))"))
                return None
            if not 0 <= a < k:
                report(name, False, tr(f"返回的动作 {a} 不在 0..{k - 1} 之内",
                                       f"the returned action {a} is not in 0..{k - 1}"))
                return None
            c[a] += 1
        return c / n

    f0 = counts(0.0, 300)
    if f0 is None:
        return False
    if not np.array_equal(Q, Q_before):
        return report(name, False, tr("函数改动了传进来的 Q", "the function modified the Q that was passed in"),
                      tr("选动作只读 Q，不要原地修改它", "choosing an action only reads Q; don't modify it in place"))
    if f0[best] < 1.0:
        return report(name, False, tr(f"ε = 0 时应永远选估计值最大的动作 {best}，实际只有 {f0[best]:.0%} 选中",
                                      f"with ε = 0 you should always pick action {best}, which has the largest "
                                      f"estimate; it was picked only {f0[best]:.0%} of the time"),
                      tr("检查比较方向：rng.random() < epsilon 时才探索",
                         "check the direction of the comparison: explore only when rng.random() < epsilon"))
    f1 = counts(1.0, 8000)
    if f1 is None:
        return False
    if np.abs(f1 - 1 / k).max() > 0.03:
        hint = tr("你在探索时把贪心动作排除了。本课程的约定（S&B 与 HF 的 env.action_space.sample() 相同）："
                  "探索时从全部 k 个动作里均匀选：rng.integers(len(Q))",
                  "you excluded the greedy action when exploring. This course's convention (the same as S&B and "
                  "HF's env.action_space.sample()): when exploring, pick uniformly among all k actions: "
                  "rng.integers(len(Q))") if f1[best] < 0.01 else \
            tr("探索时从全部动作里均匀选：rng.integers(len(Q))",
               "when exploring, pick uniformly among all actions: rng.integers(len(Q))")
        return report(name, False, tr(f"ε = 1 时应完全均匀随机（每个约 25%），实际频率 {np.round(f1, 3)}",
                                      f"with ε = 1 the choice should be fully uniform (about 25% each); "
                                      f"observed frequencies {np.round(f1, 3)}"), hint)
    f = counts(0.2, 20000)
    if f is None:
        return False
    want_best = 1 - 0.2 + 0.2 / k
    if abs(f[best] - want_best) > 0.015:
        if abs(f[best] - 0.8) < 0.015:
            hint = tr("你在探索时只从非贪心动作里选。本课程的约定（S&B 与 HF 的 env.action_space.sample() 相同）："
                      "探索时从全部 k 个动作里均匀选，所以贪心动作的总概率是 1 − ε + ε/k",
                      "when exploring you picked only among the non-greedy actions. This course's convention (the "
                      "same as S&B and HF's env.action_space.sample()): when exploring, pick uniformly among all k "
                      "actions, so the greedy action's total probability is 1 − ε + ε/k")
        elif abs(f[best] - 0.2) < 0.03:
            hint = tr("比较方向反了：应是以概率 ε 探索、以概率 1 − ε 利用",
                      "the comparison is reversed: explore with probability ε and exploit with probability 1 − ε")
        else:
            hint = tr(f"Q = {Q.tolist()}、ε = 0.2 时，选中动作 {best} 的概率应为 1 − ε + ε/k = {want_best:.2f}",
                      f"with Q = {Q.tolist()} and ε = 0.2, the probability of picking action {best} should be "
                      f"1 − ε + ε/k = {want_best:.2f}")
        return report(name, False, tr(f"ε = 0.2 时动作 {best} 的频率应约为 {want_best:.2f}，实际 {f[best]:.3f}",
                                      f"with ε = 0.2 the frequency of action {best} should be about {want_best:.2f}, "
                                      f"got {f[best]:.3f}"), hint)
    others = np.delete(f, best)
    if np.abs(others - 0.2 / k).max() > 0.01:
        return report(name, False, tr(f"ε = 0.2 时每个非贪心动作应各约 {0.2 / k:.2f}，实际 {np.round(others, 3)}",
                                      f"with ε = 0.2 each non-greedy action should get about {0.2 / k:.2f}, "
                                      f"got {np.round(others, 3)}"),
                      tr("探索时要均匀随机，不要偏向某个动作",
                         "exploration must be uniformly random; don't favor any action"))
    return report(name, True)


def _check_choose_eps_greedy(fn):
    name = tr("ε-greedy 选臂 choose_eps_greedy", "ε-greedy arm choice choose_eps_greedy")
    n, k, best = 20000, 4, 1
    rng = np.random.default_rng(0)
    Q = np.tile([0.1, 0.5, 0.2, 0.0], (n, 1))
    Q_before = Q.copy()
    no_noise = np.zeros((n, k))

    def call(Q_, eps, noise):
        ok, a = safe_call(name, fn, Q_, eps, rng, noise)
        if not ok:
            return None
        a = _arms(a)
        if a.shape != (n,) or not np.all(np.isin(a, np.arange(k))):
            report(name, False, tr(f"{n} 个任务、每个任务 {k} 个臂时，应返回 {n} 个 0–{k - 1} 之间的臂下标，实际形状 {a.shape}",
                                   f"with {n} tasks of {k} arms each, expected {n} arm indices between 0 and {k - 1}, "
                                   f"got shape {a.shape}"),
                   tr("Q 的每一行是一个任务：对每一行取 argmax 用 axis=1；探索时每个任务各抽一个臂（size=任务数）",
                      "each row of Q is one task: take the argmax of every row with axis=1; when exploring, draw one "
                      "arm per task (size=number of tasks)"))
            return None
        return a

    a = call(Q, 0.0, no_noise)
    if a is None:
        return False
    if not np.array_equal(Q, Q_before):
        return report(name, False, tr("函数改动了传进来的 Q", "the function modified the Q that was passed in"),
                      tr("选臂只读 Q；更新 Q 是 update_mean 的事", "choosing an arm only reads Q; updating Q is update_mean's job"))
    if not np.all(a == best):
        hint = tr("利用：np.argmax(Q + tie_noise, axis=1)；以概率 ε 才探索",
                  "exploit: np.argmax(Q + tie_noise, axis=1); explore only with probability ε")
        if abs(np.mean(a == best) - 1 / k) < 0.02:
            hint = tr("ε = 0 时却几乎全在随机选：比较方向反了——rng.random(任务数) < epsilon 的任务才探索",
                      "with ε = 0 almost every choice is random: the comparison is reversed. Only tasks where "
                      "rng.random(number of tasks) < epsilon explore")
        return report(name, False, tr(f"ε = 0 时每个任务都应选估计值最大的臂 {best}，实际只有 {np.mean(a == best):.0%}",
                                      f"with ε = 0 every task should pick arm {best}, which has the largest estimate; "
                                      f"only {np.mean(a == best):.0%} did"), hint)
    noise = 1e-9 * rng.random((n, k))
    a = call(np.zeros((n, k)), 0.0, noise)
    if a is None:
        return False
    if not np.array_equal(a, np.argmax(noise, axis=1)):
        hint = tr("利用时取 argmax(Q + tie_noise)：Q 全部并列时，靠这点噪声随机打破平局",
                  "when exploiting, take argmax(Q + tie_noise): when all of Q is tied, this tiny noise breaks the "
                  "tie at random")
        if np.all(a == 0):
            hint = tr("Q 全部并列时你总是选臂 0——这是 np.argmax 直接用 Q 的结果；要用 np.argmax(Q + tie_noise, axis=1)",
                      "when all of Q is tied you always pick arm 0. That is what np.argmax on Q alone does; use "
                      "np.argmax(Q + tie_noise, axis=1)")
        return report(name, False, tr("Q 全部并列（全 0）、ε = 0 时，选的臂应是 argmax(Q + tie_noise)",
                                      "when all of Q is tied (all 0) and ε = 0, the chosen arm should be "
                                      "argmax(Q + tie_noise)"), hint)
    a = call(Q, 1.0, no_noise)
    if a is None:
        return False
    freq = np.bincount(a.astype(int), minlength=k) / n
    if np.abs(freq - 1 / k).max() > 0.02:
        hint = tr("探索时从全部 k 个臂里均匀随机选：rng.integers(0, 臂数, size=任务数)",
                  "when exploring, pick uniformly at random among all k arms: "
                  "rng.integers(0, number of arms, size=number of tasks)")
        if freq[best] < 0.01:
            hint = tr("你在探索时把估计最好的臂排除了；本课程的约定（S&B、练习 E2 相同）是从全部 k 个臂里均匀选",
                      "you excluded the arm with the best estimate when exploring; this course's convention (the same "
                      "as S&B and exercise E2) is to pick uniformly among all k arms")
        return report(name, False, tr(f"ε = 1 时应完全均匀随机（每个臂约 {1 / k:.0%}），实际频率 {np.round(freq, 3).tolist()}",
                                      f"with ε = 1 the choice should be fully uniform (about {1 / k:.0%} per arm); "
                                      f"observed frequencies {np.round(freq, 3).tolist()}"), hint)
    a = call(Q, 0.2, no_noise)
    if a is None:
        return False
    want = 1 - 0.2 + 0.2 / k
    got = float(np.mean(a == best))
    if abs(got - want) > 0.015:
        hint = tr(f"ε = 0.2 时选中臂 {best} 的概率应为 1 − ε + ε/k = {want:.2f}",
                  f"with ε = 0.2 the probability of picking arm {best} should be 1 − ε + ε/k = {want:.2f}")
        if got > 0.99 or abs(got - 1 / k) < 0.02:
            hint = tr("这一次调用里要么所有任务都在利用、要么都在探索：每个任务要各自决定是否探索——"
                      "rng.random(任务数) < epsilon，而不是用一个 rng.random() 管所有任务",
                      "in this call either every task exploits or every task explores: each task must decide on its "
                      "own whether to explore, with rng.random(number of tasks) < epsilon, rather than one "
                      "rng.random() for all tasks")
        elif abs(got - 0.8) < 0.015:
            hint = tr("探索时只从非贪心的臂里选了；要从全部 k 个臂里选，所以贪心臂的总概率是 1 − ε + ε/k",
                      "when exploring you picked only among the non-greedy arms; pick among all k arms, so the "
                      "greedy arm's total probability is 1 − ε + ε/k")
        elif abs(got - (0.2 + 0.8 / k)) < 0.02:
            hint = tr("比较方向反了：rng.random(任务数) < epsilon 的任务才探索",
                      "the comparison is reversed: only tasks where rng.random(number of tasks) < epsilon explore")
        return report(name, False, tr(f"ε = 0.2 时臂 {best} 被选中的比例应约为 {want:.2f}，实际 {got:.3f}",
                                      f"with ε = 0.2 arm {best} should be picked about {want:.2f} of the time, "
                                      f"got {got:.3f}"), hint)
    return report(name, True)


def _check_choose_ucb(fn):
    name = tr("UCB 选臂 choose_ucb", "UCB arm choice choose_ucb")
    rng = np.random.default_rng(1)
    n, k, t, c = 500, 5, 200, 1.5
    Q = rng.normal(0.0, 1.0, (n, k))
    N = rng.integers(1, 50, (n, k)).astype(float)
    noise = 1e-9 * rng.random((n, k))
    Q_before, N_before = Q.copy(), N.copy()

    def call(Q_, N_, t_, c_, noise_):
        with np.errstate(divide="ignore", invalid="ignore"):
            ok, a = safe_call(name, fn, Q_, N_, t_, c_, noise_)
        if not ok:
            return None
        a = _arms(a)
        if a.shape != (len(Q_),):
            report(name, False, tr(f"{len(Q_)} 个任务时应返回 {len(Q_)} 个臂下标，实际形状 {a.shape}",
                                   f"with {len(Q_)} tasks, expected {len(Q_)} arm indices, got shape {a.shape}"),
                   tr("得分的形状与 Q 相同 (任务数, 臂数)：对每一行取 argmax，axis=1",
                      "the score has the same shape as Q (number of tasks, number of arms): take the argmax of "
                      "every row, axis=1"))
            return None
        return a

    def ucb_argmax(score):
        return np.argmax(score + noise, axis=1)

    a = call(Q, N, t, c, noise)
    if a is None:
        return False
    if not (np.array_equal(Q, Q_before) and np.array_equal(N, N_before)):
        return report(name, False, tr("函数改动了传进来的 Q 或 N", "the function modified the Q or N that was passed in"),
                      tr("选臂只读 Q、N；把 +∞ 写进一个新的 score 数组，不要写进 N",
                         "choosing an arm only reads Q and N; write +∞ into a new score array, not into N"))
    bonus = np.sqrt(np.log(t + 1) / N)
    if not np.array_equal(a, ucb_argmax(Q + c * bonus)):
        guesses = [(Q + 2.0 * bonus, tr("你用了 c = 2；要用传进来的 c（伯努利平台上用的是 √2）",
                                        "you used c = 2; use the c that is passed in (the Bernoulli testbed uses √2)")),
                   (Q + c * np.log(t + 1) / N, tr("加分项忘了开平方：c·sqrt(ln(t + 1) / N)",
                                                  "you forgot the square root in the bonus: c·sqrt(ln(t + 1) / N)")),
                   (c * bonus, tr("得分 = 估计值 Q + 不确定性加分；你只用了加分",
                                  "score = estimate Q + uncertainty bonus; you used only the bonus")),
                   (Q - c * bonus, tr("加分是加上去的：拉得少的臂更值得试",
                                      "the bonus is added: arms pulled less often are more worth trying")),
                   (Q, tr("你只用了 Q（那是贪心）；还要加上 c·sqrt(ln(t + 1) / N)",
                          "you used only Q (that's greedy); you also need to add c·sqrt(ln(t + 1) / N)"))]
        hint = tr("得分 = Q + c·sqrt(ln(t + 1) / N)，再对每一行取 argmax(得分 + tie_noise)",
                  "score = Q + c·sqrt(ln(t + 1) / N), then take argmax(score + tie_noise) for every row")
        for score, h in guesses:
            if np.array_equal(a, ucb_argmax(score)):
                hint = h
                break
        if np.array_equal(a, np.argmin(Q + c * bonus + noise, axis=1)):
            hint = tr("用了 argmin；应选得分最高的臂", "you used argmin; pick the arm with the highest score")
        return report(name, False, tr(f"t = {t}、c = {c}、所有臂都拉过时，有 {np.mean(a != ucb_argmax(Q + c * bonus)):.0%} 的任务"
                                      "选的不是得分最高的臂",
                                      f"with t = {t}, c = {c}, and every arm already pulled, "
                                      f"{np.mean(a != ucb_argmax(Q + c * bonus)):.0%} of the tasks did not pick the "
                                      "arm with the highest score"), hint)
    # When scores are tied, tie_noise breaks the tie
    a = call(np.zeros((n, k)), np.full((n, k), 3.0), t, c, noise)
    if a is None:
        return False
    if not np.array_equal(a, np.argmax(noise, axis=1)):
        return report(name, False, tr("所有臂的 Q 与 N 都相同（得分并列）时，应选 argmax(得分 + tie_noise)",
                                      "when every arm has the same Q and N (tied scores), pick argmax(score + tie_noise)"),
                      tr("最后一步是 np.argmax(score + tie_noise, axis=1)：用 tie_noise 随机打破平局",
                         "the last step is np.argmax(score + tie_noise, axis=1): tie_noise breaks ties at random"))
    # Arms never pulled come first: step 0 and step 7
    N0 = N.copy()
    N0[:, 3:] = 0
    for t_ in (0, 7):
        a = call(Q, N0, t_, c, noise)
        if a is None:
            return False
        if not np.all(a >= 3):
            hint = tr("N = 0 的臂得分记为 +∞（score[N == 0] = np.inf），保证没拉过的臂先被试",
                      "give arms with N = 0 a score of +∞ (score[N == 0] = np.inf), so arms never pulled are tried first")
            if t_ == 0:
                hint = tr("第 t 步（从 0 数）用 ln(t + 1)：t = 0 时 ln 0 = −∞，得分成了 NaN；"
                          "再把 N = 0 的臂得分记为 +∞",
                          "step t (counting from 0) uses ln(t + 1): at t = 0, ln 0 = −∞ and the score becomes NaN; "
                          "then give arms with N = 0 a score of +∞")
            return report(name, False, tr(f"t = {t_}、臂 3、4 还没拉过时，每个任务都应先拉它们，实际只有 {np.mean(a >= 3):.0%}",
                                          f"at t = {t_}, with arms 3 and 4 not yet pulled, every task should pull "
                                          f"them first; only {np.mean(a >= 3):.0%} did"), hint)
    return report(name, True)


def _check_update_mean(fn):
    name = tr("增量均值更新 update_mean", "Incremental mean update update_mean")
    rng = np.random.default_rng(2)
    n, k = 8, 3
    Q = rng.normal(0.0, 1.0, (n, k))
    N = rng.integers(1, 6, (n, k)).astype(float)
    rows = np.arange(n)
    a = np.array([0, 1, 2, 0, 1, 2, 0, 1])
    N[0, 0], Q[0, 0] = 0.0, 0.0                  # task 0 pulls arm 0 for the first time: the step size should be 1
    r = rng.normal(0.0, 1.0, n)
    Q0, N0, r0 = Q.copy(), N.copy(), r.copy()
    want_N = N0.copy()
    want_N[rows, a] += 1
    want_Q = Q0.copy()
    want_Q[rows, a] += (r0 - Q0[rows, a]) / want_N[rows, a]
    with np.errstate(divide="ignore", invalid="ignore"):
        ok, ret = safe_call(name, fn, Q, N, rows, a, r)
    if not ok:
        return False
    if np.array_equal(Q, Q0) and np.array_equal(N, N0):
        return report(name, False, tr("Q 和 N 都没有被原地修改", "neither Q nor N was modified in place"),
                      tr("run_bandit 不接收返回值，要直接改传进来的数组：N[rows, a] += 1，再更新 Q[rows, a]",
                         "run_bandit ignores the return value, so modify the arrays passed in directly: "
                         "N[rows, a] += 1, then update Q[rows, a]"))
    if not np.array_equal(r, r0):
        return report(name, False, tr("函数改动了传进来的奖励 r", "the function modified the rewards r that were passed in"),
                      tr("只读 r", "only read r"))
    if not np.array_equal(N, want_N):
        hint = tr("被拉的臂（每个任务一个）次数加 1：N[rows, a] += 1；其余位置不变",
                  "add 1 to the count of the pulled arm (one per task): N[rows, a] += 1; leave everything else unchanged")
        if np.array_equal(N, N0):
            hint = tr("N 没有更新：先 N[rows, a] += 1，Q 的步长用加 1 之后的次数",
                      "N was not updated: first N[rows, a] += 1, and use the count after adding 1 as Q's step size")
        return report(name, False, tr("更新之后的次数 N 不对", "the counts N after the update are wrong"), hint)
    mask = np.ones_like(Q, dtype=bool)
    mask[rows, a] = False
    if not np.allclose(Q[mask], Q0[mask]):
        return report(name, False, tr("没被拉的臂的 Q 也变了", "Q also changed for arms that were not pulled"),
                      tr("只更新 Q[rows, a]（每个任务被拉的那一个臂）",
                         "update only Q[rows, a] (the one arm each task pulled)"))
    if np.allclose(Q, want_Q, atol=1e-12):
        return report(name, True)
    with np.errstate(divide="ignore", invalid="ignore"):
        old_step = Q0[rows, a] + (r0 - Q0[rows, a]) / N0[rows, a]
    got = Q[rows, a]
    if not np.all(np.isfinite(got)) or np.allclose(got[1:], old_step[1:]):
        hint = tr("步长要用加 1 之后的次数：先 N[rows, a] += 1，再 Q[rows, a] += (r − Q[rows, a]) / N[rows, a]（第一次拉时步长是 1）",
                  "the step size must use the count after adding 1: first N[rows, a] += 1, then "
                  "Q[rows, a] += (r − Q[rows, a]) / N[rows, a] (on the first pull the step size is 1)")
    elif np.allclose(got, r0):
        hint = tr("你直接把 Q 换成了新奖励；增量均值只往 r 走 1/N 步",
                  "you replaced Q with the new reward; the incremental mean moves only 1/N of the way toward r")
    else:
        hint = tr("Q[rows, a] += (r − Q[rows, a]) / N[rows, a]，N 是加 1 之后的次数",
                  "Q[rows, a] += (r − Q[rows, a]) / N[rows, a], where N is the count after adding 1")
    return report(name, False, tr(f"更新之后被拉的臂的 Q 不对：期望 {np.round(want_Q[rows, a], 4).tolist()}，"
                                  f"实际 {np.round(got, 4).tolist()}",
                                  f"Q of the pulled arms after the update is wrong: expected "
                                  f"{np.round(want_Q[rows, a], 4).tolist()}, got {np.round(got, 4).tolist()}"), hint)


def bandit_rules(eps_fn, ucb_fn, update_fn):
    """The three small vectorized functions of lecture S1 (they handle many tasks at once; Q and N both have shape
    (number of tasks, number of arms)):
    eps_fn(Q, epsilon, rng, tie_noise) → the arm each task picks, shape (number of tasks,): each task, with
    probability ε, picks uniformly among all arms, otherwise argmax(Q + tie_noise);
    ucb_fn(Q, N, t, c, tie_noise) → for each task argmax(Q + c·sqrt(ln(t + 1)/N) + tie_noise), with a score of +∞
    for arms where N = 0;
    update_fn(Q, N, rows, a, r): in place, add 1 to N[rows, a] and move Q[rows, a] 1/N of the way toward r
    (incremental mean).
    Each of the three functions is checked separately and prints one line; returns True only if all pass."""
    results = [_check_choose_eps_greedy(eps_fn), _check_choose_ucb(ucb_fn), _check_update_mean(update_fn)]
    return all(results)


def bandit_final_reward(eps0, eps01, eps1, ucb):
    """Average reward over the last 100 steps on the 10-armed testbed (averaged over 2000 tasks) for four methods:
    ε = 0, 0.01, 0.1, and UCB with c = 2."""
    name = tr("10 臂测试平台的最终平均奖励", "Final average reward on the 10-armed testbed")
    vals, ok = _floats(name, (eps0, eps01, eps1, ucb), 4)
    if vals is None:
        return ok
    e0, e01, e1, u = vals
    hint = tr("2000 个任务 × 1000 步、样本平均更新、Q 初值 0，取最后 100 步的平均奖励。本机实测（种子 0）："
              "ε = 0 → 1.02，ε = 0.01 → 1.29，ε = 0.1 → 1.37，UCB c = 2 → 1.49；"
              "这个测试平台上能拿到的最好平均奖励约为 E[max q*] ≈ 1.54",
              "2000 tasks × 1000 steps, sample-average updates, Q initialized to 0, average reward over the last "
              "100 steps. Measured on the author's machine (seed 0): ε = 0 → 1.02, ε = 0.01 → 1.29, ε = 0.1 → 1.37, "
              "UCB c = 2 → 1.49; the best average reward achievable on this testbed is about E[max q*] ≈ 1.54")
    bands = [(tr("ε = 0（贪心）", "ε = 0 (greedy)"), e0, 0.90, 1.15), ("ε = 0.01", e01, 1.18, 1.38),
             ("ε = 0.1", e1, 1.30, 1.44), ("UCB c = 2", u, 1.42, 1.56)]
    for label, v, lo, hi in bands:
        if not lo <= v <= hi:
            return report(name, False, tr(f"{label} 应落在 [{lo}, {hi}]，实际 {v:.4f}",
                                          f"{label} should be in [{lo}, {hi}], got {v:.4f}"), hint)
    if not (u > e1 > e0 and e01 > e0):
        return report(name, False,
                      tr(f"排序应为 UCB > ε = 0.1 > ε = 0（且 ε = 0.01 > ε = 0），实际 {u:.3f} / {e1:.3f} / {e01:.3f} / {e0:.3f}",
                         f"the order should be UCB > ε = 0.1 > ε = 0 (and ε = 0.01 > ε = 0), "
                         f"got {u:.3f} / {e1:.3f} / {e01:.3f} / {e0:.3f}"),
                      hint)
    return report(name, True)


# ---------- S1 · Thompson sampling (the Bernoulli 10-armed testbed) ----------
THOMPSON_WIN_PROB = 113 / 126      # P(θ0 > θ1), θ0 ~ Beta(4, 2), θ1 ~ Beta(2, 4): 3 wins 1 loss vs 1 win 3 losses, prior Beta(1, 1)


def _arms(a):
    """Arm indices returned by the learner → 1-D array; returns an empty array if conversion fails (the caller then
    reports the wrong shape)."""
    if a is None:
        return np.array([])
    try:
        return _np(a).reshape(-1)
    except (TypeError, ValueError):
        return np.array([])


def thompson_choose(fn):
    """fn(successes, failures, rng): successes and failures have shape (number of tasks, number of arms) and count
    each arm's successes and failures in each task; returns the arm chosen in each task, shape (number of tasks,).
    Thompson sampling: draw one θ for each arm from its posterior Beta(1 + successes, 1 + failures) and pick the arm
    with the largest draw, so the probability of picking an arm = the posterior probability that "it is the best arm"
    (probability matching)."""
    name = tr("Thompson 采样选臂 thompson_choose", "Thompson sampling arm choice thompson_choose")
    rng = np.random.default_rng(0)
    n = 20000
    # Case 1: arm 0 has 3 successes, 1 failure; arm 1 has 1 success, 3 failures → posteriors Beta(4, 2) vs Beta(2, 4)
    S, F = np.tile([3.0, 1.0], (n, 1)), np.tile([1.0, 3.0], (n, 1))
    S0, F0 = S.copy(), F.copy()
    ok, a = safe_call(name, fn, S, F, rng)
    if not ok:
        return False
    if not (np.array_equal(S, S0) and np.array_equal(F, F0)):
        return report(name, False, tr("函数改动了传进来的成功 / 失败次数",
                                      "the function modified the success / failure counts that were passed in"),
                      tr("选臂只读这两个数组；更新计数是训练循环的事",
                         "choosing an arm only reads these two arrays; updating the counts is the training loop's job"))
    a = _arms(a)
    if a.shape != (n,) or not np.all((a == 0) | (a == 1)):
        return report(name, False, tr(f"{n} 个任务、每个任务 2 个臂时，应返回 {n} 个臂下标（0 或 1），实际形状 {a.shape}",
                                      f"with {n} tasks of 2 arms each, expected {n} arm indices (0 or 1), "
                                      f"got shape {a.shape}"),
                      tr("theta 的形状与 successes 相同 (任务数, 臂数)：对每一行取 argmax，即 np.argmax(theta, axis=1)",
                         "theta has the same shape as successes (number of tasks, number of arms): take the argmax "
                         "of every row, i.e. np.argmax(theta, axis=1)"))
    got = float((a == 0).mean())
    if got > 0.995:
        return report(name, False, tr(f"后验 Beta(4, 2) vs Beta(2, 4) 时几乎总是选臂 0（{got:.3f}）——这是贪心（选后验均值最大的臂），"
                                      "不是 Thompson 采样",
                                      f"with posteriors Beta(4, 2) vs Beta(2, 4) you almost always pick arm 0 "
                                      f"({got:.3f}). That's greedy (picking the arm with the largest posterior mean), "
                                      "not Thompson sampling"),
                      tr("要从每个臂的 Beta 后验里**抽样**一个 θ（rng.beta），再对抽到的 θ 取 argmax；不要用均值",
                         "**sample** one θ from each arm's Beta posterior (rng.beta), then take the argmax of the "
                         "sampled θ; don't use the mean"))
    if abs(got - THOMPSON_WIN_PROB) > 0.02:
        hint = tr("后验是 Beta(1 + 成功数, 1 + 失败数)：第一个参数配成功、第二个配失败，两个都要加先验的 1",
                  "the posterior is Beta(1 + successes, 1 + failures): the first parameter goes with successes, the "
                  "second with failures, and both get the prior's 1 added")
        if abs(got - (1 - THOMPSON_WIN_PROB)) < 0.02:
            hint = tr("成功与失败放反了：rng.beta(1 + successes, 1 + failures)——第一个参数越大，θ 越接近 1",
                      "successes and failures are swapped: rng.beta(1 + successes, 1 + failures); the larger the "
                      "first parameter, the closer θ is to 1")
        elif abs(got - 0.95) < 0.02:
            hint = tr("漏了先验的 1：后验是 Beta(1 + 成功数, 1 + 失败数)，不是 Beta(成功数, 失败数)（没拉过的臂还会让 rng.beta 报错）",
                      "you left out the prior's 1: the posterior is Beta(1 + successes, 1 + failures), not "
                      "Beta(successes, failures) (and arms never pulled would make rng.beta raise an error)")
        elif abs(got - 0.5) < 0.03:
            hint = tr("两个臂被选中的机会几乎相同：抽样时有没有用到 successes 与 failures？",
                      "the two arms are picked almost equally often: did your sampling use successes and failures?")
        return report(name, False, tr(f"臂 0 三成一败、臂 1 一成三败时，选臂 0 的比例应 ≈ P(θ0 > θ1)（约 0.90），实际 {got:.3f}",
                                      f"with arm 0 at 3 wins 1 loss and arm 1 at 1 win 3 losses, the fraction picking "
                                      f"arm 0 should be ≈ P(θ0 > θ1) (about 0.90), got {got:.3f}"), hint)
    # Case 2: none of the 4 arms has been pulled → identical posteriors, pick uniformly
    Z = np.zeros((n, 4))
    ok, a = safe_call(name, fn, Z, Z.copy(), rng)
    if not ok:
        return False
    a = _arms(a)
    if a.shape != (n,) or not np.all(np.isin(a, [0, 1, 2, 3])):
        return report(name, False, tr(f"4 个臂时应返回 {n} 个 0–3 之间的臂下标，实际形状 {a.shape}",
                                      f"with 4 arms, expected {n} arm indices between 0 and 3, got shape {a.shape}"))
    freq = np.bincount(a.astype(int), minlength=4) / n
    if np.abs(freq - 0.25).max() > 0.02:
        return report(name, False, tr(f"4 个都没拉过的臂后验相同，应被均匀选中（各约 0.25），实际 {np.round(freq, 3)}",
                                      f"4 arms that were never pulled have identical posteriors and should be picked "
                                      f"uniformly (about 0.25 each), got {np.round(freq, 3)}"),
                      tr("从 Beta(1, 1) 里各抽一个 θ 再取 argmax，四个臂的机会均等；如果总是选第一个，说明没有抽样",
                         "draw one θ for each arm from Beta(1, 1) and take the argmax, so all four arms have equal "
                         "chances; if you always pick the first one, you are not sampling"))
    return report(name, True)


def bernoulli_bandit_regret(eps01, ucb1, thompson):
    """Cumulative expected regret over 1000 steps on the Bernoulli 10-armed testbed (q*(a) ~ U(0, 1), 2000 tasks ×
    1000 steps), averaged over 5 sets of tasks (seeds 0–4): ε = 0.1, UCB1 (c = √2), and Thompson sampling."""
    name = tr("伯努利 10 臂测试平台的累计遗憾", "Cumulative regret on the Bernoulli 10-armed testbed")
    vals, ok = _floats(name, (eps01, ucb1, thompson), 3)
    if vals is None:
        return ok
    e, u, t = vals
    hint = tr("2000 个任务 × 1000 步，传入 5 组任务（种子 0–4）1000 步累计期望遗憾的平均。本机实测："
              "ε = 0.1 → 68.2 ± 0.7，UCB1（c = √2）→ 130.3 ± 0.4，Thompson → 28.2 ± 0.2",
              "2000 tasks × 1000 steps; pass the cumulative expected regret over 1000 steps, averaged over 5 sets of "
              "tasks (seeds 0–4). Measured on the author's machine: ε = 0.1 → 68.2 ± 0.7, UCB1 (c = √2) → "
              "130.3 ± 0.4, Thompson → 28.2 ± 0.2")
    if 170 <= u <= 190:
        return report(name, False, tr(f"UCB1 应落在 [120, 140]，实际 {u:.1f}", f"UCB1 should be in [120, 140], got {u:.1f}"),
                      tr("这正是把讲义 S1 高斯平台上的 c = 2 搬过来的结果（本机 179.9）。c = 2 是给方差 1 的奖励定的；"
                         "0/1 奖励这里用 [0, 1] 奖励的常用值 c = √2——探索系数要按奖励尺度调",
                         "this is exactly what you get by reusing c = 2 from the Gaussian testbed of lecture S1 (179.9 "
                         "on the author's machine). c = 2 was chosen for rewards with variance 1; for 0/1 rewards we "
                         "use c = √2, the usual value for rewards in [0, 1]. The exploration coefficient has to be "
                         "tuned to the reward scale"))
    bands = [("ε = 0.1", e, 60, 76, tr("ε-greedy 用样本平均更新 Q、Q 初值 0、平局随机打破",
                                       "ε-greedy updates Q with sample averages, Q starts at 0, ties are broken at random")),
             (tr("UCB1（c = √2）", "UCB1 (c = √2)"), u, 120, 140,
              tr("UCB 得分 Q + c·sqrt(ln(t + 1) / N)，没拉过的臂得分 +∞，c = √2",
                 "UCB score Q + c·sqrt(ln(t + 1) / N), arms never pulled score +∞, c = √2")),
             ("Thompson", t, 24, 33, tr("Thompson 偏离时先查：后验 Beta(1 + 成功, 1 + 失败)、失败数 = N − S、每一步都重新抽样"
                                        "（先用 ck.thompson_choose 单独检查选臂函数）",
                                        "if Thompson is off, check first: posterior Beta(1 + successes, 1 + failures), "
                                        "failures = N − S, a fresh sample at every step (check the arm-choice "
                                        "function on its own with ck.thompson_choose first)"))]
    for label, v, lo, hi, h in bands:
        if not lo <= v <= hi:
            return report(name, False, tr(f"{label} 应落在 [{lo}, {hi}]，实际 {v:.1f}",
                                          f"{label} should be in [{lo}, {hi}], got {v:.1f}"),
                          tr(f"{h}。{hint}", f"{h}. {hint}"))
    return report(name, t < e < u, tr(f"排序应为 Thompson < ε = 0.1 < UCB1，实际 {t:.1f} / {e:.1f} / {u:.1f}",
                                      f"the order should be Thompson < ε = 0.1 < UCB1, got {t:.1f} / {e:.1f} / {u:.1f}"),
                  hint)


def beta_win_probability(p):
    """Exercise E7: a sampling estimate (10⁶ pairs of samples) of P(θ0 > θ1) when arm 0 has 3 wins 1 loss, arm 1 has
    1 win 3 losses, and the prior is Beta(1, 1)."""
    name = tr("E7 · 后验下臂 0 比臂 1 好的概率", "E7 · Posterior probability that arm 0 beats arm 1")
    vals, ok = _floats(name, (p,), 1)
    if vals is None:
        return ok
    v = vals[0]
    if abs(v - THOMPSON_WIN_PROB) <= 0.005:
        return report(name, True)
    hint = tr("臂 0 的后验是 Beta(1 + 3, 1 + 1)，臂 1 是 Beta(1 + 1, 1 + 3)；各抽 10⁶ 个样本，估计 = (θ0 样本 > θ1 样本) 的比例",
              "arm 0's posterior is Beta(1 + 3, 1 + 1) and arm 1's is Beta(1 + 1, 1 + 3); draw 10⁶ samples from "
              "each, estimate = the fraction of (θ0 sample > θ1 sample)")
    if abs(v - (1 - THOMPSON_WIN_PROB)) < 0.01:
        hint = tr("成功与失败放反了（或者算的是 P(θ1 > θ0)）：Beta 的第一个参数配成功",
                  "successes and failures are swapped (or you computed P(θ1 > θ0)): Beta's first parameter goes "
                  "with successes")
    elif abs(v - 0.95) < 0.01:
        hint = tr("漏了先验的 1：后验是 Beta(1 + 成功, 1 + 失败) = Beta(4, 2) 与 Beta(2, 4)",
                  "you left out the prior's 1: the posteriors are Beta(1 + successes, 1 + failures) = Beta(4, 2) "
                  "and Beta(2, 4)")
    elif v > 0.999:
        hint = tr("比较的是两个后验的均值（2/3 > 1/3，永远为真）；要从两个后验里各抽样，逐对比较",
                  "you compared the two posterior means (2/3 > 1/3, always true); draw samples from both posteriors "
                  "and compare them pair by pair")
    elif abs(v - 0.5) < 0.01:
        hint = tr("两个臂用了同一个后验？", "did both arms use the same posterior?")
    elif not 0.0 <= v <= 1.0:
        hint = tr("概率应在 0 与 1 之间：(样本0 > 样本1).mean()",
                  "a probability must be between 0 and 1: (samples0 > samples1).mean()")
    return report(name, False, tr(f"估计值 {v:.4f} 与精确值相差太多（10⁶ 个样本时抽样误差约 0.0003）",
                                  f"the estimate {v:.4f} is too far from the exact value (with 10⁶ samples the "
                                  "sampling error is about 0.0003)"), hint)


# ---------- S2 · MDPs and Q-learning ----------
def _bellman_guess(fn, Q0, cases):
    """When the updated value is wrong, guess which common mistake it is. Rerun the learner's function on **all**
    cases and give the matching hint only if every case agrees with one wrong formula: a single case can fit several
    mistakes at once (with only 2 actions, Q[s', a] is either the max or the min)."""
    got = []
    for s, a, r, s2, term, alpha, gamma in cases:
        Q = Q0.copy()
        try:
            ret = fn(Q, s, a, r, s2, term, alpha, gamma)
        except Exception:  # noqa: BLE001  (errors were already reported by the main loop)
            return None
        table = Q
        if ret is not None and np.array_equal(Q, Q0):
            try:
                arr = _np(ret)
            except (TypeError, ValueError):
                arr = None
            if arr is not None and arr.shape == Q0.shape:
                table = arr
        got.append(float(table[s, a]))

    def step(s, a, alpha, target):
        return Q0[s, a] + alpha * (target - Q0[s, a])

    mistakes = [
        (lambda s, a, r, s2, term, al, g: step(s, a, al, r + g * Q0[s2].max()),
         tr("terminated 为 True 时没有明天：目标就是 r，不再加 γ · max Q[s']",
            "when terminated is True there is no tomorrow: the target is just r, without adding γ · max Q[s']")),
        (lambda s, a, r, s2, term, al, g: step(s, a, al, r if term else r + g * Q0[s2, a]),
         tr("用了 Q[s', a]（同一个动作）；Q-learning 的目标取下一状态里**最好**的动作：Q[s'].max()",
            "you used Q[s', a] (the same action); Q-learning's target takes the **best** action in the next state: "
            "Q[s'].max()")),
        (lambda s, a, r, s2, term, al, g: step(s, a, al, r if term else r + g * Q0[s2].min()),
         tr("用了 min；应该是 max", "you used min; it should be max")),
        (lambda s, a, r, s2, term, al, g: r if term else r + g * Q0[s2].max(),
         tr("直接把目标赋给了 Q[s, a]，忘了学习率 α：Q[s, a] += α · (目标 − Q[s, a])",
            "you assigned the target straight to Q[s, a] and forgot the learning rate α: "
            "Q[s, a] += α · (target − Q[s, a])")),
        (lambda s, a, r, s2, term, al, g: step(s, a, al, r if term else r + Q0[s2].max()),
         tr("忘了折扣 γ：目标 = r + γ · max Q[s']", "you forgot the discount γ: target = r + γ · max Q[s']")),
        (lambda s, a, r, s2, term, al, g: step(s, a, al, r if term else r + g * Q0[s].max()),
         tr("用了当前状态 s 的 max；目标里的 max 取的是**下一状态** s' 的那一行",
            "you used the max over the current state s; the max in the target is over the row of the **next state** s'")),
    ]
    for f, hint in mistakes:
        if all(abs(v - f(*case)) < 1e-9 for v, case in zip(got, cases)):
            return hint
    return None


def bellman_update(fn):
    """fn(Q, s, a, r, s_next, terminated, alpha, gamma): update Q[s, a] in place and return the updated value.
    target = r + γ · max_a' Q[s_next, a']; when terminated is True, target = r (there is no "tomorrow" after the end)."""
    name = tr("Q-learning 的一步 Bellman 更新", "One Bellman update of Q-learning")
    Q0 = np.array([[0.0, 0.5],
                   [1.0, 2.0],
                   [-0.5, 0.25]])
    cases = [  # (s, a, r, s_next, terminated, alpha, gamma)
        (0, 0, 1.0, 1, False, 0.5, 0.9),
        (2, 0, 0.0, 1, False, 0.1, 0.99),
        (1, 0, 0.0, 2, True, 0.5, 0.9),
        (1, 1, -1.0, 0, False, 1.0, 0.5),
    ]
    for s, a, r, s2, term, alpha, gamma in cases:
        Q = Q0.copy()
        ok, ret = safe_call(name, fn, Q, s, a, r, s2, term, alpha, gamma)
        if not ok:
            return False
        target = r if term else r + gamma * Q0[s2].max()
        want = Q0[s, a] + alpha * (target - Q0[s, a])
        desc = tr(f"Q[{s}, {a}] = {Q0[s, a]}，r = {r}，s' = {s2}，terminated = {term}，α = {alpha}，γ = {gamma}",
                  f"Q[{s}, {a}] = {Q0[s, a]}, r = {r}, s' = {s2}, terminated = {term}, α = {alpha}, γ = {gamma}")
        ret_arr = None
        if ret is not None:
            try:
                ret_arr = _np(ret)
            except (TypeError, ValueError):
                return report(name, False, tr("返回值应是更新后的 Q[s, a]（一个数）",
                                              "the return value should be the updated Q[s, a] (a number)"),
                              tr("最后 return Q[s, a]", "end with return Q[s, a]"))
        table = Q
        if ret_arr is not None and ret_arr.shape == Q0.shape and np.array_equal(Q, Q0):
            table = ret_arr                     # returned a new table instead of updating in place: check its values too
        mask = np.ones_like(Q0, dtype=bool)
        mask[s, a] = False
        if not np.allclose(table[mask], Q0[mask]):
            return report(name, False, tr(f"{desc}：除了 Q[s, a] 之外，表里的其他格也被改了",
                                          f"{desc}: cells of the table other than Q[s, a] were changed too"),
                          tr("一次更新只改 Q[s, a] 这一格", "one update changes only the cell Q[s, a]"))
        got = table[s, a]
        if abs(got - Q0[s, a]) < 1e-12 and abs(want - Q0[s, a]) > 1e-12:
            if ret_arr is not None and ret_arr.size == 1 and abs(float(ret_arr) - want) < 1e-9:
                return report(name, False, tr(f"{desc}：返回值对了，但 Q 表本身没有被更新",
                                              f"{desc}: the return value is right, but the Q table itself was not updated"),
                              tr("要原地修改：Q[s, a] = Q[s, a] + alpha * (target - Q[s, a])，再 return Q[s, a]",
                                 "modify it in place: Q[s, a] = Q[s, a] + alpha * (target - Q[s, a]), then return Q[s, a]"))
            return report(name, False, tr(f"{desc}：Q[s, a] 没有变化", f"{desc}: Q[s, a] did not change"),
                          tr("要原地修改 Q[s, a]", "modify Q[s, a] in place"))
        if abs(got - want) > 1e-9:
            return report(name, False, tr(f"{desc}：期望新值 {want:.4f}，实际 {got:.4f}",
                                          f"{desc}: expected new value {want:.4f}, got {got:.4f}"),
                          _bellman_guess(fn, Q0, cases)
                          or tr("目标 = r + γ · max Q[s']（终止时 = r）；新值 = 旧值 + α · (目标 − 旧值)",
                                "target = r + γ · max Q[s'] (= r when terminated); "
                                "new value = old value + α · (target − old value)"))
        if ret_arr is not None and ret_arr.size == 1 and abs(float(ret_arr) - want) > 1e-9:
            return report(name, False, tr(f"{desc}：Q 表更新对了，但返回值 {float(ret_arr):.4f} 不是更新后的 Q[s, a]",
                                          f"{desc}: the Q table was updated correctly, but the return value "
                                          f"{float(ret_arr):.4f} is not the updated Q[s, a]"),
                          tr("最后 return Q[s, a]", "end with return Q[s, a]"))
    return report(name, True)


def frozenlake_success(rate, slippery=False):
    """Success rate of the greedy policy on FrozenLake 4×4. slippery=False: non-slippery ice (the HF Unit 2 setup);
    slippery=True: slippery ice, lr 0.1 (theoretical ceiling about 0.73, see the hint below)."""
    if not slippery:
        return _in_range(tr("FrozenLake（不滑）贪心策略成功率", "FrozenLake (non-slippery) greedy-policy success rate"),
                         rate, 0.95, 1.0,
                         tr("HF Unit 2 超参数：10000 回合、lr 0.7、γ 0.95、max_steps 99、ε 从 1.0 按 "
                            "exp(−0.0005·回合) 衰减到 0.05。不滑冰面上训练好的贪心策略应每次都到终点（本机 5/5 个种子 1.00）。"
                            "接近 0 时先查：argmax 平局有没有随机打破（Q 表全 0 时 np.argmax 永远选 0 = 向左）",
                            "HF Unit 2 hyperparameters: 10000 episodes, lr 0.7, γ 0.95, max_steps 99, ε decays from 1.0 "
                            "to 0.05 as exp(−0.0005·episode). On non-slippery ice a trained greedy policy should reach "
                            "the goal every time (1.00 for 5/5 seeds on the author's machine). If you get close to 0, "
                            "check first whether argmax ties are broken at random (when the Q table is all 0, "
                            "np.argmax always picks 0 = left)"))
    return _in_range(tr("FrozenLake（滑）贪心策略成功率", "FrozenLake (slippery) greedy-policy success rate"),
                     rate, 0.50, 0.77,
                     tr("滑冰面、lr 0.1、10000 回合：本机 5 个种子各 0.40–0.72、均值约 0.61。"
                        "γ = 0.95 的最优策略在 99 步内的成功率是 0.728（100 步 0.730；讲义 S2 末尾用价值迭代精确算出），"
                        "所以超过 0.77 说明评估的环境或步数上限不对"
                        "（例如评估时用了不滑的冰面、或者去掉了 99 步的上限）；"
                        "明显偏低时检查评估是否还在探索（评估要用纯贪心策略，本机评估时保留 ε = 0.1 会从约 0.61 降到约 0.35）、"
                        "是否把训练回合也算了进去，以及学习率是否过大（随机转移下 lr 0.7 太大）",
                        "slippery ice, lr 0.1, 10000 episodes: on the author's machine the 5 seeds give 0.40–0.72 each, "
                        "mean about 0.61. The optimal policy for γ = 0.95 succeeds within 99 steps with probability "
                        "0.728 (0.730 within 100 steps; computed exactly with value iteration at the end of lecture "
                        "S2), so a value above 0.77 means the evaluation environment or step limit is wrong (e.g. "
                        "you evaluated on non-slippery ice, or removed the 99-step limit). If it's clearly too low, "
                        "check whether the evaluation still explores (evaluate with the purely greedy policy; on the "
                        "author's machine keeping ε = 0.1 during evaluation drops it from about 0.61 to about 0.35), "
                        "whether you counted the training episodes too, and whether the learning rate is too large "
                        "(lr 0.7 is too large with random transitions)"))


def argmax_random_tiebreak(fn):
    """fn(values, rng): return the index of the maximum; when several entries tie for the maximum, pick uniformly at
    random among them."""
    name = tr("随机打破平局的 argmax", "argmax with random tie-breaking")
    rng = np.random.default_rng(0)
    cases = [np.zeros(4), np.array([1.0, 3.0, 3.0, 0.0]), np.array([5.0, 1.0, 2.0]),
             np.array([-1.0, -1.0, -3.0]), np.array([0.2, 0.7, 0.1, 0.7, 0.7])]
    for vals in cases:
        before = vals.copy()
        n = 4000
        c = np.zeros(len(vals))
        for _ in range(n):
            ok, i = safe_call(name, fn, vals, rng)
            if not ok:
                return False
            try:
                i = int(i)
            except (TypeError, ValueError):
                return report(name, False, tr(f"应返回一个下标（整数），实际是 {type(i).__name__}",
                                              f"expected an index (an integer) to be returned, got {type(i).__name__}"))
            if not 0 <= i < len(vals):
                return report(name, False, tr(f"返回的下标 {i} 越界（长度 {len(vals)}）",
                                              f"the returned index {i} is out of range (length {len(vals)})"))
            c[i] += 1
        if not np.array_equal(vals, before):
            return report(name, False, tr("函数改动了传进来的数组", "the function modified the array that was passed in"),
                          tr("只读，不要原地修改", "only read it; don't modify it in place"))
        winners = np.flatnonzero(vals == vals.max())
        freq = c / n
        if freq[np.setdiff1d(np.arange(len(vals)), winners)].sum() > 0:
            return report(name, False, tr(f"输入 {vals.tolist()}：选到了不是最大值的位置",
                                          f"input {vals.tolist()}: picked a position that is not a maximum"),
                          tr("只能在最大值所在的位置里随机：np.flatnonzero(values == values.max())",
                             "choose at random only among the positions of the maximum: "
                             "np.flatnonzero(values == values.max())"))
        if len(winners) > 1:
            if freq[winners[0]] == 1.0:
                return report(name, False, tr(f"输入 {vals.tolist()}：平局时你总是返回第一个最大值（下标 {winners[0]}）",
                                              f"input {vals.tolist()}: on a tie you always return the first maximum "
                                              f"(index {winners[0]})"),
                              tr("这正是 np.argmax 的行为——FrozenLake 里 Q 表全 0 时它永远选 0（向左）。"
                                 "要在所有最大值里均匀随机选：rng.choice(np.flatnonzero(values == values.max()))",
                                 "that's exactly how np.argmax behaves: in FrozenLake, when the Q table is all 0, it "
                                 "always picks 0 (left). Pick uniformly at random among all maxima: "
                                 "rng.choice(np.flatnonzero(values == values.max()))"))
            if np.abs(freq[winners] - 1 / len(winners)).max() > 0.04:
                return report(name, False,
                              tr(f"输入 {vals.tolist()}：{len(winners)} 个最大值应各约 {1 / len(winners):.0%}，"
                                 f"实际 {np.round(freq[winners], 3)}",
                                 f"input {vals.tolist()}: each of the {len(winners)} maxima should get about "
                                 f"{1 / len(winners):.0%}, got {np.round(freq[winners], 3)}"),
                              tr("要**均匀**随机：rng.choice(候选下标)", "it must be **uniformly** random: "
                                                                    "rng.choice(candidate indices)"))
    return report(name, True)


# ---------- S2 · Value iteration: the positive control for Q-learning ----------
def _two_rooms():
    """A small MDP built for this course (same format as Gymnasium's env.unwrapped.P): state 0 = hallway, 1 = doorway;
    action 0 = stay, 1 = move forward.
    Hallway, stay: +0.05, stays in the hallway; hallway, forward: 0.8 to the doorway, 0.2 stays in the hallway, reward 0;
    doorway, stay: +0, stays in the doorway; doorway, forward: +1, the episode ends (terminated=True, next state
    written as 0, specifically to check "no γV(s') is added after termination")."""
    return {0: {0: [(1.0, 0, 0.05, False)], 1: [(0.8, 1, 0.0, False), (0.2, 0, 0.0, False)]},
            1: {0: [(1.0, 1, 0.0, False)], 1: [(1.0, 0, 1.0, True)]}}


def _two_rooms_solution(gamma):
    """Closed form: doorway V1 = max(γ·V1, 1) = 1; hallway "forward" V0 = 0.8γ·V1 / (1 − 0.2γ), "stay"
    0.05 / (1 − γ). For γ = 0.9 and 0.5 the optimal action is "forward" in both cases (used only to check that the
    backup is written correctly)."""
    v1 = 1.0
    return np.array([max(0.8 * gamma * v1 / (1 - 0.2 * gamma), 0.05 / (1 - gamma)), v1])


def _model_arrays(P, n_states, n_actions):
    """Same as the lecture's model_arrays: R[s, a] = Σ p·r (expected immediate reward); C[s, a, s'] = probability of
    reaching s' without the episode ending (terminated transitions don't go into C, so no γ·V(s') is added after
    termination)."""
    R, C = np.zeros((n_states, n_actions)), np.zeros((n_states, n_actions, n_states))
    for s in range(n_states):
        for a in range(n_actions):
            for p, s2, r, done in P[s][a]:
                R[s, a] += p * r
                if not done:
                    C[s, a, s2] += p
    return R, C


def _ref_bellman_optimal_values(R, C, gamma, tol=1e-10, variant="ok", max_sweeps=10_000):
    """Reference implementation plus a few common wrong versions (used only to pick hints)."""
    V = np.zeros(R.shape[0])
    Q = np.zeros_like(R)
    for sweep in range(1, max_sweeps + 1):
        if variant == "current_state":                     # uses the current state's V(s) instead of the next state's V(s')
            Q = R + gamma * C.sum(axis=2) * V[:, None]
        else:
            Q = R + gamma * np.einsum("ijk,k->ij", C, V)
        V_new = Q.mean(axis=1) if variant == "mean" else Q.max(axis=1)
        if np.max(np.abs(V_new - V)) < tol:
            return V_new, Q, sweep
        V = V_new
    return V, Q, max_sweeps


def _vi_output(name, out, n_states, n_actions):
    """Unpack (V, Q, number of sweeps) and check the shapes; if something is wrong, return (None, report result)."""
    try:
        V, Q, sweeps = out
    except (TypeError, ValueError):
        return None, report(name, False, tr("应返回三个值 (V, Q, 扫描次数)", "expected three return values (V, Q, number of sweeps)"),
                            tr("停止时 return V_new, Q, sweeps", "when you stop, return V_new, Q, sweeps"))
    try:
        V, Q, sweeps = _np(V), _np(Q), int(sweeps)
    except (TypeError, ValueError):
        return None, report(name, False, tr("V、Q 应是数组，扫描次数应是整数",
                                            "V and Q should be arrays, and the number of sweeps an integer"))
    if V.shape != (n_states,) or Q.shape != (n_states, n_actions):
        return None, report(name, False, tr(f"V 的形状应为 (状态数,) = ({n_states},)、Q 为 (状态数, 动作数) = ({n_states}, {n_actions})，"
                                            f"实际 {V.shape}、{Q.shape}",
                                            f"V should have shape (number of states,) = ({n_states},) and Q shape "
                                            f"(number of states, number of actions) = ({n_states}, {n_actions}), "
                                            f"got {V.shape} and {Q.shape}"),
                            tr("Q 与 R 同形状 (状态数, 动作数)；V 是对动作（axis=1）取 max",
                               "Q has the same shape as R (number of states, number of actions); V is the max over "
                               "actions (axis=1)"))
    if not (np.all(np.isfinite(V)) and np.all(np.isfinite(Q))):
        return None, report(name, False, tr("V 或 Q 里有非有限数（发散了？）", "V or Q contains non-finite numbers (did it diverge?)"),
                            tr("别忘了乘 γ；0 ≤ γ < 1 时价值迭代一定收敛",
                               "don't forget to multiply by γ; with 0 ≤ γ < 1 value iteration always converges"))
    return (V, Q, sweeps), True


def _vi_consistent(name, V, Q):
    if np.allclose(Q.max(axis=1), V, atol=1e-6):
        return True
    return report(name, False, tr("V 的数值对了，但返回的 Q 与它对不上：应有 V(s) = max_a Q(s, a)",
                                  "the values of V are right, but the returned Q doesn't match them: "
                                  "V(s) = max_a Q(s, a) should hold"),
                  tr("返回的 V 与 Q 要来自同一次扫描：V_new = Q.max(axis=1)，停止时 return V_new, Q, sweeps",
                     "the returned V and Q must come from the same sweep: V_new = Q.max(axis=1), and when you stop, "
                     "return V_new, Q, sweeps"))


def _call_vi(name, fn, P, n_states, n_actions, gamma):
    """Run model_arrays on P and hand the arrays to the learner's function; check that R and C were not modified.
    Returns ((V, Q, number of sweeps), True) or (None, result)."""
    R, C = _model_arrays(P, n_states, n_actions)
    R0, C0 = R.copy(), C.copy()
    ok, out = safe_call(name, fn, R, C, gamma, 1e-10)
    if not ok:
        return None, False
    if not (np.array_equal(R, R0) and np.array_equal(C, C0)):
        return None, report(name, False, tr("函数改动了传进来的 R 或 C", "the function modified the R or C that was passed in"),
                            tr("价值迭代只读 R、C；每一遍算出新的 Q 与 V_new",
                               "value iteration only reads R and C; each sweep computes a new Q and V_new"))
    return _vi_output(name, out, n_states, n_actions)


def bellman_optimal_values(fn):
    """fn(R, C, gamma, tol) → (V, Q, number of sweeps). R and C are the outputs of the lecture's model_arrays:
    R[s, a] = expected immediate reward, C[s, a, s'] = probability of reaching s' without the episode ending
    (terminated transitions are not in C).
    Backup Q(s, a) = R[s, a] + γ·Σ_s' C[s, a, s']·V(s'), V(s) = max_a Q(s, a); stop when max|V_new − V| < tol.
    The check runs model_arrays on P and passes the arrays: first against the closed form on the course's own small
    "two rooms" MDP (γ = 0.9, 0.5; "forward" in the doorway gives +1 and ends the episode, so its value should be
    exactly 1, because terminated transitions don't bootstrap), then against V*(start) and the number of sweeps on
    slippery ice for FrozenLake 4×4 (γ = 0.95, slippery and non-slippery)."""
    name = tr("价值迭代 bellman_optimal_values", "Value iteration bellman_optimal_values")
    P = _two_rooms()
    for gamma in (0.9, 0.5):
        res, ok = _call_vi(name, fn, P, 2, 2, gamma)
        if res is None:
            return ok
        V, Q, _ = res
        want = _two_rooms_solution(gamma)
        if np.allclose(V, want, atol=1e-6):
            if _vi_consistent(name, V, Q) is not True:
                return False
            continue
        R, C = _model_arrays(P, 2, 2)
        hint = tr("备份：Q(s, a) = R[s, a] + γ·Σ_s' C[s, a, s']·V(s')，V(s) = max_a Q(s, a)；"
                  "停止条件：这一遍与上一遍 V 的最大变化 < tol",
                  "backup: Q(s, a) = R[s, a] + γ·Σ_s' C[s, a, s']·V(s'), V(s) = max_a Q(s, a); stopping rule: the "
                  "largest change in V between this sweep and the previous one < tol")
        guesses = [("current_state", tr("Σ_s' C[s, a, s']·V(s') 里用的是**下一状态** s' 的价值：对 C 的最后一维（s'）和 V 相乘再求和",
                                        "Σ_s' C[s, a, s']·V(s') uses the value of the **next state** s': multiply the "
                                        "last axis of C (s') by V and sum")),
                   ("mean", tr("你对动作取了平均（那是'均匀随机策略'的价值）；最优价值要对动作取 max",
                               "you averaged over actions (that is the value of the 'uniformly random policy'); the "
                               "optimal value takes the max over actions"))]
        for variant, h in guesses:
            if np.allclose(V, _ref_bellman_optimal_values(R, C, gamma, variant=variant)[0], atol=1e-4):
                hint = h
                break
        else:
            if np.allclose(V, want, atol=1e-2):
                hint = tr("数值接近但精度不够：停止条件要用传进来的 tol（这里是 1e-10），不要写死别的值（比如 1e-3）",
                          "the values are close but not precise enough: the stopping rule must use the tol that is "
                          "passed in (here 1e-10); don't hard-code another value (such as 1e-3)")
        return report(name, False, tr(f"自造小 MDP（走廊 → 门口，γ = {gamma}）：期望 V = {np.round(want, 6).tolist()}，"
                                      f"实际 {np.round(V, 6).tolist()}",
                                      f"the course's small MDP (hallway → doorway, γ = {gamma}): expected "
                                      f"V = {np.round(want, 6).tolist()}, got {np.round(V, 6).tolist()}"), hint)
    import gymnasium as gym
    for slippery in (False, True):
        env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=slippery)
        res, ok = _call_vi(name, fn, env.unwrapped.P, 16, 4, 0.95)
        if res is None:
            return ok
        V, Q, sweeps = res
        label = tr("滑", "slippery") if slippery else tr("不滑", "non-slippery")
        v0 = FROZENLAKE_V0[slippery]
        if abs(V[0] - v0) > 1e-4:
            return report(name, False, tr(f"FrozenLake 4×4（{label}，γ = 0.95）起点的 V* 应为 {v0:.6f}，实际 {V[0]:.6f}",
                                          f"on FrozenLake 4×4 ({label}, γ = 0.95) V* of the start state should be "
                                          f"{v0:.6f}, got {V[0]:.6f}"),
                          tr("Σ_s' C[s, a, s']·V(s') 要对**所有**下一状态求和（滑冰面每个动作有 3 个可能的结果）；"
                             "停止条件用传进来的 tol",
                             "Σ_s' C[s, a, s']·V(s') must sum over **all** next states (on slippery ice each action "
                             "has 3 possible outcomes); the stopping rule uses the tol that is passed in"))
        if _vi_consistent(name, V, Q) is not True:
            return False
        if slippery and not 150 <= sweeps <= 400:
            return report(name, False, tr(f"滑冰面 tol = 1e-10 时本机需要 241 次扫描，实际 {sweeps}",
                                          f"on slippery ice with tol = 1e-10 the author's machine needs 241 sweeps, "
                                          f"got {sweeps}"),
                          tr("停止条件：这一遍与上一遍 V 的最大变化 < tol；每扫描一遍（所有状态备份一次）计数加 1",
                             "stopping rule: the largest change in V between this sweep and the previous one < tol; "
                             "add 1 to the count for every sweep (one backup of every state)"))
    return report(name, True)


def greedy_as_policy(fn):
    """fn(Q) → a probability table pi with the same shape as Q: each row splits the probability equally among the
    actions tied for the maximum, 0 elsewhere (the same policy as the "random tie-breaking" of the lecture's
    greedy_policy)."""
    name = tr("贪心策略写成概率表 greedy_as_policy", "Greedy policy as a probability table greedy_as_policy")
    Q = np.array([[0.0, 0.0, 0.0, 0.0],
                  [0.1, 0.5, 0.5, 0.2],
                  [1.0, 0.2, 0.3, 0.0],
                  [-1.0, -2.0, -1.0, -1.0],
                  [0.3, 0.1, 0.2, 0.3]])
    Q_before = Q.copy()
    best = (Q == Q.max(axis=1, keepdims=True)).astype(float)
    want = best / best.sum(axis=1, keepdims=True)
    ok, pi = safe_call(name, fn, Q)
    if not ok:
        return False
    if not np.array_equal(Q, Q_before):
        return report(name, False, tr("函数改动了传进来的 Q", "the function modified the Q that was passed in"),
                      tr("只读 Q，新建一张概率表返回", "only read Q; build a new probability table and return it"))
    if pi is None:
        return report(name, False, tr("函数没有返回值（返回了 None）", "the function returned nothing (it returned None)"),
                      tr("最后 return 概率表", "end with return <the probability table>"))
    try:
        pi = _np(pi)
    except (TypeError, ValueError):
        return report(name, False, tr(f"应返回一个与 Q 同形状的数组，实际是 {type(pi).__name__}",
                                      f"expected an array with the same shape as Q, got {type(pi).__name__}"))
    if pi.shape != Q.shape:
        return report(name, False, tr(f"应返回与 Q 同形状 {Q.shape} 的概率表，实际 {pi.shape}",
                                      f"expected a probability table with the same shape as Q {Q.shape}, got {pi.shape}"),
                      tr("每一行对应一个状态、每一列对应一个动作", "each row is a state and each column an action"))
    if np.allclose(pi, want):
        return report(name, True)
    if np.allclose(pi, np.eye(Q.shape[1])[Q.argmax(axis=1)]):
        hint = tr("并列时只给了第一个动作（np.argmax 的行为）——讲义的贪心策略在并列最大的动作之间均匀随机选，"
                  "所以要平分：best = (Q == Q.max(axis=1, keepdims=True))，再按行除以并列的个数",
                  "on a tie you gave everything to the first action (np.argmax's behavior). The lecture's greedy "
                  "policy picks uniformly at random among the actions tied for the maximum, so split the probability "
                  "equally: best = (Q == Q.max(axis=1, keepdims=True)), then divide each row by the number of ties")
    elif np.allclose(pi, best):
        hint = tr("每一行要除以并列的个数，概率之和才是 1：best / best.sum(axis=1, keepdims=True)",
                  "divide each row by the number of ties so the probabilities sum to 1: "
                  "best / best.sum(axis=1, keepdims=True)")
    elif np.allclose(pi.sum(axis=1), 1) and pi.min() > 0:
        hint = tr("非最大的动作概率应为 0——贪心策略不会选它们（你也许用了 softmax）",
                  "actions that are not the maximum should have probability 0, because a greedy policy never picks "
                  "them (maybe you used softmax)")
    elif not np.allclose(pi.sum(axis=1), 1):
        hint = tr(f"每一行的概率之和应为 1，实际 {np.round(pi.sum(axis=1), 3).tolist()}",
                  f"the probabilities in each row should sum to 1, got {np.round(pi.sum(axis=1), 3).tolist()}")
    else:
        hint = tr("best = (Q == Q.max(axis=1, keepdims=True)).astype(float)；pi = best / best.sum(axis=1, keepdims=True)",
                  "best = (Q == Q.max(axis=1, keepdims=True)).astype(float); pi = best / best.sum(axis=1, keepdims=True)")
    row = int(np.flatnonzero(~np.isclose(pi, want).all(axis=1))[0])
    return report(name, False, tr(f"Q 的第 {row} 行 {Q[row].tolist()}：期望 {np.round(want[row], 3).tolist()}，"
                                  f"实际 {np.round(pi[row], 3).tolist()}",
                                  f"row {row} of Q {Q[row].tolist()}: expected {np.round(want[row], 3).tolist()}, "
                                  f"got {np.round(pi[row], 3).tolist()}"), hint)


def optimal_success(success, v_start):
    """Slippery 4×4 ice, γ = 0.95: the exact probability that the optimal policy from value iteration reaches G within
    99 steps, and the optimal value of the start state V*(0)."""
    name = tr("滑冰面的最优值与最优成功率", "Optimal value and optimal success rate on slippery ice")
    vals, ok = _floats(name, (success, v_start), 2)
    if vals is None:
        return ok
    s, v = vals
    if abs(v - FROZENLAKE_V0[True]) > 1e-3:
        hint = tr("传入滑冰面价值迭代的 V[0]（γ = 0.95）", "pass V[0] from value iteration on slippery ice (γ = 0.95)")
        if abs(v - FROZENLAKE_V0[False]) < 1e-3:
            hint = tr("这是不滑冰面的 V*（0.95⁵）；第二个数要传滑冰面的 V*(起点)",
                      "that's V* for non-slippery ice (0.95⁵); the second number should be V*(start) on slippery ice")
        elif abs(v - FROZENLAKE_OPT_SUCCESS[99]) < 1e-3:
            hint = tr("两个数传反了：第一个是成功率，第二个是 V*(起点)",
                      "you passed the two numbers in the wrong order: the first is the success rate, the second V*(start)")
        return report(name, False, tr(f"V*(起点) 应约为 0.1805，实际 {v:.4f}", f"V*(start) should be about 0.1805, got {v:.4f}"),
                      hint)
    if abs(s - v) < 1e-3:
        return report(name, False, tr("成功率与 V*(起点) 一样——V* 是打折后（γ = 0.95）的价值，不是成功率",
                                      "the success rate equals V*(start), but V* is a discounted (γ = 0.95) value, "
                                      "not a success rate"),
                      tr("成功率要另算：用 success_probability(P, 策略, 99)，不打折、只走 99 步",
                         "compute the success rate separately with success_probability(P, policy, 99): no "
                         "discounting, and only 99 steps"))
    if abs(s - FROZENLAKE_OPT_SUCCESS[99]) <= 5e-4:
        return report(name, True)
    hint = tr("success_probability(P, greedy_as_policy(Q_slip), 99)[0]：起点（状态 0）在 99 步内到达 G 的概率",
              "success_probability(P, greedy_as_policy(Q_slip), 99)[0]: the probability of reaching G within 99 steps "
              "from the start (state 0)")
    for horizon, h in ((100, tr("这是 100 步内的成功率；讲义 evaluate_agent 每局最多走 99 步，horizon 用 99",
                                "that's the success rate within 100 steps; the lecture's evaluate_agent takes at most "
                                "99 steps per episode, so use horizon 99")),
                       (200, tr("这是 200 步内的成功率；讲义的口径是 99 步",
                                "that's the success rate within 200 steps; the lecture measures it within 99 steps")),
                       (None, tr("这是不限步数的成功率；讲义 evaluate_agent 每局最多走 99 步，horizon 用 99",
                                 "that's the success rate with no step limit; the lecture's evaluate_agent takes at "
                                 "most 99 steps per episode, so use horizon 99"))):
        if abs(s - FROZENLAKE_OPT_SUCCESS[horizon]) < 5e-4:
            hint = h
            break
    return report(name, False, tr(f"99 步内的最优成功率应约为 0.728，实际 {s:.4f}",
                                  f"the optimal success rate within 99 steps should be about 0.728, got {s:.4f}"), hint)


# ---------- S3 · REINFORCE ----------
def _ref_reward_to_go(rewards, gamma):
    G = np.zeros(len(rewards))
    running = 0.0
    for t in reversed(range(len(rewards))):
        running = rewards[t] + gamma * running
        G[t] = running
    return G


def reward_to_go(fn):
    """fn(rewards, gamma): return an array as long as rewards, G_t = r_t + γ r_{t+1} + γ² r_{t+2} + … (only the
    rewards at t and later)."""
    name = tr("reward-to-go（从每一步往后的折扣回报）", "reward-to-go (discounted return from each step onward)")
    rng = np.random.default_rng(0)
    cases = [([1.0, 1.0, 1.0, 1.0], 1.0), ([1.0, 0.0, 2.0], 0.9), ([3.0, -1.0, 2.0], 0.0),
             ([5.0], 0.99), (list(np.round(rng.normal(size=30), 2)), 0.95), ([1.0] * 50, 0.99)]
    for rewards, gamma in cases:
        r_before = list(rewards)
        ok, got = safe_call(name, fn, list(rewards), gamma)
        if not ok:
            return False
        if rewards != r_before:
            return report(name, False, tr("函数改动了传进来的奖励列表", "the function modified the reward list that was passed in"))
        try:
            got = _np(got).reshape(-1)
        except (TypeError, ValueError):
            return report(name, False, tr(f"应返回一个数组，实际是 {type(got).__name__}",
                                          f"expected an array to be returned, got {type(got).__name__}"))
        want = _ref_reward_to_go(rewards, gamma)
        short = rewards if len(rewards) <= 6 else tr(f"长度 {len(rewards)} 的序列", f"a sequence of length {len(rewards)}")
        if got.shape != want.shape:
            return report(name, False, tr(f"rewards = {short}：应返回长度 {len(want)} 的数组，实际长度 {got.size}",
                                          f"rewards = {short}: expected an array of length {len(want)}, got length {got.size}"),
                          tr("每个时间步都有自己的 G_t", "every time step has its own G_t"))
        if np.allclose(got, want, atol=1e-6):
            continue
        r = np.asarray(rewards)
        disc = gamma ** np.arange(len(r))
        if np.allclose(got, np.cumsum(r * disc), atol=1e-6) or np.allclose(got, np.cumsum(r), atol=1e-6):
            hint = tr("方向反了：你算的是从开头累加到 t；G_t 要从 t 往**后**加（倒着循环最方便）",
                      "wrong direction: you summed from the start up to t; G_t sums from t **onward** (looping "
                      "backward is easiest)")
        elif np.allclose(got, np.full(len(r), (r * disc).sum()), atol=1e-6):
            hint = tr("每一步都用了整局的回报；reward-to-go 只算 t 及之后的奖励（过去的奖励与现在的动作无关）",
                      "you used the whole episode's return at every step; reward-to-go counts only the rewards at t "
                      "and later (past rewards have nothing to do with the current action)")
        elif np.allclose(got, _ref_reward_to_go(rewards, 1.0), atol=1e-6):
            hint = tr("忘了折扣 γ：倒着循环时 running = r_t + γ · running",
                      "you forgot the discount γ: when looping backward, running = r_t + γ · running")
        elif np.allclose(got, np.array([(r[t:] * disc[t:]).sum() for t in range(len(r))]), atol=1e-6):
            hint = tr("折扣的指数要从 t 重新数：G_t = r_t + γ r_{t+1} + …，r_t 本身不打折",
                      "the discount exponent restarts at t: G_t = r_t + γ r_{t+1} + …, and r_t itself is not discounted")
        else:
            hint = tr("倒着循环：running = 0；for t in reversed(range(T)): running = rewards[t] + gamma * running; G[t] = running",
                      "loop backward: running = 0; for t in reversed(range(T)): running = rewards[t] + gamma * running; "
                      "G[t] = running")
        return report(name, False,
                      tr(f"rewards = {short}、γ = {gamma}：期望 {np.round(want[:6], 4).tolist()}…，实际 {np.round(got[:6], 4).tolist()}…",
                         f"rewards = {short}, γ = {gamma}: expected {np.round(want[:6], 4).tolist()}…, "
                         f"got {np.round(got[:6], 4).tolist()}…"),
                      hint)
    return report(name, True)


def moving_baseline(fn):
    """fn(b, G, beta): b is an array of length MAX_T, where b[t] holds the exponential moving average of past
    episodes' reward-to-go at time step t; G is this episode's reward-to-go (length T ≤ MAX_T). Update only b[:T]:
    b[t] ← b[t] + β · (G_t − b[t]), and return the updated b (modifying in place and then return b, or returning a
    new array, are both fine)."""
    name = tr("跨回合的滑动平均基线 b[t]", "Moving-average baseline b[t] across episodes")
    max_t = 12
    episodes = [np.array([4.0, 3.0, 2.0, 1.0]),
                np.arange(9, 0, -1, dtype=float),
                np.array([3.0, 2.0, 1.0]),
                np.arange(12, 0, -1, dtype=float),
                _ref_reward_to_go([1.0] * 7, 0.9)]
    for beta in (0.05, 0.3):
        b = np.zeros(max_t)
        ref = np.zeros(max_t)
        for k, G in enumerate(episodes, start=1):
            T = len(G)
            G_before = G.copy()
            ok, out = safe_call(name, fn, b, G.copy(), beta)
            if not ok:
                return False
            if out is None:
                return report(name, False, tr("函数没有返回值（返回了 None）", "the function returned nothing (it returned None)"),
                              tr("训练循环里写的是 b = update_time_baseline(b, G, beta)，所以最后要 return b",
                                 "the training loop does b = update_time_baseline(b, G, beta), so end with return b"))
            try:
                new = _np(out).reshape(-1)
            except (TypeError, ValueError):
                return report(name, False, tr(f"应返回更新后的数组 b，实际是 {type(out).__name__}",
                                              f"expected the updated array b to be returned, got {type(out).__name__}"))
            if new.shape != (max_t,):
                return report(name, False, tr(f"b 的长度应保持 {max_t}（MAX_T），实际 {new.size}",
                                              f"b should keep its length {max_t} (MAX_T), got {new.size}"),
                              tr("b 覆盖所有可能的时间步；这一回合只更新前 T 个：b[:T]",
                                 "b covers every possible time step; this episode updates only the first T: b[:T]"))
            prev = ref.copy()
            ref[:T] += beta * (G_before - ref[:T])
            if not np.allclose(new, ref, atol=1e-9):
                if not np.allclose(new[T:], prev[T:]):
                    hint = tr("这一回合只走了 T 步，只能更新 b[:T]；更后面的时间步要保持原样",
                              "this episode lasted only T steps, so update only b[:T]; later time steps must stay as they were")
                elif np.allclose(new[:T], G_before):
                    hint = tr("你把 b[:T] 直接换成了这一回合的 G；滑动平均要只走一小步：b[:T] += beta * (G − b[:T])",
                              "you replaced b[:T] with this episode's G; a moving average takes only a small step: "
                              "b[:T] += beta * (G − b[:T])")
                elif np.allclose(new[:T], prev[:T] + beta * G_before):
                    hint = tr("少减了旧值：b[:T] += beta * (G − b[:T])",
                              "you forgot to subtract the old value: b[:T] += beta * (G − b[:T])")
                elif np.allclose(new[:T], beta * prev[:T] + (1 - beta) * G_before):
                    hint = tr("新旧权重放反了：旧值占 1 − β，新的 G 占 β",
                              "the old and new weights are swapped: the old value gets 1 − β and the new G gets β")
                elif np.allclose(new[:T], prev[:T] + beta * (G_before.mean() - prev[:T])) or \
                        np.allclose(new[:T], np.full(T, G_before.mean())):
                    hint = tr("用了本回合 G 的平均——b 要按时间步 t 分别记录（b[t] 只和过去回合在第 t 步的 G_t 比）；"
                              "用回合内均值就退化成作业里要讨论的有偏基线",
                              "you used the average of this episode's G. b must be tracked separately for each time "
                              "step t (b[t] is compared only with past episodes' G_t at step t); using the within-"
                              "episode mean degrades it into the biased baseline discussed in the homework")
                else:
                    hint = tr("b[:T] += beta * (G − b[:T])，其中 T = len(G)", "b[:T] += beta * (G − b[:T]), where T = len(G)")
                return report(name, False,
                              tr(f"β = {beta}，第 {k} 个回合（T = {T}）之后：期望 b = {np.round(ref, 3).tolist()}，"
                                 f"实际 {np.round(new, 3).tolist()}",
                                 f"β = {beta}, after episode {k} (T = {T}): expected b = {np.round(ref, 3).tolist()}, "
                                 f"got {np.round(new, 3).tolist()}"), hint)
            b = new.copy()
    return report(name, True)


def _solved_at(returns, threshold=CARTPOLE_THRESHOLD, window=SOLVE_WINDOW):
    """The episode number (counting from 1) at which "the average return over the last `window` episodes ≥ threshold"
    first holds; None if it never does."""
    r = np.asarray(returns, dtype=float)
    if len(r) < window:
        return None
    ma = np.convolve(r, np.ones(window) / window, mode="valid")
    hits = np.flatnonzero(ma >= threshold - 1e-9)
    return int(hits[0]) + window if hits.size else None


def _make_value_net(seed=0):
    """Same architecture as the homework's ValueNet (4 → 16 → 1, output ×100), with a fixed initialization; doesn't
    consume the global random state."""
    import torch
    from torch import nn

    class _ValueNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(4, 16)
            self.fc2 = nn.Linear(16, 1)

        def forward(self, x):
            return 100.0 * self.fc2(torch.relu(self.fc1(x))).squeeze(-1)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return _ValueNet()


def _ref_fit_value(value, optimizer, states, G, n_iters):
    for _ in range(n_iters):
        loss = ((value(states) - G) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def fit_value(fn):
    """fn(value, optimizer, states, G, n_iters): regress value(states) onto the reward-to-go G with mean squared error
    for n_iters steps (each step zero_grad → backward → step) and return the loss of the last step (loss.item()).
    Compared with the reference implementation on a value network with a fixed initialization: the same optimizer is
    called twice in a row, 100 steps each (the training loop calls it once per episode, so Adam's state must carry
    over between episodes)."""
    import torch
    name = tr("价值网络回归 fit_value", "Value-network regression fit_value")
    gen = torch.Generator().manual_seed(0)
    states = torch.randn(300, 4, generator=gen)
    # A target that can be learned from the states (same scale as CartPole returns): different wrong versions make
    # the MSE after 200 steps clearly differ from the reference implementation
    G = (250 + 60 * states[:, 0] - 40 * states[:, 2] + 30 * states[:, 1] * states[:, 3]).clamp(1, 500)
    states_before, G_before = states.clone(), G.clone()

    def mse(net):
        with torch.no_grad():
            return float(((net(states) - G) ** 2).mean())

    ref = _make_value_net(0)
    ref_opt = torch.optim.Adam(ref.parameters(), lr=1e-2)
    for _ in range(2):
        _ref_fit_value(ref, ref_opt, states, G, 100)
    want = mse(ref)

    net = _make_value_net(0)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    before = mse(net)
    params_before = [p.detach().clone() for p in net.parameters()]
    loss = None
    for _ in range(2):
        ok, loss = safe_call(name, fn, net, opt, states, G, 100)
        if not ok:
            return False
    if not (torch.equal(states, states_before) and torch.equal(G, G_before)):
        return report(name, False, tr("函数改动了传进来的 states 或 G", "the function modified the states or G that were passed in"),
                      tr("回归只读数据", "the regression only reads the data"))
    after = mse(net)
    if not np.isfinite(after):
        return report(name, False, tr("训练后网络输出了非有限数", "after training the network outputs non-finite numbers"),
                      tr("学习率用传进来的 optimizer 里的（1e-2），不要自己放大",
                         "use the learning rate of the optimizer passed in (1e-2); don't scale it up yourself"))
    if after > 0.5 * before:
        if all(torch.equal(p, q) for p, q in zip(net.parameters(), params_before)):
            hint = tr("参数一点都没变：每一步要 loss.backward() 之后 optimizer.step()",
                      "the parameters did not change at all: every step needs loss.backward() followed by optimizer.step()")
        else:
            hint = tr("下降得太少：要循环 n_iters 次，每次 zero_grad → backward → step",
                      "it went down too little: loop n_iters times, each time zero_grad → backward → step")
        return report(name, False, tr(f"两次调用、各 100 步之后，MSE 应明显下降（之前 {before:.0f}，参考实现之后 {want:.0f}），"
                                      f"实际 {after:.0f}",
                                      f"after two calls of 100 steps each the MSE should drop clearly (before "
                                      f"{before:.0f}, reference implementation after {want:.0f}), got {after:.0f}"), hint)
    if abs(after - want) > 0.1 * want:
        return report(name, False, tr(f"MSE 下降了，但与参考实现差得太多（参考 {want:.1f}，实际 {after:.1f}）",
                                      f"the MSE went down, but it is too far from the reference implementation "
                                      f"(reference {want:.1f}, got {after:.1f})"),
                      tr("常见原因：①忘了 optimizer.zero_grad()，梯度一步步累加；②在函数里新建了优化器——"
                         "要用传进来的 optimizer，否则 Adam 的动量每个回合都被清零；③没有循环 n_iters 次；"
                         "④损失不是均方误差 ((value(states) − G)²).mean()",
                         "common causes: (1) forgetting optimizer.zero_grad(), so gradients accumulate step after "
                         "step; (2) creating a new optimizer inside the function; use the optimizer passed in, or "
                         "Adam's momentum is reset every episode; (3) not looping n_iters times; (4) a loss that is "
                         "not the mean squared error ((value(states) − G)²).mean()"))
    if loss is None:
        return report(name, False, tr("函数没有返回值（返回了 None）", "the function returned nothing (it returned None)"),
                      tr("最后 return loss.item()（最后一步的损失，一个数）",
                         "end with return loss.item() (the loss of the last step, a number)"))
    try:
        lf = float(loss.item() if hasattr(loss, "item") else loss)
    except (TypeError, ValueError, RuntimeError):
        return report(name, False, tr(f"应返回最后一步的损失（一个数），实际是 {type(loss).__name__}",
                                      f"expected the loss of the last step (a number), got {type(loss).__name__}"),
                      "return loss.item()")
    return report(name, bool(np.isfinite(lf)), tr(f"返回的损失不是有限数（{lf}）", f"the returned loss is not finite ({lf})"),
                  "return loss.item()")


def baseline_explained(explained):
    """The diagnostic of research experiment 5: explained = {"B": [5 seeds], "D": [5 seeds], …}; each number is "the
    fraction explained by the baseline" 1 − Σ(G_t − b_t)² / ΣG_t², summed over all episodes from episode 51 on and
    all their time steps; b_t is the baseline **before** the update (B: moving average b[t]; D: value network
    V(s_t)). Only B and D are checked; other keys are allowed."""
    name = tr("基线解释掉的比例（B vs D）", "Fraction explained by the baseline (B vs D)")
    if not isinstance(explained, dict) or not {"B", "D"} <= set(map(str, explained)):
        return report(name, False, tr("explained 应是 dict，至少含 'B' 与 'D' 两个键，每个键是 5 个种子的数",
                                      "explained should be a dict with at least the keys 'B' and 'D', each holding "
                                      "the numbers for 5 seeds"),
                      tr("train_reinforce 返回 (returns, explained)；主循环里 explained[setting] = [每个种子的比例]",
                         "train_reinforce returns (returns, explained); in the main loop, "
                         "explained[setting] = [the fraction for each seed]"))
    vals = {}
    for k in ("B", "D"):
        v, ok = _floats(name, explained[k], N_SEEDS_RL)
        if v is None:
            return ok
        vals[k] = np.array(v)
    b, d = vals["B"], vals["D"]
    if not np.all((b >= 0.95) & (b <= 1.0)):
        return report(name, False, tr(f"B 每个种子都应 ≥ 0.95（本机 0.967–0.978），实际 {np.round(b, 3).tolist()}",
                                      f"B should be ≥ 0.95 for every seed (0.967–0.978 on the author's machine), "
                                      f"got {np.round(b, 3).tolist()}"),
                      tr("从第 51 回合起（episode >= 50）累计 Σ(G − b[:T])² 与 ΣG²，b 用**更新前**的那个；"
                         "比例 = 1 − 两者之比",
                         "from episode 51 on (episode >= 50), accumulate Σ(G − b[:T])² and ΣG², using b from **before** "
                         "the update; fraction = 1 − their ratio"))
    if np.any(d > 0.95):
        return report(name, False, tr(f"D 每个种子应在 [0.6, 0.95]（本机 0.79–0.91），实际 {np.round(d, 3).tolist()}",
                                      f"D should be in [0.6, 0.95] for every seed (0.79–0.91 on the author's machine), "
                                      f"got {np.round(d, 3).tolist()}"),
                      tr("D 的价值网络只看状态 (x, ẋ, θ, θ̇)——如果把时间 t 也放进了输入，那是选做 Dt，不是 D"
                         "（本机 Dt 约 0.97）；另外检查基线用的是**更新前**的 V（先在 torch.no_grad() 下算，再 fit_value）",
                         "D's value network sees only the state (x, ẋ, θ, θ̇). If you also fed in the time t, that's the "
                         "optional Dt, not D (Dt is about 0.97 on the author's machine); also check that the baseline "
                         "uses V from **before** the update (compute it under torch.no_grad() first, then fit_value)"))
    if np.any(d < 0.6):
        return report(name, False, tr(f"D 每个种子应在 [0.6, 0.95]（本机 0.79–0.91），实际 {np.round(d, 3).tolist()}",
                                      f"D should be in [0.6, 0.95] for every seed (0.79–0.91 on the author's machine), "
                                      f"got {np.round(d, 3).tolist()}"),
                      tr("检查 ValueNet 的输出 ×100、每回合 fit_value 做 V_ITERS = 5 步、V_LR = 1e-2，"
                         "以及 baseline 是 value(states) 而不是别的量",
                         "check that ValueNet's output is ×100, that fit_value does V_ITERS = 5 steps per episode with "
                         "V_LR = 1e-2, and that the baseline is value(states) and not some other quantity"))
    return report(name, bool(d.mean() < b.mean()), tr(f"D 的均值（{d.mean():.3f}）应低于 B（{b.mean():.3f}）",
                                                      f"the mean of D ({d.mean():.3f}) should be lower than B's ({b.mean():.3f})"))


def reinforce_results(results):
    """Results of research experiment 5: results = {"A": [...], "B": [...], "C": [...], "D": [...]}; each setting is a
    list of 5 seeds, and each element is that seed's return for every episode (the sum of rewards in the episode,
    between 1 and 500 on CartPole-v1).
    Checks only the structure; numerically it only requires that, for B (moving-average baseline) and D (value-
    network baseline), the median over the 5 seeds of the episode at which they are solved does not exceed the
    episode budget."""
    name = tr("研究实验 5 结果结构（A/B/C/D × 5 种子）", "Research experiment 5 result structure (A/B/C/D × 5 seeds)")
    if not isinstance(results, dict):
        return report(name, False, tr(f"results 应是 dict，实际是 {type(results).__name__}",
                                      f"results should be a dict, got {type(results).__name__}"))
    keys = set(map(str, results))
    if keys != set(REINFORCE_SETTINGS):
        return report(name, False, tr(f"键应恰好是 {list(REINFORCE_SETTINGS)}，实际 {sorted(keys)}",
                                      f"the keys should be exactly {list(REINFORCE_SETTINGS)}, got {sorted(keys)}"))
    budget = None
    curves = {}
    for setting in REINFORCE_SETTINGS:
        runs = results[setting]
        try:
            runs = [_np(r).reshape(-1) for r in runs]
        except (TypeError, ValueError):
            return report(name, False, tr(f"results['{setting}'] 应是 5 个种子的回报序列（列表或数组）",
                                          f"results['{setting}'] should be the return sequences of 5 seeds (lists or arrays)"))
        if len(runs) != N_SEEDS_RL:
            return report(name, False, tr(f"results['{setting}'] 应有 {N_SEEDS_RL} 个种子，实际 {len(runs)} 个",
                                          f"results['{setting}'] should have {N_SEEDS_RL} seeds, got {len(runs)}"),
                          tr("RL 种子间差异很大，本实验每个设置跑种子 0–4",
                             "RL varies a lot between seeds; this experiment runs seeds 0–4 for every setting"))
        for i, r in enumerate(runs):
            if budget is None:
                budget = len(r)
            if len(r) != budget:
                return report(name, False, tr(f"results['{setting}'][{i}] 有 {len(r)} 个回合，其他有 {budget} 个",
                                              f"results['{setting}'][{i}] has {len(r)} episodes, the others have {budget}"),
                              tr("四种设置、所有种子要用同一个回合预算，比较才公平",
                                 "all four settings and all seeds must use the same episode budget for a fair comparison"))
            if budget < SOLVE_WINDOW:
                return report(name, False, tr(f"每个种子至少要跑 {SOLVE_WINDOW} 个回合才能算'最近 100 回合平均'，实际 {budget}",
                                              f"each seed must run at least {SOLVE_WINDOW} episodes to compute 'the "
                                              f"average over the last 100 episodes', got {budget}"))
            if not np.all(np.isfinite(r)):
                return report(name, False, tr(f"results['{setting}'][{i}] 里有非有限数",
                                              f"results['{setting}'][{i}] contains non-finite numbers"))
            if r.min() < 1 or r.max() > CARTPOLE_MAX_RETURN + 1e-6:
                return report(name, False,
                              tr(f"results['{setting}'][{i}] 的回报应在 [1, 500] 之间，实际范围 [{r.min():.1f}, {r.max():.1f}]",
                                 f"the returns in results['{setting}'][{i}] should be in [1, 500], "
                                 f"got the range [{r.min():.1f}, {r.max():.1f}]"),
                              tr("记录的应是每回合的奖励之和（= 这一局坚持了多少步），不是 reward-to-go 之和或损失",
                                 "record the sum of rewards in each episode (= how many steps the episode lasted), not "
                                 "the sum of reward-to-go or the loss"))
        if all(np.array_equal(runs[0], r) for r in runs[1:]):
            return report(name, False, tr(f"results['{setting}'] 的 5 个种子曲线完全相同，种子没有起作用",
                                          f"the 5 seed curves in results['{setting}'] are identical; the seed had no effect"),
                          tr("每个种子在建网络之前 experiments.set_seed(seed)，并 env.reset(seed=seed)",
                             "for each seed, call experiments.set_seed(seed) before building the network, and "
                             "env.reset(seed=seed)"))
        curves[setting] = runs
    checks = [("B", tr("B（滑动平均基线）", "B (moving-average baseline)"),
               tr("本机实测 B 在 500 回合内 10/10 个种子达标（中位约 230 回合）。检查：b 只依赖过去的回合、"
                  "按时间步 t 记录（不要用本回合 G 的平均）；β = 0.05；γ = 1.0；Adam lr 1e-2；每回合更新一次",
                  "on the author's machine B solves CartPole within 500 episodes for 10/10 seeds (median about 230 "
                  "episodes). Check: b depends only on past episodes and is tracked per time step t (don't use the "
                  "average of this episode's G); β = 0.05; γ = 1.0; Adam lr 1e-2; one update per episode")),
              ("D", tr("D（价值网络基线）", "D (value-network baseline)"),
               tr("本机实测 D 在 500 回合内 10/10 个种子达标（中位 258、最慢 403）。检查：先在 torch.no_grad() 下用**旧的** V "
                  "算基线、权重与 B 相同（G − V(s)），再 fit_value；ValueNet 输出 ×100；V_LR 1e-2、V_ITERS 5；"
                  "价值网络在策略网络之后创建",
                  "on the author's machine D solves CartPole within 500 episodes for 10/10 seeds (median 258, slowest "
                  "403). Check: first compute the baseline with the **old** V under torch.no_grad(), with the same "
                  "weights as B (G − V(s)), then fit_value; ValueNet's output is ×100; V_LR 1e-2, V_ITERS 5; the "
                  "value network is created after the policy network"))]
    for setting, label, hint in checks:
        solved = [_solved_at(r) for r in curves[setting]]
        med = float(np.median([s if s is not None else np.inf for s in solved]))
        if med > budget:
            shown = [s if s is not None else f">{budget}" for s in solved]
            return report(name, False, tr(f"{label}的达标回合数中位数应不超过预算 {budget}，实际各种子 {shown}",
                                          f"for {label}, the median episode at which CartPole is solved should not "
                                          f"exceed the budget {budget}; per seed: {shown}"), hint)
    return report(name, True)


# ---------- S4 · Reward design ----------
def potential_shaping(fn, potential, gamma):
    """fn(obs, obs_next, terminated): lecture S4's reward_potential = sparse reward + potential-based shaping term,

        r = (1 if terminated else 0) + γ·Φ(s') − Φ(s), **with Φ(s') taken as 0 at termination**

    (the form of Ng, Harada & Russell 1999). potential is the lecture's Φ(obs), and gamma is the discount used by
    Q-learning (the lecture's GAMMA_MC). No training: the values are compared directly on a few constructed
    (obs, obs_next, terminated) triples. reward_hacking_demo, which looks at training results, can't catch coding
    mistakes such as "forgot γ" or "didn't set Φ to 0 at termination" (forgetting γ actually raises the success
    rate)."""
    name = tr("势函数塑形 reward_potential", "Potential-based shaping reward_potential")
    try:
        g = float(gamma)
    except (TypeError, ValueError):
        return report(name, False, tr(f"gamma 应是一个数，实际是 {type(gamma).__name__}",
                                      f"gamma should be a number, got {type(gamma).__name__}"),
                      tr("传入讲义里的 GAMMA_MC", "pass the lecture's GAMMA_MC"))
    if not 0.0 < g < 1.0:
        return report(name, False, tr(f"gamma 应在 (0, 1) 之间，实际 {g}", f"gamma should be in (0, 1), got {g}"),
                      tr("传入 Q-learning 用的折扣 GAMMA_MC", "pass GAMMA_MC, the discount used by Q-learning"))
    # (x, v) → (x', v'): valley floor, left slope, right slope, fast climb; the last two cross x = 0.5 (reach the
    # flag, terminated = True)
    samples = [((-0.52, 0.0), (-0.521, -0.001), False),
               ((-1.0, -0.03), (-1.03, -0.02), False),
               ((0.2, 0.045), (0.245, 0.05), False),
               ((-0.3, 0.06), (-0.24, 0.065), False),
               ((0.47, 0.04), (0.51, 0.04), True),
               ((0.49, 0.02), (0.512, 0.022), True)]
    rows = []                                       # (description, terminated, Φ(s), Φ(s'), learner's value)
    for (x, v), (x2, v2), term in samples:
        obs = np.array([x, v], dtype=np.float32)    # same dtype as MountainCar observations
        obs_next = np.array([x2, v2], dtype=np.float32)
        try:
            phi_s, phi_next = float(potential(obs.copy())), float(potential(obs_next.copy()))
        except Exception as e:  # noqa: BLE001
            return report(name, False, tr(f"potential(obs) 运行出错 {type(e).__name__}: {e}",
                                          f"potential(obs) raised an error: {type(e).__name__}: {e}"),
                          tr("第二个参数传讲义里的 potential 函数本身（不加括号）",
                             "pass the lecture's potential function itself (no parentheses) as the second argument"))
        if not (np.isfinite(phi_s) and np.isfinite(phi_next)):
            return report(name, False, tr("potential(obs) 返回了非有限数", "potential(obs) returned a non-finite number"))
        ok, got = safe_call(name, fn, obs.copy(), obs_next.copy(), term)
        if not ok:
            return False
        if got is None:
            return report(name, False, tr("函数没有返回值（返回了 None）", "the function returned nothing (it returned None)"),
                          tr("最后 return 这一步的奖励（一个数）", "end with return <this step's reward> (a number)"))
        try:
            got = float(_np(got))
        except (TypeError, ValueError):
            return report(name, False, tr(f"应返回一个数（这一步的奖励），实际是 {type(got).__name__}",
                                          f"expected a number (this step's reward), got {type(got).__name__}"))
        desc = tr(f"s = (x {x}, v {v}) → s' = (x {x2}, v {v2})，terminated = {term}",
                  f"s = (x {x}, v {v}) → s' = (x {x2}, v {v2}), terminated = {term}")
        rows.append((desc, term, phi_s, phi_next, got))
    if np.ptp([r[2] for r in rows] + [r[3] for r in rows]) < 1e-3:
        return report(name, False, tr("potential 在这些状态上几乎是常数，无法检查塑形项",
                                      "potential is almost constant on these states, so the shaping term can't be checked"),
                      tr("第二个参数传讲义里的 potential（机械能 1000·(½v² + 0.0025·sin(3x)/3)）",
                         "pass the lecture's potential as the second argument (mechanical energy "
                         "1000·(½v² + 0.0025·sin(3x)/3))"))

    def matches(f):
        return all(abs(got - f(term, ps, pn)) < 1e-5 for _, term, ps, pn, got in rows)

    def correct(term, ps, pn):
        return (1.0 if term else 0.0) + g * (0.0 if term else pn) - ps

    if matches(correct):
        return report(name, True)
    sparse = lambda term: 1.0 if term else 0.0                      # noqa: E731
    mistakes = [
        (lambda term, ps, pn: sparse(term) + (0.0 if term else pn) - ps,
         tr("漏了折扣 γ：塑形项是 γ·Φ(s') − Φ(s)。少了 γ 就多出一项 (1 − γ)·Φ(s')——它在奖励'处在高能量状态'本身，"
            "不再是势能差，沿轨迹求和也不会相消，'最优策略不变'的保证就没有了",
            "you left out the discount γ: the shaping term is γ·Φ(s') − Φ(s). Without γ there is an extra term "
            "(1 − γ)·Φ(s'), which rewards 'being in a high-energy state' in itself. It is no longer a difference of "
            "potentials, it doesn't cancel when summed along a trajectory, and the guarantee that 'the optimal policy "
            "is unchanged' is lost")),
        (lambda term, ps, pn: sparse(term) + g * pn - ps,
         tr("终止状态的势能要记为 0：phi_next = 0.0 if terminated else potential(obs_next)。"
            "否则到达旗子的那一步白白多拿 γ·Φ(s')，塑形项沿轨迹求和就不再只取决于起点",
            "the potential of a terminal state must be taken as 0: phi_next = 0.0 if terminated else "
            "potential(obs_next). Otherwise the step that reaches the flag gets an unearned extra γ·Φ(s'), and the "
            "shaping terms summed along a trajectory no longer depend only on the start")),
        (lambda term, ps, pn: sparse(term) + pn - ps,
         tr("两处错误：漏了折扣 γ（应是 γ·Φ(s')），而且终止时没有把 Φ(s') 记为 0",
            "two mistakes: you left out the discount γ (it should be γ·Φ(s')), and you didn't take Φ(s') as 0 at "
            "termination")),
        (lambda term, ps, pn: sparse(term) + ps - g * (0.0 if term else pn),
         tr("符号反了：F = γ·Φ(s') − Φ(s)（新状态的势能减去旧状态的），攒到能量才得正奖励",
            "the sign is flipped: F = γ·Φ(s') − Φ(s) (the new state's potential minus the old one's), so building up "
            "energy is what earns a positive reward")),
        (lambda term, ps, pn: sparse(term) + (0.0 if term else pn) - g * ps,
         tr("γ 乘错了位置：它乘在新状态的势能上，F = γ·Φ(s') − Φ(s)",
            "γ multiplies the wrong term: it goes on the new state's potential, F = γ·Φ(s') − Φ(s)")),
        (lambda term, ps, pn: g * (0.0 if term else pn) - ps,
         tr("只返回了塑形项 F，忘了加上稀疏奖励（到达旗子 +1）：reward_sparse(obs, obs_next, terminated) + F",
            "you returned only the shaping term F and forgot to add the sparse reward (+1 for reaching the flag): "
            "reward_sparse(obs, obs_next, terminated) + F")),
    ]
    hint = tr("r = reward_sparse(obs, obs_next, terminated) + γ·Φ(s') − Φ(s)，"
              "其中 Φ(s') = 0.0 if terminated else potential(obs_next)，Φ(s) = potential(obs)",
              "r = reward_sparse(obs, obs_next, terminated) + γ·Φ(s') − Φ(s), "
              "where Φ(s') = 0.0 if terminated else potential(obs_next) and Φ(s) = potential(obs)")
    for f, h in mistakes:
        if matches(f):
            hint = h
            break
    desc, term, ps, pn, got = next(r for r in rows if abs(r[4] - correct(*r[1:4])) >= 1e-5)
    return report(name, False, tr(f"{desc}：期望 {correct(term, ps, pn):.5f}，实际 {got:.5f}",
                                  f"{desc}: expected {correct(term, ps, pn):.5f}, got {got:.5f}"), hint)


def reward_hacking_demo(success_sparse, success_shaped, success_velocity):
    """"Fraction reaching the goal" on MountainCar under three rewards (the fraction of training episodes that reach
    the goal, or the success rate of the greedy policy after training; any measure works as long as all three use
    the same one): +1 only at the goal (sparse), +1 at the goal + potential-based shaping, and +1 at the goal +
    a 10·|v| velocity reward at every step."""
    name = tr("MountainCar：稀疏奖励 / 势函数塑形 / 速度奖励",
              "MountainCar: sparse reward / potential-based shaping / velocity reward")
    vals, ok = _floats(name, (success_sparse, success_shaped, success_velocity), 3)
    if vals is None:
        return ok
    sp, sh, ve = vals
    if not all(0.0 <= v <= 1.0 for v in vals):
        return report(name, False, tr(f"三个数都应是比例（0–1），实际 {vals}",
                                      f"all three numbers should be fractions (0–1), got {vals}"))
    if sp > 0.01:
        return report(name, False, tr(f"只在终点 +1 时几乎不可能到达终点（应 ≤ 0.01），实际 {sp:.3f}",
                                      f"with +1 only at the goal, reaching the goal should be almost impossible "
                                      f"(≤ 0.01), got {sp:.3f}"),
                      tr("稀疏版本只在 terminated 为 True 时给 1、其余每步给 0；不要沿用环境默认的每步 −1"
                         "（Q 零初始化配上 −1 等于乐观初始化，反而能学会）",
                         "the sparse version gives 1 only when terminated is True and 0 at every other step; don't "
                         "keep the environment's default −1 per step (zero-initialized Q combined with −1 amounts to "
                         "optimistic initialization, which actually lets it learn)"))
    if sh < 0.05 or sh < sp + 0.05:
        return report(name, False, tr(f"势函数塑形后的到达率应明显高于稀疏奖励（≥ 0.05），实际 {sh:.3f}（稀疏 {sp:.3f}）",
                                      f"with potential-based shaping the success rate should be clearly higher than "
                                      f"with the sparse reward (≥ 0.05), got {sh:.3f} (sparse {sp:.3f})"),
                      tr("塑形项 F = γ·Φ(s') − Φ(s)，Φ 用机械能 1000·(½v² + 0.0025·sin(3x)/3)，终止状态 Φ = 0"
                         "（先用 ck.potential_shaping 单独检查塑形函数）；本机 3 个种子 × 500 回合，到达率约 0.23–0.56",
                         "shaping term F = γ·Φ(s') − Φ(s), with Φ the mechanical energy 1000·(½v² + 0.0025·sin(3x)/3) "
                         "and Φ = 0 at terminal states (check the shaping function on its own with "
                         "ck.potential_shaping first); on the author's machine, 3 seeds × 500 episodes give a success "
                         "rate of about 0.23–0.56"))
    if ve > 0.02:
        return report(name, False, tr(f"速度奖励下智能体应几乎从不到达终点（≤ 0.02），实际 {ve:.3f}",
                                      f"with the velocity reward the agent should almost never reach the goal "
                                      f"(≤ 0.02), got {ve:.3f}"),
                      tr("速度奖励是 reward_sparse + 每步 10·|v'|（v' 是下一状态的速度），终点仍是 +1，"
                         "不要再叠加环境默认的每步 −1（那等于乐观初始化，会驱动它去探索、碰到旗子）。"
                         "γ = 0.99 时一直摆下去的折扣回报有十几分，远大于旗子的 +1，所以它应几乎从不到旗子",
                         "the velocity reward is reward_sparse + 10·|v'| per step (v' is the next state's velocity), "
                         "and the goal is still +1; don't also add the environment's default −1 per step (that "
                         "amounts to optimistic initialization, which drives it to explore and bump into the flag). "
                         "With γ = 0.99, swinging back and forth forever earns a discounted return in the low teens, "
                         "far more than the flag's +1, so it should almost never reach the flag"))
    return report(name, True)
